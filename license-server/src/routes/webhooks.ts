import {
  generateLicenseKey,
  maskLicenseKey,
  normalizeLicenseKey,
  sha256Hex,
  timingSafeEqualString,
  verifyStandardWebhookSignature,
} from "../crypto.ts";
import { jsonResponse } from "../http.ts";
import { drainEmailOutbox, prepareOutboxInsertStatement } from "../services/email-service.ts";
import { defaultDurationDaysForPlan, issueLicenseWithOutbox } from "../services/license-service.ts";
import { isManualIssuanceOnly } from "../services/production-config.ts";
import type { CheckoutOrderRow, Env, LicenseRow, PaidLicensePlan } from "../types.ts";

function parsePolarProductMap(env: Env): Record<string, PaidLicensePlan> {
  try {
    const raw = env.POLAR_PRODUCT_MAP_JSON?.trim();
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const out: Record<string, PaidLicensePlan> = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (v === "monthly" || v === "yearly" || v === "perpetual") {
        out[k] = v;
      }
    }
    return out;
  } catch {
    return {};
  }
}

function resolvePolarPlan(env: Env, data: Record<string, unknown>): PaidLicensePlan | null {
  const productMap = parsePolarProductMap(env);
  const productObj = data.product as Record<string, unknown> | undefined;
  const productId =
    (typeof data.product_id === "string" ? data.product_id : null) ||
    (typeof productObj?.id === "string" ? productObj.id : null);

  if (productId && productMap[productId]) {
    return productMap[productId];
  }
  if (env.DEPLOYMENT_ENV === "production") return null;

  const meta =
    (data.metadata as Record<string, unknown> | undefined) ||
    (productObj?.metadata as Record<string, unknown> | undefined);
  const metaPlan = meta?.plan;
  if (metaPlan === "monthly" || metaPlan === "yearly" || metaPlan === "perpetual") {
    return metaPlan;
  }

  const interval = typeof data.recurring_interval === "string" ? data.recurring_interval.toLowerCase() : "";
  if (interval === "month") return "monthly";
  if (interval === "year") return "yearly";
  return null;
}

function extractPolarEventTimestampSec(
  payload: Record<string, unknown>,
  webhookTsHeader: string | null,
): number {
  const rawTs = payload.timestamp;
  if (typeof rawTs === "string") {
    const parsed = Date.parse(rawTs);
    if (Number.isFinite(parsed)) return Math.floor(parsed / 1000);
  }
  const headerNum = Number(webhookTsHeader);
  if (Number.isFinite(headerNum)) return Math.floor(headerNum);
  return Math.floor(Date.now() / 1000);
}

function extractPolarIdentifiers(eventType: string, data: Record<string, unknown>): {
  subscriptionId: string | null;
  orderId: string | null;
} {
  const subObj = data.subscription as Record<string, unknown> | undefined;
  const subscriptionId =
    (eventType.startsWith("subscription.") && typeof data.id === "string" ? data.id : null) ||
    (typeof data.subscription_id === "string" ? data.subscription_id : null) ||
    (typeof subObj?.id === "string" ? subObj.id : null);

  const orderId =
    (eventType.startsWith("order.") && typeof data.id === "string" ? data.id : null) ||
    (typeof data.order_id === "string" ? data.order_id : null);

  return { subscriptionId, orderId };
}

function extractPeriodEndIso(data: Record<string, unknown>): string | null {
  const subObj = data.subscription as Record<string, unknown> | undefined;
  const candidate =
    (typeof data.current_period_end === "string" ? data.current_period_end : null) ||
    (typeof subObj?.current_period_end === "string" ? subObj.current_period_end : null);
  if (!candidate) return null;
  const parsed = Date.parse(candidate);
  return Number.isFinite(parsed) ? new Date(parsed).toISOString() : null;
}

async function handlePolarWebhook(request: Request, env: Env): Promise<Response> {
  const secret = env.POLAR_WEBHOOK_SECRET?.trim();
  if (!secret) {
    return jsonResponse({ ok: false, error_code: "webhook_not_configured" }, 503);
  }

  const rawBody = await request.text();
  const webhookId = request.headers.get("webhook-id");
  const webhookTimestamp = request.headers.get("webhook-timestamp");
  const webhookSignature = request.headers.get("webhook-signature");

  const validSig = await verifyStandardWebhookSignature({
    rawBody,
    webhookId,
    webhookTimestamp,
    webhookSignature,
    secret,
  });
  if (!validSig) {
    return jsonResponse({ ok: false, error_code: "invalid_signature" }, 401);
  }

  let payload: Record<string, unknown>;
  try {
    payload = JSON.parse(rawBody) as Record<string, unknown>;
  } catch {
    return jsonResponse({ ok: false, error_code: "invalid_json" }, 400);
  }

  const eventType = typeof payload.type === "string" ? payload.type : "";
  const data = (payload.data && typeof payload.data === "object" ? payload.data : {}) as Record<
    string,
    unknown
  >;
  const eventId = webhookId || `${eventType}:${String(data.id || "")}`;
  const nowMs = Date.now();
  const nowIso = new Date(nowMs).toISOString();
  const eventTs = extractPolarEventTimestampSec(payload, webhookTimestamp);

  const alreadyProcessed = await env.DB.prepare(
    `SELECT 1 AS seen FROM webhook_events WHERE provider = 'polar' AND event_id = ? AND outcome != 'review_required'`,
  )
    .bind(eventId)
    .first();
  if (alreadyProcessed) {
    return jsonResponse({ ok: true, duplicate: true }, 200);
  }

  const { subscriptionId, orderId } = extractPolarIdentifiers(eventType, data);
  let existingLicense: LicenseRow | null = null;
  if (subscriptionId) {
    existingLicense = await env.DB.prepare(
      `SELECT * FROM licenses WHERE provider = 'polar' AND provider_subscription_id = ?`,
    )
      .bind(subscriptionId)
      .first<LicenseRow>();
  }
  if (!existingLicense && orderId) {
    existingLicense = await env.DB.prepare(
      `SELECT * FROM licenses WHERE provider = 'polar' AND provider_order_id = ?`,
    )
      .bind(orderId)
      .first<LicenseRow>();
  }

  const recordWebhookStmt = (outcome: string, detail: string | null = null) =>
    env.DB.prepare(
      `INSERT INTO webhook_events (provider, event_id, event_type, outcome, detail, processed_at)
       VALUES ('polar', ?, ?, ?, ?, ?)
       ON CONFLICT(provider, event_id) DO UPDATE SET
         outcome = excluded.outcome,
         detail = excluded.detail,
         processed_at = excluded.processed_at`,
    ).bind(eventId, eventType, outcome, detail, nowIso);

  if (eventType === "subscription.revoked" || eventType === "order.refunded") {
    if (existingLicense) {
      await env.DB.batch([
        env.DB.prepare(
          `UPDATE licenses
           SET status = 'revoked',
               revoked_at = COALESCE(revoked_at, ?),
               last_provider_event_ts = MAX(COALESCE(last_provider_event_ts, 0), ?),
               updated_at = ?
           WHERE id = ?`,
        ).bind(nowIso, eventTs, nowIso, existingLicense.id),
        env.DB.prepare(
          `UPDATE email_outbox
           SET status = 'failed', encrypted_key_blob = NULL, last_error = 'license_revoked', updated_at = ?
           WHERE license_id = ? AND status = 'pending'`,
        ).bind(nowIso, existingLicense.id),
        recordWebhookStmt("revoked", existingLicense.id),
      ]);
      return jsonResponse({ ok: true, revoked: true }, 200);
    }

    // Store a revoked tombstone so any delayed out-of-order activation for the same purchase stays revoked.
    const plan = resolvePolarPlan(env, data) ?? "monthly";
    const tombId = crypto.randomUUID();
    const dummyKey = generateLicenseKey();
    await env.DB.batch([
      env.DB.prepare(
        `INSERT INTO licenses (
          id, key_hash, masked_key, customer_email, customer_name,
          plan, status, max_devices, lease_ttl_seconds,
          external_ref, provider, provider_subscription_id, provider_order_id,
          last_provider_event_ts, revoked_at, expires_at, created_at, updated_at
        ) VALUES (?, ?, ?, NULL, NULL, ?, 'revoked', 2, 86400, ?, 'polar', ?, ?, ?, ?, ?, ?, ?)`,
      ).bind(
        tombId,
        await sha256Hex(normalizeLicenseKey(dummyKey)),
        maskLicenseKey(dummyKey),
        plan,
        subscriptionId || orderId,
        subscriptionId,
        orderId,
        eventTs,
        nowIso,
        nowIso,
        nowIso,
        nowIso,
      ),
      recordWebhookStmt("revoked_tombstone", tombId),
    ]);
    return jsonResponse({ ok: true, revoked: true }, 200);
  }

  if (eventType !== "order.paid" && eventType !== "subscription.active" && eventType !== "subscription.updated") {
    await recordWebhookStmt("ignored_event_type").run();
    return jsonResponse({ ok: true, ignored: true }, 200);
  }

  const periodEndIso = extractPeriodEndIso(data);
  const subStatus = typeof data.status === "string" ? data.status.toLowerCase() : "";

  if (existingLicense) {
    if (existingLicense.status === "revoked" || existingLicense.revoked_at !== null) {
      await recordWebhookStmt("ignored_revoked", existingLicense.id).run();
      return jsonResponse({ ok: true, ignored: "revoked" }, 200);
    }

    if (
      existingLicense.last_provider_event_ts !== null &&
      eventTs < existingLicense.last_provider_event_ts
    ) {
      await recordWebhookStmt("ignored_stale", existingLicense.id).run();
      return jsonResponse({ ok: true, ignored: "stale" }, 200);
    }

    if (eventType === "subscription.updated") {
      // Only extend on genuine active period advancement; ignore metadata/cancel_at_period_end updates.
      const isPaidAdvance =
        subStatus === "active" &&
        periodEndIso !== null &&
        (!existingLicense.expires_at || Date.parse(periodEndIso) > Date.parse(existingLicense.expires_at));
      if (!isPaidAdvance) {
        await env.DB.batch([
          env.DB.prepare(
            `UPDATE licenses SET last_provider_event_ts = ?, updated_at = ? WHERE id = ?`,
          ).bind(eventTs, nowIso, existingLicense.id),
          recordWebhookStmt("ignored_non_renewal_update", existingLicense.id),
        ]);
        return jsonResponse({ ok: true, ignored: "non_renewal" }, 200);
      }
    }

    // Absolute period-end update (never add days blindly onto prior expires_at).
    const nextExpiresAt =
      existingLicense.plan === "perpetual"
        ? null
        : periodEndIso ?? existingLicense.expires_at;

    await env.DB.batch([
      env.DB.prepare(
        `UPDATE licenses
         SET status = 'active',
             provider_subscription_id = COALESCE(provider_subscription_id, ?),
             provider_order_id = COALESCE(provider_order_id, ?),
             expires_at = ?,
             last_provider_event_ts = ?,
             updated_at = ?
         WHERE id = ? AND status != 'revoked'`,
      ).bind(subscriptionId, orderId, nextExpiresAt, eventTs, nowIso, existingLicense.id),
      recordWebhookStmt("renewed", existingLicense.id),
    ]);
    return jsonResponse({ ok: true, license_id: existingLicense.id, renewed: true }, 200);
  }

  // Non-renewal subscription.updated without an existing purchase cannot mint keys.
  if (eventType === "subscription.updated") {
    await recordWebhookStmt("ignored_unknown_subscription_update").run();
    return jsonResponse({ ok: true, ignored: "non_renewal" }, 200);
  }

  const plan = resolvePolarPlan(env, data);
  if (!plan) {
    await recordWebhookStmt("review_required", "unmapped_product").run();
    return jsonResponse({ ok: false, error_code: "unmapped_product" }, 400);
  }

  const customerObj = data.customer as Record<string, unknown> | undefined;
  const customerEmail =
    (typeof customerObj?.email === "string" ? customerObj.email : null) ||
    (typeof data.customer_email === "string" ? data.customer_email : null);
  const customerName =
    (typeof customerObj?.name === "string" ? customerObj.name : null) ||
    (typeof data.customer_name === "string" ? data.customer_name : null);

  let expiresAtIso: string | null = null;
  if (plan !== "perpetual") {
    if (periodEndIso) {
      expiresAtIso = periodEndIso;
    } else {
      const days = defaultDurationDaysForPlan(plan) ?? 31;
      expiresAtIso = new Date(nowMs + days * 24 * 60 * 60 * 1000).toISOString();
    }
  }

  const issued = await issueLicenseWithOutbox(env, {
    plan,
    customerEmail: customerEmail ? customerEmail.trim().toLowerCase() : null,
    customerName,
    maxDevices: 2,
    expiresAtIso,
    externalRef: subscriptionId || orderId,
    provider: "polar",
    providerSubscriptionId: subscriptionId,
    providerOrderId: orderId,
    eventTs,
    sendEmail: Boolean(customerEmail),
    idempotencyKeyPrefix: "polar",
    extraBatchStatements: [recordWebhookStmt("minted", subscriptionId || orderId)],
    nowMs,
  });

  return jsonResponse({ ok: true, license_id: issued.licenseId, minted: true }, 200);
}

async function handleSepayWebhook(request: Request, env: Env): Promise<Response> {
  const expectedKey = env.SEPAY_WEBHOOK_API_KEY?.trim();
  if (!expectedKey) {
    return jsonResponse({ success: false, error_code: "webhook_not_configured" }, 503);
  }

  const authHeader = (request.headers.get("Authorization") || "").trim();
  const prefix = "Apikey ";
  const providedKey = authHeader.startsWith(prefix) ? authHeader.slice(prefix.length).trim() : "";
  if (!providedKey || !(await timingSafeEqualString(providedKey, expectedKey))) {
    return jsonResponse({ success: false, error_code: "unauthorized" }, 401);
  }

  let payload: Record<string, unknown>;
  try {
    payload = (await request.json()) as Record<string, unknown>;
  } catch {
    return jsonResponse({ success: false, error_code: "invalid_json" }, 400);
  }

  const txId = payload.id !== undefined && payload.id !== null ? String(payload.id).trim() : "";
  if (!txId) {
    return jsonResponse({ success: false, error_code: "missing_tx_id" }, 400);
  }

  const nowMs = Date.now();
  const nowIso = new Date(nowMs).toISOString();

  const seen = await env.DB.prepare(
    `SELECT 1 AS seen FROM webhook_events WHERE provider = 'sepay' AND event_id = ?`,
  )
    .bind(txId)
    .first();
  if (seen) {
    return jsonResponse({ success: true, duplicate: true }, 200);
  }

  const recordSepayEvent = (outcome: string, detail: string | null = null) =>
    env.DB.prepare(
      `INSERT INTO webhook_events (provider, event_id, event_type, outcome, detail, processed_at)
       VALUES ('sepay', ?, 'transfer', ?, ?, ?)`,
    ).bind(txId, outcome, detail, nowIso);

  if (payload.transferType !== "in") {
    await recordSepayEvent("ignored_outbound").run();
    return jsonResponse({ success: true }, 200);
  }

  const expectedAccount = env.SEPAY_ACCOUNT_NUMBER?.trim();
  const payloadAccount = typeof payload.accountNumber === "string" ? payload.accountNumber.trim() : "";
  if (expectedAccount && payloadAccount !== expectedAccount) {
    await recordSepayEvent("review_required", "account_mismatch").run();
    return jsonResponse({ success: true }, 200);
  }

  const searchSources = [
    typeof payload.code === "string" ? payload.code : "",
    typeof payload.content === "string" ? payload.content : "",
  ]
    .join(" ")
    .toUpperCase();

  const matchedCodes = Array.from(new Set(searchSources.match(/\bSB[A-Z2-9]{6,12}\b/g) ?? []));
  if (matchedCodes.length !== 1) {
    await recordSepayEvent(
      "review_required",
      matchedCodes.length === 0 ? "no_order_code" : "multiple_order_codes",
    ).run();
    return jsonResponse({ success: true }, 200);
  }

  const orderCode = matchedCodes[0];
  const order = await env.DB.prepare(`SELECT * FROM checkout_orders WHERE order_code = ?`)
    .bind(orderCode)
    .first<CheckoutOrderRow>();

  if (!order) {
    await recordSepayEvent("review_required", `unknown_order:${orderCode}`).run();
    return jsonResponse({ success: true }, 200);
  }

  const txAlreadyFulfilled = await env.DB.prepare(
    `SELECT order_code FROM checkout_orders WHERE provider_tx_id = ?`,
  )
    .bind(txId)
    .first();
  if (txAlreadyFulfilled) {
    await recordSepayEvent("ignored_duplicate_tx", orderCode).run();
    return jsonResponse({ success: true }, 200);
  }

  if (order.status !== "pending") {
    await recordSepayEvent("review_required", `order_status_${order.status}`).run();
    return jsonResponse({ success: true }, 200);
  }

  const transferAmount = Number(payload.transferAmount ?? 0);
  if (!Number.isFinite(transferAmount) || transferAmount < order.expected_amount_vnd) {
    await env.DB.batch([
      env.DB.prepare(
        `UPDATE checkout_orders
         SET status = 'review_required', review_reason = 'underpaid', updated_at = ?
         WHERE order_code = ? AND status = 'pending'`,
      ).bind(nowIso, orderCode),
      recordSepayEvent("review_required", `underpaid:${orderCode}`),
    ]);
    return jsonResponse({ success: true }, 200);
  }

  if (Date.parse(order.expires_at) <= nowMs) {
    await env.DB.batch([
      env.DB.prepare(
        `UPDATE checkout_orders
         SET status = 'review_required', review_reason = 'late_after_expiry', updated_at = ?
         WHERE order_code = ? AND status = 'pending'`,
      ).bind(nowIso, orderCode),
      recordSepayEvent("review_required", `late_after_expiry:${orderCode}`),
    ]);
    return jsonResponse({ success: true }, 200);
  }

  // Atomic fulfillment: license + encrypted email outbox + conditional pending->paid order update + webhook_events.
  const licenseId = crypto.randomUUID();
  const rawKey = generateLicenseKey();
  const keyHash = await sha256Hex(normalizeLicenseKey(rawKey));
  const maskedKey = maskLicenseKey(rawKey);
  const days = defaultDurationDaysForPlan(order.plan);
  const expiresAt =
    order.plan === "perpetual" || days === null
      ? null
      : new Date(nowMs + days * 24 * 60 * 60 * 1000).toISOString();

  const outboxId = crypto.randomUUID();
  const outboxStmt = await prepareOutboxInsertStatement({
    db: env.DB,
    env,
    outboxId,
    licenseId,
    recipientEmail: order.customer_email,
    recipientName: order.customer_name,
    plan: order.plan,
    maxDevices: 2,
    rawLicenseKey: rawKey,
    idempotencyKey: `sepay-${orderCode}-${txId}`,
    nowIso,
  });

  const results = await env.DB.batch([
    env.DB.prepare(
      `INSERT INTO licenses (
        id, key_hash, masked_key, customer_email, customer_name,
        plan, status, max_devices, lease_ttl_seconds,
        external_ref, provider, provider_subscription_id, provider_order_id,
        last_provider_event_ts, revoked_at, expires_at, created_at, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, 'active', 2, 86400, ?, 'sepay', NULL, ?, ?, NULL, ?, ?, ?)`,
    ).bind(
      licenseId,
      keyHash,
      maskedKey,
      order.customer_email,
      order.customer_name,
      order.plan,
      orderCode,
      txId,
      Math.floor(nowMs / 1000),
      expiresAt,
      nowIso,
      nowIso,
    ),
    env.DB.prepare(
      `UPDATE checkout_orders
       SET status = 'paid', provider_tx_id = ?, license_id = ?, paid_at = ?, updated_at = ?
       WHERE order_code = ? AND status = 'pending'`,
    ).bind(txId, licenseId, nowIso, nowIso, orderCode),
    outboxStmt,
    recordSepayEvent("fulfilled", orderCode),
  ]);

  if (Number(results[1]?.meta?.changes ?? 0) === 0) {
    // Defensive guard if concurrent update closed the order between read and batch.
    return jsonResponse({ success: true }, 200);
  }

  await drainEmailOutbox(env, { targetId: outboxId, nowMs }).catch(() => {
    // Cron retries drain pending encrypted outbox rows cleanly.
  });

  return jsonResponse({ success: true, order_code: orderCode, license_id: licenseId }, 200);
}

export async function handleWebhookRoute(
  request: Request,
  env: Env,
  pathname: string,
): Promise<Response | null> {
  if (request.method !== "POST") {
    return null;
  }
  if (isManualIssuanceOnly(env) && (pathname === "/v1/webhooks/polar" || pathname === "/v1/webhooks/sepay")) {
    return jsonResponse(
      { ok: false, error_code: "payment_scope_disabled", message: "Automated payment webhooks are disabled for this issuance mode." },
      404,
    );
  }
  if (pathname === "/v1/webhooks/polar") {
    return handlePolarWebhook(request, env);
  }
  if (pathname === "/v1/webhooks/sepay") {
    return handleSepayWebhook(request, env);
  }
  return null;
}
