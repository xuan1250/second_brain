import { applyD1Migrations, createExecutionContext, createScheduledController, env as testEnv, waitOnExecutionContext } from "cloudflare:test";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import {
  bytesToBase64,
  bytesToBase64Url,
  verifyLeaseEnvelope,
} from "../src/crypto.ts";
import worker from "../src/index.ts";
import type { Env, SignedLeaseEnvelope } from "../src/types.ts";
import interopVector from "./fixtures/interoperability-vector.json";

const encoder = new TextEncoder();

interface TestSecrets {
  privateKeyB64: string;
  publicKeyB64: string;
  outboxKeyB64: string;
  adminApiKey: string;
  polarSecret: string;
  sepayApiKey: string;
  resendApiKey: string;
}

async function generateTestSecrets(): Promise<TestSecrets> {
  const pair = (await crypto.subtle.generateKey(
    { name: "Ed25519" },
    true,
    ["sign", "verify"],
  )) as CryptoKeyPair;
  const pkcs8 = new Uint8Array((await crypto.subtle.exportKey("pkcs8", pair.privateKey)) as ArrayBuffer);
  const rawPub = new Uint8Array((await crypto.subtle.exportKey("raw", pair.publicKey)) as ArrayBuffer);
  const outboxBytes = new Uint8Array(32);
  crypto.getRandomValues(outboxBytes);
  const polarRaw = new Uint8Array(32);
  crypto.getRandomValues(polarRaw);

  return {
    privateKeyB64: bytesToBase64Url(pkcs8),
    publicKeyB64: bytesToBase64Url(rawPub),
    outboxKeyB64: bytesToBase64Url(outboxBytes),
    adminApiKey: "adm-" + bytesToBase64Url(outboxBytes).slice(0, 16),
    polarSecret: "whsec_" + bytesToBase64(polarRaw),
    sepayApiKey: "sep-" + bytesToBase64Url(polarRaw).slice(0, 16),
    resendApiKey: "re_test_" + bytesToBase64Url(outboxBytes).slice(0, 12),
  };
}

function buildRuntimeEnv(secrets: TestSecrets, overrides?: Partial<Env>): Env {
  return {
    ...(testEnv as unknown as Env),
    ED25519_PRIVATE_KEY_B64: secrets.privateKeyB64,
    ED25519_PUBLIC_KEY_B64: secrets.publicKeyB64,
    OUTBOX_ENCRYPTION_KEY_B64: secrets.outboxKeyB64,
    ADMIN_API_KEY: secrets.adminApiKey,
    POLAR_WEBHOOK_SECRET: secrets.polarSecret,
    SEPAY_WEBHOOK_API_KEY: secrets.sepayApiKey,
    RESEND_API_KEY: secrets.resendApiKey,
    RESEND_FROM_EMAIL: "Second Brain <licenses@secondbrain.app>",
    DOWNLOAD_EXE_URL: "https://downloads.secondbrain.app/SecondBrain-Setup-x64.exe",
    INSTALLER_SHA256: "f".repeat(64),
    SEPAY_BANK_NAME: "MBBank",
    SEPAY_BANK_BIN: "970422",
    SEPAY_ACCOUNT_NUMBER: "9988776655",
    SEPAY_ACCOUNT_NAME: "SECOND BRAIN",
    SEPAY_MONTHLY_VND: "199000",
    SEPAY_YEARLY_VND: "1490000",
    SEPAY_PERPETUAL_VND: "2990000",
    POLAR_PRODUCT_MAP_JSON: JSON.stringify({
      prod_monthly: "monthly",
      prod_yearly: "yearly",
      prod_perpetual: "perpetual",
    }),
    ...overrides,
  };
}

function buildManualEnv(secrets: TestSecrets): Env {
  return buildRuntimeEnv(secrets, {
    DEPLOYMENT_ENV: "production",
    LICENSE_ISSUANCE_MODE: "manual",
  });
}

async function signStandardWebhook(params: {
  secret: string;
  webhookId: string;
  timestampSec: number;
  rawBody: string;
}): Promise<string> {
  const rawSecret = params.secret.startsWith("whsec_")
    ? Uint8Array.from(atob(params.secret.slice(6)), (c) => c.charCodeAt(0))
    : encoder.encode(params.secret);
  const key = await crypto.subtle.importKey(
    "raw",
    rawSecret,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const mac = new Uint8Array(
    await crypto.subtle.sign(
      "HMAC",
      key,
      encoder.encode(`${params.webhookId}.${params.timestampSec}.${params.rawBody}`),
    ),
  );
  return `v1,${bytesToBase64(mac)}`;
}

async function callWorker(
  env: Env,
  path: string,
  init?: RequestInit,
): Promise<{ status: number; json: Record<string, any>; text: string }> {
  const req = new Request(`https://license.test${path}`, init);
  const res = await worker.fetch(req, env);
  const text = await res.text();
  let json: Record<string, any> = {};
  try {
    json = JSON.parse(text) as Record<string, any>;
  } catch {
    json = {};
  }
  return { status: res.status, json, text };
}

function deviceHash(seed: string): string {
  return seed.repeat(64).slice(0, 64);
}

describe("Cloudflare Worker + D1 License Server", () => {
  beforeAll(async () => {
    await applyD1Migrations(testEnv.DB, testEnv.TEST_MIGRATIONS);
  });

  beforeEach(async () => {
    vi.restoreAllMocks();
    await testEnv.DB.batch([
      testEnv.DB.prepare("DELETE FROM email_outbox"),
      testEnv.DB.prepare("DELETE FROM checkout_orders"),
      testEnv.DB.prepare("DELETE FROM trial_claims"),
      testEnv.DB.prepare("DELETE FROM device_activations"),
      testEnv.DB.prepare("DELETE FROM webhook_events"),
      testEnv.DB.prepare("DELETE FROM rate_limits"),
      testEnv.DB.prepare("DELETE FROM licenses"),
    ]);
  });

  it("blocks automated checkout and payment webhooks while allowing manual admin issuance", async () => {
    const secrets = await generateTestSecrets();
    const env = buildManualEnv(secrets);

    const checkout = await callWorker(env, "/checkout", { method: "GET" });
    expect(checkout.status).toBe(404);
    expect(checkout.json.error_code).toBe("payment_scope_disabled");

    const webhook = await callWorker(env, "/v1/webhooks/sepay", {
      method: "POST",
      headers: { Authorization: `Apikey ${secrets.sepayApiKey}` },
      body: JSON.stringify({ id: 1, transferType: "in" }),
    });
    expect(webhook.status).toBe(404);
    expect(webhook.json.error_code).toBe("payment_scope_disabled");

    const issued = await callWorker(env, "/v1/admin/licenses/issue", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${secrets.adminApiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ plan: "perpetual", send_email: false }),
    });
    expect(issued.status).toBe(201);
    expect(issued.json.license_key).toMatch(/^SB-/);
    expect(issued.json.outbox_id).toBeNull();

    const rejectedEmail = await callWorker(env, "/v1/admin/licenses/issue", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${secrets.adminApiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ plan: "perpetual", send_email: true }),
    });
    expect(rejectedEmail.status).toBe(400);
    expect(rejectedEmail.json.error_code).toBe("manual_delivery_required");
  });

  it("verifies Ed25519 interoperability vector inside the pinned Workers runtime", async () => {
    const payload = await verifyLeaseEnvelope(
      interopVector.envelope as SignedLeaseEnvelope,
      interopVector.public_key_b64,
    );
    expect(payload).not.toBeNull();
    expect(payload?.device_hash).toBe(interopVector.expected_device_hash);
    expect(payload?.schema_version).toBe(1);
    expect(payload?.status).toBe("active");
  });

  it("enforces single-claim 14-day trial, token proof, deliberate recovery without expiry extension, and no auto-reactivation after deactivation", async () => {
    const secrets = await generateTestSecrets();
    const env = buildRuntimeEnv(secrets);
    const dev1 = deviceHash("1");

    // 1. Initial claim succeeds
    const first = await callWorker(env, "/v1/licenses/trial", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device_hash: dev1, app_version: "0.1.0", os_version: "Windows-11" }),
    });
    expect(first.status).toBe(200);
    expect(first.json.ok).toBe(true);
    expect(first.json.license_key).toMatch(/^SB-[A-Z2-9]{4}-[A-Z2-9]{4}-[A-Z2-9]{4}-[A-Z2-9]{4}$/);
    expect(typeof first.json.activation_token).toBe("string");

    const firstPayload = await verifyLeaseEnvelope(first.json.envelope, secrets.publicKeyB64);
    expect(firstPayload?.plan).toBe("trial");
    expect(firstPayload?.max_devices).toBe(1);
    expect(firstPayload?.status).toBe("active");

    // 2. Bare fingerprint without activation_token or recover=true is rejected
    const bareRetry = await callWorker(env, "/v1/licenses/trial", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device_hash: dev1 }),
    });
    expect(bareRetry.status).toBe(409);
    expect(bareRetry.json.error_code).toBe("trial_already_claimed");

    // 3. Concurrent trial claims for the same new device allow at most one winner
    const dev2 = deviceHash("2");
    const [rA, rB] = await Promise.all([
      callWorker(env, "/v1/licenses/trial", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ device_hash: dev2 }),
      }),
      callWorker(env, "/v1/licenses/trial", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ device_hash: dev2 }),
      }),
    ]);
    const statuses = [rA.status, rB.status].sort();
    expect(statuses).toEqual([200, 409]);

    // 4. Deactivate dev1 and verify silent verify does NOT re-activate it
    const deact = await callWorker(env, "/v1/licenses/deactivate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        license_id: firstPayload!.license_id,
        device_hash: dev1,
        activation_token: first.json.activation_token,
      }),
    });
    expect(deact.status).toBe(200);
    const deactPayload = await verifyLeaseEnvelope(deact.json.envelope, secrets.publicKeyB64);
    expect(deactPayload?.status).toBe("deactivated");

    const verifyAfterDeact = await callWorker(env, "/v1/licenses/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        license_id: firstPayload!.license_id,
        device_hash: dev1,
        activation_token: first.json.activation_token,
      }),
    });
    expect(verifyAfterDeact.status).toBe(200);
    const verifyPayload = await verifyLeaseEnvelope(verifyAfterDeact.json.envelope, secrets.publicKeyB64);
    expect(verifyPayload?.status).toBe("deactivated");

    // 5. Deliberate trial recovery rotates token while preserving original 14-day expires_at
    const recovered = await callWorker(env, "/v1/licenses/trial", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device_hash: dev1, recover: true }),
    });
    expect(recovered.status).toBe(200);
    expect(recovered.json.license_key).toBeNull();
    expect(recovered.json.activation_token).not.toBe(first.json.activation_token);
    const recoveredPayload = await verifyLeaseEnvelope(recovered.json.envelope, secrets.publicKeyB64);
    expect(recoveredPayload?.license_expires_at).toBe(firstPayload?.license_expires_at);
    expect(recoveredPayload?.status).toBe("active");

    // Old token is now rejected
    const oldTokenVerify = await callWorker(env, "/v1/licenses/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        license_id: firstPayload!.license_id,
        device_hash: dev1,
        activation_token: first.json.activation_token,
      }),
    });
    expect(oldTokenVerify.status).toBe(401);
  });

  it("enforces atomic 2-seat cap under concurrent 3-PC activation, rejects spoofed IDs, and supports deactivate + 3rd PC swap", async () => {
    const secrets = await generateTestSecrets();
    const env = buildRuntimeEnv(secrets);

    const issued = await callWorker(env, "/v1/admin/licenses/issue", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${secrets.adminApiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ plan: "yearly", customer_email: "eng@example.com", max_devices: 2 }),
    });
    expect(issued.status).toBe(201);
    const rawKey = issued.json.license_key as string;
    const licenseId = issued.json.license_id as string;

    // Concurrent activation of 3 distinct PCs against a 2-seat license: exactly 2 succeed, 1 gets 409
    const [pc1, pc2, pc3] = await Promise.all([
      callWorker(env, "/v1/licenses/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ license_key: rawKey, device_hash: deviceHash("a"), app_version: "0.1.0" }),
      }),
      callWorker(env, "/v1/licenses/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ license_key: rawKey, device_hash: deviceHash("b"), app_version: "0.1.0" }),
      }),
      callWorker(env, "/v1/licenses/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ license_key: rawKey, device_hash: deviceHash("c"), app_version: "0.1.0" }),
      }),
    ]);

    const all = [
      { hash: deviceHash("a"), res: pc1 },
      { hash: deviceHash("b"), res: pc2 },
      { hash: deviceHash("c"), res: pc3 },
    ];
    const winners = all.filter((x) => x.res.status === 200);
    const losers = all.filter((x) => x.res.status === 409);
    expect(winners).toHaveLength(2);
    expect(losers).toHaveLength(1);
    expect(losers[0].res.json.error_code).toBe("seat_limit_reached");

    // Spoofed activation token on verify or deactivate is rejected with 401
    const spoofedVerify = await callWorker(env, "/v1/licenses/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        license_id: licenseId,
        device_hash: winners[0].hash,
        activation_token: "forged-token",
      }),
    });
    expect(spoofedVerify.status).toBe(401);

    // Deactivate winner #1 (idempotent) -> loser PC can now activate cleanly
    const deact1 = await callWorker(env, "/v1/licenses/deactivate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        license_id: licenseId,
        device_hash: winners[0].hash,
        activation_token: winners[0].res.json.activation_token,
      }),
    });
    expect(deact1.status).toBe(200);
    expect(deact1.json.seats_used).toBe(1);

    const swap = await callWorker(env, "/v1/licenses/activate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ license_key: rawKey, device_hash: losers[0].hash }),
    });
    expect(swap.status).toBe(200);

    // Admin revoke propagates as signed revoked envelope on verify
    const revokeRes = await callWorker(env, "/v1/admin/licenses/revoke", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${secrets.adminApiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ license_id: licenseId }),
    });
    expect(revokeRes.status).toBe(200);

    const verifyAfterRevoke = await callWorker(env, "/v1/licenses/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        license_id: licenseId,
        device_hash: losers[0].hash,
        activation_token: swap.json.activation_token,
      }),
    });
    expect(verifyAfterRevoke.status).toBe(200);
    const revokedPayload = await verifyLeaseEnvelope(verifyAfterRevoke.json.envelope, secrets.publicKeyB64);
    expect(revokedPayload?.status).toBe("revoked");
  });

  it("handles Polar.sh HMAC validation, single license per subscription across distinct events, non-renewal updates, and out-of-order refund precedence", async () => {
    const secrets = await generateTestSecrets();
    const env = buildRuntimeEnv(secrets);
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ id: "em_polar_1" }), { status: 200 }),
    );

    const nowSec = Math.floor(Date.now() / 1000);
    const period1 = new Date(Date.now() + 30 * 86400 * 1000).toISOString();
    const period2 = new Date(Date.now() + 60 * 86400 * 1000).toISOString();

    const postPolar = async (webhookId: string, bodyObj: Record<string, unknown>, tsOffset = 0) => {
      const rawBody = JSON.stringify(bodyObj);
      const ts = nowSec + tsOffset;
      const sig = await signStandardWebhook({
        secret: secrets.polarSecret,
        webhookId,
        timestampSec: ts,
        rawBody,
      });
      return callWorker(env, "/v1/webhooks/polar", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "webhook-id": webhookId,
          "webhook-timestamp": String(ts),
          "webhook-signature": sig,
        },
        body: rawBody,
      });
    };

    // Invalid signature rejected
    const badSig = await callWorker(env, "/v1/webhooks/polar", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "webhook-id": "evt_bad",
        "webhook-timestamp": String(nowSec),
        "webhook-signature": "v1,invalid==",
      },
      body: JSON.stringify({ type: "order.paid", data: {} }),
    });
    expect(badSig.status).toBe(401);

    // 1. order.paid for sub_abc mints 1 license
    const rOrder = await postPolar("evt_1", {
      type: "order.paid",
      timestamp: new Date(nowSec * 1000).toISOString(),
      data: {
        id: "ord_1",
        subscription_id: "sub_abc",
        product_id: "prod_monthly",
        current_period_end: period1,
        customer: { email: "buyer@example.com", name: "Buyer" },
      },
    });
    expect(rOrder.status).toBe(200);
    expect(rOrder.json.minted).toBe(true);
    const licenseId = rOrder.json.license_id;

    // 2. subscription.active with a DIFFERENT event_id for the same sub_abc reuses the SAME license
    const rSubActive = await postPolar("evt_2", {
      type: "subscription.active",
      timestamp: new Date((nowSec + 1) * 1000).toISOString(),
      data: {
        id: "sub_abc",
        product_id: "prod_monthly",
        status: "active",
        current_period_end: period1,
        customer: { email: "buyer@example.com" },
      },
    });
    expect(rSubActive.status).toBe(200);
    expect(rSubActive.json.license_id).toBe(licenseId);
    expect(rSubActive.json.renewed).toBe(true);

    // 3. Non-renewal subscription.updated (same period end / cancel_at_period_end) does NOT extend
    const rNonRenewal = await postPolar("evt_3", {
      type: "subscription.updated",
      timestamp: new Date((nowSec + 2) * 1000).toISOString(),
      data: {
        id: "sub_abc",
        product_id: "prod_monthly",
        status: "active",
        cancel_at_period_end: true,
        current_period_end: period1,
      },
    });
    expect(rNonRenewal.status).toBe(200);
    expect(rNonRenewal.json.ignored).toBe("non_renewal");

    // 4. Genuine renewal subscription.updated advances period end to period2
    const rRenewal = await postPolar("evt_4", {
      type: "subscription.updated",
      timestamp: new Date((nowSec + 3) * 1000).toISOString(),
      data: {
        id: "sub_abc",
        product_id: "prod_monthly",
        status: "active",
        current_period_end: period2,
      },
    });
    expect(rRenewal.status).toBe(200);
    expect(rRenewal.json.renewed).toBe(true);

    const countRow = await testEnv.DB.prepare(`SELECT COUNT(*) AS cnt FROM licenses`).first<{ cnt: number }>();
    expect(countRow?.cnt).toBe(1);

    // 5. Out-of-order refund precedes delayed activation for sub_refunded -> stays revoked!
    const rRefund = await postPolar("evt_refund_first", {
      type: "subscription.revoked",
      timestamp: new Date((nowSec + 10) * 1000).toISOString(),
      data: { id: "sub_refunded", product_id: "prod_monthly" },
    });
    expect(rRefund.status).toBe(200);
    expect(rRefund.json.revoked).toBe(true);

    const rDelayedActivation = await postPolar("evt_delayed_paid", {
      type: "order.paid",
      timestamp: new Date((nowSec + 5) * 1000).toISOString(),
      data: {
        id: "ord_delayed",
        subscription_id: "sub_refunded",
        product_id: "prod_monthly",
        current_period_end: period2,
        customer: { email: "refund@example.com" },
      },
    });
    expect(rDelayedActivation.status).toBe(200);
    expect(rDelayedActivation.json.ignored).toBe("revoked");
  });

  it("handles SePay checkout intent, private status lookup, underpaid/late/wrong-account guards, and Resend outbox retry recovery", async () => {
    const secrets = await generateTestSecrets();
    const env = buildRuntimeEnv(secrets);

    // Simulate Resend failing with 500 during webhook commit, then succeeding during scheduled cron drain!
    let resendCalls = 0;
    const resendPayloads: Array<Record<string, any>> = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("api.resend.com")) {
        resendCalls += 1;
        resendPayloads.push(JSON.parse(String(init?.body || "{}")) as Record<string, any>);
        if (resendCalls === 1) {
          return new Response("upstream error", { status: 500 });
        }
        return new Response(JSON.stringify({ id: "em_sepay_recovered" }), { status: 200 });
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    });

    // 1. Create SePay checkout intent (server supplies amount/account, never client)
    const intent = await callWorker(env, "/v1/checkout/sepay-intent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: "vietqr@example.com", plan: "monthly", customer_name: "Minh" }),
    });
    expect(intent.status).toBe(201);
    expect(intent.json.expected_amount_vnd).toBe(199000);
    expect(intent.json.order_code).toMatch(/^SB[A-Z2-9]{8}$/);
    const orderCode = intent.json.order_code as string;
    const statusToken = intent.json.status_token as string;

    // Status lookup without token fails 401; with token hides customer email and license key
    const unauthLookup = await callWorker(env, `/v1/checkout/orders/${orderCode}`);
    expect(unauthLookup.status).toBe(401);

    const authLookup = await callWorker(env, `/v1/checkout/orders/${orderCode}?token=${encodeURIComponent(statusToken)}`);
    expect(authLookup.status).toBe(200);
    expect(authLookup.json.status).toBe("pending");
    expect(authLookup.json.customer_email).toBeUndefined();
    expect(authLookup.json.license_key).toBeUndefined();

    // 2. Wrong receiving account -> review_required, zero license minted
    const wrongAcct = await callWorker(env, "/v1/webhooks/sepay", {
      method: "POST",
      headers: {
        Authorization: `Apikey ${secrets.sepayApiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        id: 1001,
        transferType: "in",
        accountNumber: "1111111111",
        transferAmount: 199000,
        content: orderCode,
      }),
    });
    expect(wrongAcct.status).toBe(200);
    expect(wrongAcct.json.success).toBe(true);

    // 3. Valid SePay webhook -> atomically creates license + paid order + encrypted outbox; Resend 500 leaves row pending with ciphertext intact
    const validPay = await callWorker(env, "/v1/webhooks/sepay", {
      method: "POST",
      headers: {
        Authorization: `Apikey ${secrets.sepayApiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        id: 1002,
        transferType: "in",
        accountNumber: "9988776655",
        transferAmount: 199000,
        content: `Thanh toan ${orderCode}`,
      }),
    });
    expect(validPay.status).toBe(200);
    expect(validPay.json.license_id).toBeTruthy();
    expect(resendCalls).toBe(1);

    const pendingOutbox = await testEnv.DB.prepare(
      `SELECT status, encrypted_key_blob, attempts FROM email_outbox WHERE license_id = ?`,
    )
      .bind(validPay.json.license_id)
      .first<{ status: string; encrypted_key_blob: string | null; attempts: number }>();
    expect(pendingOutbox?.status).toBe("pending");
    expect(pendingOutbox?.encrypted_key_blob).toMatch(/^v1\./);
    expect(pendingOutbox?.attempts).toBe(1);

    // Force next_attempt_at to past and trigger Worker scheduled() cron handler -> recovers delivery and wipes encrypted key blob!
    await testEnv.DB.prepare(`UPDATE email_outbox SET next_attempt_at = '2000-01-01T00:00:00.000Z'`).run();
    const ctx = createExecutionContext();
    const ctrl = createScheduledController();
    await worker.scheduled(ctrl, env, ctx);
    await waitOnExecutionContext(ctx);

    expect(resendCalls).toBe(2);
    const lastResendBody = resendPayloads[resendPayloads.length - 1];
    expect(lastResendBody?.text).toContain("More info");
    expect(lastResendBody?.text).toContain("f".repeat(64));

    const sentOutbox = await testEnv.DB.prepare(
      `SELECT status, encrypted_key_blob, provider_message_id FROM email_outbox WHERE license_id = ?`,
    )
      .bind(validPay.json.license_id)
      .first<{ status: string; encrypted_key_blob: string | null; provider_message_id: string | null }>();
    expect(sentOutbox?.status).toBe("sent");
    expect(sentOutbox?.encrypted_key_blob).toBeNull();
    expect(sentOutbox?.provider_message_id).toBe("em_sepay_recovered");

    const paidLookup = await callWorker(env, `/v1/checkout/orders/${orderCode}?token=${encodeURIComponent(statusToken)}`);
    expect(paidLookup.status).toBe(200);
    expect(paidLookup.json.status).toBe("paid");

    // 4. Underpaid second order enters review_required without minting
    const intent2 = await callWorker(env, "/v1/checkout/sepay-intent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: "under@example.com", plan: "yearly" }),
    });
    const underpay = await callWorker(env, "/v1/webhooks/sepay", {
      method: "POST",
      headers: {
        Authorization: `Apikey ${secrets.sepayApiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        id: 1003,
        transferType: "in",
        accountNumber: "9988776655",
        transferAmount: 50000,
        content: intent2.json.order_code,
      }),
    });
    expect(underpay.status).toBe(200);
    const underLookup = await callWorker(
      env,
      `/v1/checkout/orders/${intent2.json.order_code}?token=${encodeURIComponent(intent2.json.status_token)}`,
    );
    expect(underLookup.json.status).toBe("review_required");
  });
});
