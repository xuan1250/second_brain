import { normalizeLicenseKey, sha256Hex, timingSafeEqualString } from "../crypto.ts";
import { jsonResponse, readJsonBody } from "../http.ts";
import { drainEmailOutbox } from "../services/email-service.ts";
import { isManualIssuanceOnly } from "../services/production-config.ts";
import { issueLicenseWithOutbox, reissueLicenseKey } from "../services/license-service.ts";
import type { DeviceActivationRow, Env, LicenseRow, PaidLicensePlan } from "../types.ts";

async function authorizeAdmin(request: Request, env: Env): Promise<boolean> {
  const adminKey = env.ADMIN_API_KEY?.trim();
  if (!adminKey) return false;
  const auth = (request.headers.get("Authorization") || "").trim();
  const prefix = "Bearer ";
  const token = auth.startsWith(prefix) ? auth.slice(prefix.length).trim() : "";
  if (!token) return false;
  return timingSafeEqualString(token, adminKey);
}

export async function handleAdminRoute(
  request: Request,
  env: Env,
  pathname: string,
): Promise<Response | null> {
  if (!pathname.startsWith("/v1/admin/")) {
    return null;
  }

  if (!(await authorizeAdmin(request, env))) {
    return jsonResponse({ ok: false, error_code: "unauthorized", message: "Valid admin Bearer token required." }, 401);
  }

  if (request.method === "POST" && pathname === "/v1/admin/licenses/issue") {
    const body = await readJsonBody<{
      plan?: unknown;
      customer_email?: unknown;
      customer_name?: unknown;
      max_devices?: unknown;
      duration_days?: unknown;
      external_ref?: unknown;
      send_email?: unknown;
    }>(request);
    if (!body) {
      return jsonResponse({ ok: false, error_code: "invalid_json" }, 400);
    }
    const plan = body.plan;
    if (plan !== "monthly" && plan !== "yearly" && plan !== "perpetual" && plan !== "trial") {
      return jsonResponse({ ok: false, error_code: "invalid_plan" }, 400);
    }
    const customerEmail =
      typeof body.customer_email === "string" && body.customer_email.trim()
        ? body.customer_email.trim().toLowerCase()
        : null;
    const customerName =
      typeof body.customer_name === "string" && body.customer_name.trim()
        ? body.customer_name.trim()
        : null;
    const maxDevices =
      typeof body.max_devices === "number" && body.max_devices >= 1 && body.max_devices <= 50
        ? Math.floor(body.max_devices)
        : plan === "trial"
          ? 1
          : 2;
    const durationDays =
      typeof body.duration_days === "number" && body.duration_days > 0
        ? Math.floor(body.duration_days)
        : undefined;
    const externalRef =
      typeof body.external_ref === "string" && body.external_ref.trim()
        ? body.external_ref.trim()
        : null;
    const sendEmail = body.send_email === true;
    if (isManualIssuanceOnly(env) && sendEmail) {
      return jsonResponse(
        { ok: false, error_code: "manual_delivery_required", message: "Manual issuance mode requires administrator-controlled key delivery." },
        400,
      );
    }

    const issued = await issueLicenseWithOutbox(env, {
      plan: plan as PaidLicensePlan | "trial",
      customerEmail,
      customerName,
      maxDevices,
      durationDays,
      externalRef,
      provider: "admin",
      sendEmail,
      idempotencyKeyPrefix: "admin",
    });

    return jsonResponse(
      {
        ok: true,
        license_id: issued.licenseId,
        license_key: issued.rawKey,
        masked_key: issued.maskedKey,
        expires_at: issued.expiresAt,
        outbox_id: issued.outboxId,
      },
      201,
    );
  }

  if (request.method === "POST" && pathname === "/v1/admin/licenses/revoke") {
    const body = await readJsonBody<{ license_id?: unknown; license_key?: unknown }>(request);
    if (!body) {
      return jsonResponse({ ok: false, error_code: "invalid_json" }, 400);
    }

    let license: LicenseRow | null = null;
    if (typeof body.license_id === "string" && body.license_id.trim()) {
      license = await env.DB.prepare(`SELECT * FROM licenses WHERE id = ?`)
        .bind(body.license_id.trim())
        .first<LicenseRow>();
    } else if (typeof body.license_key === "string" && body.license_key.trim()) {
      const keyHash = await sha256Hex(normalizeLicenseKey(body.license_key));
      license = await env.DB.prepare(`SELECT * FROM licenses WHERE key_hash = ?`)
        .bind(keyHash)
        .first<LicenseRow>();
    } else {
      return jsonResponse({ ok: false, error_code: "missing_identifier" }, 400);
    }

    if (!license) {
      return jsonResponse({ ok: false, error_code: "not_found" }, 404);
    }

    const nowIso = new Date().toISOString();
    await env.DB.batch([
      env.DB.prepare(
        `UPDATE licenses
         SET status = 'revoked', revoked_at = COALESCE(revoked_at, ?), updated_at = ?
         WHERE id = ?`,
      ).bind(nowIso, nowIso, license.id),
      env.DB.prepare(
        `UPDATE email_outbox
         SET status = 'failed', encrypted_key_blob = NULL, last_error = 'license_revoked', updated_at = ?
         WHERE license_id = ? AND status = 'pending'`,
      ).bind(nowIso, license.id),
    ]);

    return jsonResponse({ ok: true, license_id: license.id, status: "revoked" }, 200);
  }

  const reissueMatch = pathname.match(/^\/v1\/admin\/licenses\/([^/]+)\/reissue-key$/);
  if (request.method === "POST" && reissueMatch) {
    const body = (await readJsonBody<{ send_email?: unknown }>(request)) ?? {};
    const sendEmail = body.send_email === true;
    if (isManualIssuanceOnly(env) && sendEmail) {
      return jsonResponse(
        { ok: false, error_code: "manual_delivery_required", message: "Manual issuance mode requires administrator-controlled key delivery." },
        400,
      );
    }
    const res = await reissueLicenseKey(env, {
      licenseId: reissueMatch[1],
      sendEmail,
    });
    return jsonResponse(res.body, res.status);
  }

  if (request.method === "POST" && pathname === "/v1/admin/outbox/drain") {
    const stats = await drainEmailOutbox(env);
    return jsonResponse({ ok: true, ...stats }, 200);
  }

  const detailMatch = pathname.match(/^\/v1\/admin\/licenses\/([^/]+)$/);
  if (request.method === "GET" && detailMatch) {
    const licenseId = detailMatch[1];
    const license = await env.DB.prepare(`SELECT * FROM licenses WHERE id = ?`)
      .bind(licenseId)
      .first<LicenseRow>();
    if (!license) {
      return jsonResponse({ ok: false, error_code: "not_found" }, 404);
    }
    const devicesRes = await env.DB.prepare(
      `SELECT id, license_id, device_hash, app_version, os_version, activated_at, last_seen_at, deactivated_at
       FROM device_activations WHERE license_id = ? ORDER BY activated_at ASC`,
    )
      .bind(licenseId)
      .all<Omit<DeviceActivationRow, "activation_token_hash">>();

    return jsonResponse(
      {
        ok: true,
        license: {
          id: license.id,
          masked_key: license.masked_key,
          customer_email: license.customer_email,
          customer_name: license.customer_name,
          plan: license.plan,
          status: license.status,
          max_devices: license.max_devices,
          lease_ttl_seconds: license.lease_ttl_seconds,
          provider: license.provider,
          provider_subscription_id: license.provider_subscription_id,
          provider_order_id: license.provider_order_id,
          expires_at: license.expires_at,
          revoked_at: license.revoked_at,
          created_at: license.created_at,
          updated_at: license.updated_at,
        },
        devices: devicesRes.results ?? [],
      },
      200,
    );
  }

  return null;
}
