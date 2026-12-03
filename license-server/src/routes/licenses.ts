import { getClientIp, jsonResponse, readJsonBody } from "../http.ts";
import {
  activateLicenseKey,
  checkRateLimit,
  claimOrRecoverTrial,
  deactivateDeviceSeat,
  verifyDeviceLease,
} from "../services/license-service.ts";
import type { Env } from "../types.ts";

export async function handleLicenseRoute(
  request: Request,
  env: Env,
  pathname: string,
): Promise<Response | null> {
  if (request.method !== "POST") {
    return null;
  }

  const clientIp = getClientIp(request);

  if (pathname === "/v1/licenses/trial") {
    const allowed = await checkRateLimit({
      db: env.DB,
      bucketKey: `trial:${clientIp}`,
      maxHits: 12,
      windowSeconds: 300,
    });
    if (!allowed) {
      return jsonResponse(
        { ok: false, error_code: "rate_limited", message: "Too many trial requests. Please try again shortly." },
        429,
      );
    }
    const body = await readJsonBody(request);
    if (!body) {
      return jsonResponse({ ok: false, error_code: "invalid_json", message: "Invalid JSON payload." }, 400);
    }
    const res = await claimOrRecoverTrial(env, body);
    return jsonResponse(res.body, res.status);
  }

  if (pathname === "/v1/licenses/activate") {
    const allowed = await checkRateLimit({
      db: env.DB,
      bucketKey: `activate:${clientIp}`,
      maxHits: 20,
      windowSeconds: 300,
    });
    if (!allowed) {
      return jsonResponse(
        { ok: false, error_code: "rate_limited", message: "Too many activation attempts. Please wait a few minutes." },
        429,
      );
    }
    const body = await readJsonBody(request);
    if (!body) {
      return jsonResponse({ ok: false, error_code: "invalid_json", message: "Invalid JSON payload." }, 400);
    }
    const res = await activateLicenseKey(env, body);
    return jsonResponse(res.body, res.status);
  }

  if (pathname === "/v1/licenses/verify") {
    const body = await readJsonBody(request);
    if (!body) {
      return jsonResponse({ ok: false, error_code: "invalid_json", message: "Invalid JSON payload." }, 400);
    }
    const res = await verifyDeviceLease(env, body);
    return jsonResponse(res.body, res.status);
  }

  if (pathname === "/v1/licenses/deactivate") {
    const body = await readJsonBody(request);
    if (!body) {
      return jsonResponse({ ok: false, error_code: "invalid_json", message: "Invalid JSON payload." }, 400);
    }
    const res = await deactivateDeviceSeat(env, body);
    return jsonResponse(res.body, res.status);
  }

  return null;
}
