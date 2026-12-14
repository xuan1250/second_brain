import {
  generateLicenseKey,
  isValidDeviceHash,
  maskEmail,
  maskLicenseKey,
  normalizeLicenseKey,
  randomTokenBase64Url,
  sha256Hex,
  signLeaseEnvelope,
  timingSafeEqualString,
} from "../crypto.ts";
import type {
  DeviceActivationRow,
  Env,
  LicensePlan,
  LicenseRecordStatus,
  LicenseRow,
  PaidLicensePlan,
  ServiceResult,
  SignedLeaseEnvelope,
  SignedLeasePayload,
  SignedLeaseStatus,
} from "../types.ts";
import { drainEmailOutbox, prepareOutboxInsertStatement } from "./email-service.ts";
import { isManualIssuanceOnly } from "./production-config.ts";

const TRIAL_DURATION_MS = 14 * 24 * 60 * 60 * 1000;
const DEFAULT_LEASE_TTL_SECONDS = 86400;

function computeEffectiveStatus(license: LicenseRow, nowMs: number): LicenseRecordStatus {
  if (license.status === "revoked") {
    return "revoked";
  }
  if (license.status === "expired") {
    return "expired";
  }
  if (license.expires_at && Date.parse(license.expires_at) <= nowMs) {
    return "expired";
  }
  return "active";
}

function computeLeaseExpiresAt(
  license: LicenseRow,
  leaseStatus: SignedLeaseStatus,
  nowMs: number,
): string {
  if (leaseStatus !== "active") {
    return new Date(nowMs).toISOString();
  }
  const ttlMs = Math.max(60, license.lease_ttl_seconds || DEFAULT_LEASE_TTL_SECONDS) * 1000;
  let leaseEndMs = nowMs + ttlMs;
  if (license.expires_at) {
    const licEndMs = Date.parse(license.expires_at);
    if (Number.isFinite(licEndMs)) {
      leaseEndMs = Math.min(leaseEndMs, licEndMs);
    }
  }
  return new Date(leaseEndMs).toISOString();
}

async function buildSignedEnvelope(params: {
  env: Env;
  license: LicenseRow;
  leaseStatus: SignedLeaseStatus;
  deviceHash: string;
  seatsUsed: number;
  nowMs: number;
}): Promise<SignedLeaseEnvelope> {
  const privateKey = params.env.ED25519_PRIVATE_KEY_B64?.trim();
  if (!privateKey) {
    throw new Error("ED25519_PRIVATE_KEY_B64 secret is not configured");
  }
  const payload: SignedLeasePayload = {
    schema_version: 1,
    license_id: params.license.id,
    plan: params.license.plan,
    status: params.leaseStatus,
    masked_key: params.license.masked_key,
    customer_email_masked: maskEmail(params.license.customer_email),
    device_hash: params.deviceHash,
    max_devices: params.license.max_devices,
    seats_used: params.seatsUsed,
    issued_at: new Date(params.nowMs).toISOString(),
    lease_expires_at: computeLeaseExpiresAt(params.license, params.leaseStatus, params.nowMs),
    license_expires_at: params.license.expires_at,
  };
  return signLeaseEnvelope(payload, privateKey);
}

async function countActiveSeats(db: D1Database, licenseId: string): Promise<number> {
  const row = await db
    .prepare(
      `SELECT COUNT(*) AS cnt FROM device_activations
       WHERE license_id = ? AND deactivated_at IS NULL`,
    )
    .bind(licenseId)
    .first<{ cnt: number }>();
  return Number(row?.cnt ?? 0);
}

export async function checkRateLimit(params: {
  db: D1Database;
  bucketKey: string;
  maxHits: number;
  windowSeconds: number;
  nowMs?: number;
}): Promise<boolean> {
  const nowSec = Math.floor((params.nowMs ?? Date.now()) / 1000);
  const windowStart = Math.floor(nowSec / params.windowSeconds) * params.windowSeconds;
  const row = await params.db
    .prepare(
      `INSERT INTO rate_limits (bucket_key, window_start, hit_count)
       VALUES (?, ?, 1)
       ON CONFLICT(bucket_key) DO UPDATE SET
         hit_count = CASE
           WHEN rate_limits.window_start = excluded.window_start THEN rate_limits.hit_count + 1
           ELSE 1
         END,
         window_start = excluded.window_start
       RETURNING hit_count`,
    )
    .bind(params.bucketKey, windowStart)
    .first<{ hit_count: number }>();
  return Number(row?.hit_count ?? 1) <= params.maxHits;
}

export async function claimOrRecoverTrial(
  env: Env,
  input: {
    device_hash?: unknown;
    activation_token?: unknown;
    recover?: unknown;
    app_version?: unknown;
    os_version?: unknown;
  },
  nowMs = Date.now(),
): Promise<ServiceResult<Record<string, unknown>>> {
  if (!isValidDeviceHash(input.device_hash)) {
    return {
      status: 400,
      body: { ok: false, error_code: "invalid_device_hash", message: "device_hash must be a 64-char hex SHA-256." },
    };
  }
  const deviceHash = input.device_hash;
  const appVersion = typeof input.app_version === "string" ? input.app_version.slice(0, 64) : null;
  const osVersion = typeof input.os_version === "string" ? input.os_version.slice(0, 128) : null;
  const recover = input.recover === true;
  const providedToken = typeof input.activation_token === "string" ? input.activation_token.trim() : "";
  const nowIso = new Date(nowMs).toISOString();

  const existingClaim = await env.DB.prepare(
    `SELECT l.* FROM trial_claims tc
     JOIN licenses l ON l.id = tc.license_id
     WHERE tc.device_hash = ?`,
  )
    .bind(deviceHash)
    .first<LicenseRow>();

  if (!existingClaim) {
    const licenseId = crypto.randomUUID();
    const rawKey = generateLicenseKey();
    const keyHash = await sha256Hex(normalizeLicenseKey(rawKey));
    const maskedKey = maskLicenseKey(rawKey);
    const expiresAt = new Date(nowMs + TRIAL_DURATION_MS).toISOString();
    const activationId = crypto.randomUUID();
    const activationToken = randomTokenBase64Url(32);
    const activationTokenHash = await sha256Hex(activationToken);

    try {
      await env.DB.batch([
        env.DB.prepare(
          `INSERT INTO licenses (
            id, key_hash, masked_key, customer_email, customer_name,
            plan, status, max_devices, lease_ttl_seconds,
            external_ref, provider, provider_subscription_id, provider_order_id,
            last_provider_event_ts, revoked_at, expires_at, created_at, updated_at
          ) VALUES (?, ?, ?, NULL, NULL, 'trial', 'active', 1, ?, NULL, 'trial', NULL, NULL, NULL, NULL, ?, ?, ?)`,
        ).bind(licenseId, keyHash, maskedKey, DEFAULT_LEASE_TTL_SECONDS, expiresAt, nowIso, nowIso),
        env.DB.prepare(
          `INSERT INTO trial_claims (device_hash, license_id, claimed_at) VALUES (?, ?, ?)`,
        ).bind(deviceHash, licenseId, nowIso),
        env.DB.prepare(
          `INSERT INTO device_activations (
            id, license_id, device_hash, activation_token_hash, app_version, os_version,
            activated_at, last_seen_at, deactivated_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)`,
        ).bind(activationId, licenseId, deviceHash, activationTokenHash, appVersion, osVersion, nowIso, nowIso),
      ]);

      const createdLicense = await env.DB.prepare(`SELECT * FROM licenses WHERE id = ?`)
        .bind(licenseId)
        .first<LicenseRow>();
      if (!createdLicense) {
        throw new Error("Created trial license could not be reloaded");
      }

      const envelope = await buildSignedEnvelope({
        env,
        license: createdLicense,
        leaseStatus: "active",
        deviceHash,
        seatsUsed: 1,
        nowMs,
      });

      return {
        status: 200,
        body: {
          ok: true,
          license_key: rawKey,
          activation_token: activationToken,
          envelope,
        },
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message.toLowerCase() : "";
      if (!msg.includes("unique") && !msg.includes("constraint")) {
        throw err;
      }
      // Concurrent trial claim raced on trial_claims(device_hash); re-evaluate cleanly below.
      const racedClaim = await env.DB.prepare(
        `SELECT l.* FROM trial_claims tc
         JOIN licenses l ON l.id = tc.license_id
         WHERE tc.device_hash = ?`,
      )
        .bind(deviceHash)
        .first<LicenseRow>();
      if (!racedClaim) {
        throw err;
      }
      return {
        status: 409,
        body: {
          ok: false,
          error_code: "trial_already_claimed",
          message: "A 14-day trial has already been claimed on this machine.",
        },
      };
    }
  }

  const effectiveStatus = computeEffectiveStatus(existingClaim, nowMs);
  if (effectiveStatus !== "active") {
    if (existingClaim.status === "active" && effectiveStatus === "expired") {
      await env.DB.prepare(`UPDATE licenses SET status = 'expired', updated_at = ? WHERE id = ?`)
        .bind(nowIso, existingClaim.id)
        .run();
    }
    return {
      status: 409,
      body: {
        ok: false,
        error_code: "trial_already_used",
        message: "The 14-day free trial for this machine has already ended.",
      },
    };
  }

  const activationRow = await env.DB.prepare(
    `SELECT * FROM device_activations WHERE license_id = ? AND device_hash = ?`,
  )
    .bind(existingClaim.id, deviceHash)
    .first<DeviceActivationRow>();

  if (providedToken) {
    if (!activationRow) {
      return {
        status: 401,
        body: { ok: false, error_code: "invalid_credentials", message: "Invalid trial activation token." },
      };
    }
    const tokenMatches = await timingSafeEqualString(
      await sha256Hex(providedToken),
      activationRow.activation_token_hash,
    );
    if (!tokenMatches) {
      return {
        status: 401,
        body: { ok: false, error_code: "invalid_credentials", message: "Invalid trial activation token." },
      };
    }
    if (activationRow.deactivated_at && !recover) {
      return {
        status: 409,
        body: {
          ok: false,
          error_code: "trial_deactivated",
          message: "This trial seat was deactivated. Request explicit trial recovery or activate a license key.",
        },
      };
    }
    if (activationRow.deactivated_at && recover) {
      const rotatedToken = randomTokenBase64Url(32);
      const rotatedHash = await sha256Hex(rotatedToken);
      await env.DB.prepare(
        `UPDATE device_activations
         SET activation_token_hash = ?, app_version = COALESCE(?, app_version), os_version = COALESCE(?, os_version),
             last_seen_at = ?, deactivated_at = NULL
         WHERE id = ?`,
      )
        .bind(rotatedHash, appVersion, osVersion, nowIso, activationRow.id)
        .run();
      const envelope = await buildSignedEnvelope({
        env,
        license: existingClaim,
        leaseStatus: "active",
        deviceHash,
        seatsUsed: 1,
        nowMs,
      });
      return {
        status: 200,
        body: {
          ok: true,
          license_key: null,
          activation_token: rotatedToken,
          envelope,
        },
      };
    }

    await env.DB.prepare(
      `UPDATE device_activations
       SET app_version = COALESCE(?, app_version), os_version = COALESCE(?, os_version), last_seen_at = ?
       WHERE id = ?`,
    )
      .bind(appVersion, osVersion, nowIso, activationRow.id)
      .run();

    const envelope = await buildSignedEnvelope({
      env,
      license: existingClaim,
      leaseStatus: "active",
      deviceHash,
      seatsUsed: 1,
      nowMs,
    });
    return {
      status: 200,
      body: {
        ok: true,
        license_key: null,
        activation_token: providedToken,
        envelope,
      },
    };
  }

  if (!recover) {
    return {
      status: 409,
      body: {
        ok: false,
        error_code: "trial_already_claimed",
        message: "A 14-day trial was already claimed on this PC. Use explicit trial recovery if local state was lost.",
      },
    };
  }

  // Deliberate trial recovery rotates the device activation token without extending the original 14-day expiry.
  const rotatedToken = randomTokenBase64Url(32);
  const rotatedHash = await sha256Hex(rotatedToken);
  const activationId = crypto.randomUUID();

  await env.DB.prepare(
    `INSERT INTO device_activations (
      id, license_id, device_hash, activation_token_hash, app_version, os_version,
      activated_at, last_seen_at, deactivated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
    ON CONFLICT(license_id, device_hash) DO UPDATE SET
      activation_token_hash = excluded.activation_token_hash,
      app_version = COALESCE(excluded.app_version, device_activations.app_version),
      os_version = COALESCE(excluded.os_version, device_activations.os_version),
      last_seen_at = excluded.last_seen_at,
      deactivated_at = NULL`,
  )
    .bind(activationId, existingClaim.id, deviceHash, rotatedHash, appVersion, osVersion, nowIso, nowIso)
    .run();

  const envelope = await buildSignedEnvelope({
    env,
    license: existingClaim,
    leaseStatus: "active",
    deviceHash,
    seatsUsed: 1,
    nowMs,
  });
  return {
    status: 200,
    body: {
      ok: true,
      license_key: null,
      activation_token: rotatedToken,
      envelope,
    },
  };
}

export async function activateLicenseKey(
  env: Env,
  input: {
    license_key?: unknown;
    device_hash?: unknown;
    app_version?: unknown;
    os_version?: unknown;
  },
  nowMs = Date.now(),
): Promise<ServiceResult<Record<string, unknown>>> {
  if (typeof input.license_key !== "string" || !input.license_key.trim()) {
    return {
      status: 400,
      body: { ok: false, error_code: "invalid_key", message: "License key is required." },
    };
  }
  if (!isValidDeviceHash(input.device_hash)) {
    return {
      status: 400,
      body: { ok: false, error_code: "invalid_device_hash", message: "device_hash must be a 64-char hex SHA-256." },
    };
  }

  const normalizedKey = normalizeLicenseKey(input.license_key);
  const keyHash = await sha256Hex(normalizedKey);
  const deviceHash = input.device_hash;
  const appVersion = typeof input.app_version === "string" ? input.app_version.slice(0, 64) : null;
  const osVersion = typeof input.os_version === "string" ? input.os_version.slice(0, 128) : null;
  const nowIso = new Date(nowMs).toISOString();

  const license = await env.DB.prepare(`SELECT * FROM licenses WHERE key_hash = ?`)
    .bind(keyHash)
    .first<LicenseRow>();

  if (!license) {
    return {
      status: 404,
      body: { ok: false, error_code: "invalid_key", message: "License key was not found." },
    };
  }

  const effectiveStatus = computeEffectiveStatus(license, nowMs);
  if (effectiveStatus === "revoked") {
    return {
      status: 403,
      body: { ok: false, error_code: "license_revoked", message: "This license key has been revoked." },
    };
  }
  if (effectiveStatus === "expired") {
    if (license.status === "active") {
      await env.DB.prepare(`UPDATE licenses SET status = 'expired', updated_at = ? WHERE id = ?`)
        .bind(nowIso, license.id)
        .run();
    }
    return {
      status: 402,
      body: { ok: false, error_code: "license_expired", message: "This license subscription has expired." },
    };
  }

  const activationId = crypto.randomUUID();
  const activationToken = randomTokenBase64Url(32);
  const activationTokenHash = await sha256Hex(activationToken);

  // Conditional atomic seat claim inside a single D1 write statement prevents concurrent 3rd-PC races.
  const insertRes = await env.DB.prepare(
    `INSERT INTO device_activations (
      id, license_id, device_hash, activation_token_hash, app_version, os_version,
      activated_at, last_seen_at, deactivated_at
    )
    SELECT ?, ?, ?, ?, ?, ?, ?, ?, NULL
    WHERE EXISTS (
      SELECT 1 FROM licenses
      WHERE id = ? AND status = 'active' AND (expires_at IS NULL OR expires_at > ?)
    )
    AND (
      EXISTS (
        SELECT 1 FROM device_activations
        WHERE license_id = ? AND device_hash = ? AND deactivated_at IS NULL
      )
      OR (
        SELECT COUNT(*) FROM device_activations
        WHERE license_id = ? AND deactivated_at IS NULL
      ) < (SELECT max_devices FROM licenses WHERE id = ?)
    )
    ON CONFLICT(license_id, device_hash) DO UPDATE SET
      activation_token_hash = excluded.activation_token_hash,
      app_version = excluded.app_version,
      os_version = excluded.os_version,
      last_seen_at = excluded.last_seen_at,
      deactivated_at = NULL`,
  )
    .bind(
      activationId,
      license.id,
      deviceHash,
      activationTokenHash,
      appVersion,
      osVersion,
      nowIso,
      nowIso,
      license.id,
      nowIso,
      license.id,
      deviceHash,
      license.id,
      license.id,
    )
    .run();

  if (Number(insertRes.meta?.changes ?? 0) === 0) {
    const seatsUsed = await countActiveSeats(env.DB, license.id);
    const refreshed = await env.DB.prepare(`SELECT * FROM licenses WHERE id = ?`)
      .bind(license.id)
      .first<LicenseRow>();
    if (refreshed && computeEffectiveStatus(refreshed, nowMs) === "revoked") {
      return {
        status: 403,
        body: { ok: false, error_code: "license_revoked", message: "This license key has been revoked." },
      };
    }
    if (refreshed && computeEffectiveStatus(refreshed, nowMs) === "expired") {
      return {
        status: 402,
        body: { ok: false, error_code: "license_expired", message: "This license subscription has expired." },
      };
    }
    return {
      status: 409,
      body: {
        ok: false,
        error_code: "seat_limit_reached",
        max_devices: license.max_devices,
        seats_used: seatsUsed,
        message: `Seat limit reached (${seatsUsed} of ${license.max_devices} PCs active). Deactivate another PC first.`,
      },
    };
  }

  const seatsUsed = await countActiveSeats(env.DB, license.id);
  const envelope = await buildSignedEnvelope({
    env,
    license,
    leaseStatus: "active",
    deviceHash,
    seatsUsed,
    nowMs,
  });

  return {
    status: 200,
    body: {
      ok: true,
      activation_token: activationToken,
      envelope,
    },
  };
}

export async function verifyDeviceLease(
  env: Env,
  input: {
    activation_token?: unknown;
    license_id?: unknown;
    device_hash?: unknown;
    app_version?: unknown;
    os_version?: unknown;
  },
  nowMs = Date.now(),
): Promise<ServiceResult<Record<string, unknown>>> {
  const activationToken = typeof input.activation_token === "string" ? input.activation_token.trim() : "";
  const licenseId = typeof input.license_id === "string" ? input.license_id.trim() : "";
  if (!activationToken || !licenseId || !isValidDeviceHash(input.device_hash)) {
    return {
      status: 401,
      body: { ok: false, error_code: "invalid_credentials", message: "Valid activation credentials are required." },
    };
  }

  const deviceHash = input.device_hash;
  const appVersion = typeof input.app_version === "string" ? input.app_version.slice(0, 64) : null;
  const osVersion = typeof input.os_version === "string" ? input.os_version.slice(0, 128) : null;
  const nowIso = new Date(nowMs).toISOString();

  const license = await env.DB.prepare(`SELECT * FROM licenses WHERE id = ?`)
    .bind(licenseId)
    .first<LicenseRow>();
  const activation = await env.DB.prepare(
    `SELECT * FROM device_activations WHERE license_id = ? AND device_hash = ?`,
  )
    .bind(licenseId, deviceHash)
    .first<DeviceActivationRow>();

  if (!license || !activation) {
    return {
      status: 401,
      body: { ok: false, error_code: "invalid_credentials", message: "Activation record not found." },
    };
  }

  const tokenMatches = await timingSafeEqualString(
    await sha256Hex(activationToken),
    activation.activation_token_hash,
  );
  if (!tokenMatches) {
    return {
      status: 401,
      body: { ok: false, error_code: "invalid_credentials", message: "Invalid activation token." },
    };
  }

  const seatsUsed = await countActiveSeats(env.DB, license.id);
  if (activation.deactivated_at !== null) {
    const envelope = await buildSignedEnvelope({
      env,
      license,
      leaseStatus: "deactivated",
      deviceHash,
      seatsUsed,
      nowMs,
    });
    return { status: 200, body: { ok: true, envelope } };
  }

  const effectiveStatus = computeEffectiveStatus(license, nowMs);
  if (effectiveStatus === "expired" && license.status === "active") {
    await env.DB.prepare(`UPDATE licenses SET status = 'expired', updated_at = ? WHERE id = ?`)
      .bind(nowIso, license.id)
      .run();
  }

  await env.DB.prepare(
    `UPDATE device_activations
     SET last_seen_at = ?,
         app_version = COALESCE(?, app_version),
         os_version = COALESCE(?, os_version)
     WHERE id = ?`,
  )
    .bind(nowIso, appVersion, osVersion, activation.id)
    .run();

  const envelope = await buildSignedEnvelope({
    env,
    license,
    leaseStatus: effectiveStatus,
    deviceHash,
    seatsUsed,
    nowMs,
  });

  return { status: 200, body: { ok: true, envelope } };
}

export async function deactivateDeviceSeat(
  env: Env,
  input: {
    activation_token?: unknown;
    license_id?: unknown;
    device_hash?: unknown;
  },
  nowMs = Date.now(),
): Promise<ServiceResult<Record<string, unknown>>> {
  const activationToken = typeof input.activation_token === "string" ? input.activation_token.trim() : "";
  const licenseId = typeof input.license_id === "string" ? input.license_id.trim() : "";
  if (!activationToken || !licenseId || !isValidDeviceHash(input.device_hash)) {
    return {
      status: 401,
      body: { ok: false, error_code: "invalid_credentials", message: "Valid activation credentials are required." },
    };
  }

  const deviceHash = input.device_hash;
  const nowIso = new Date(nowMs).toISOString();

  const license = await env.DB.prepare(`SELECT * FROM licenses WHERE id = ?`)
    .bind(licenseId)
    .first<LicenseRow>();
  const activation = await env.DB.prepare(
    `SELECT * FROM device_activations WHERE license_id = ? AND device_hash = ?`,
  )
    .bind(licenseId, deviceHash)
    .first<DeviceActivationRow>();

  if (!license || !activation) {
    return {
      status: 401,
      body: { ok: false, error_code: "invalid_credentials", message: "Activation record not found." },
    };
  }

  const tokenMatches = await timingSafeEqualString(
    await sha256Hex(activationToken),
    activation.activation_token_hash,
  );
  if (!tokenMatches) {
    return {
      status: 401,
      body: { ok: false, error_code: "invalid_credentials", message: "Invalid activation token." },
    };
  }

  await env.DB.prepare(
    `UPDATE device_activations
     SET deactivated_at = COALESCE(deactivated_at, ?), last_seen_at = ?
     WHERE id = ?`,
  )
    .bind(nowIso, nowIso, activation.id)
    .run();

  const seatsUsed = await countActiveSeats(env.DB, license.id);
  const envelope = await buildSignedEnvelope({
    env,
    license,
    leaseStatus: "deactivated",
    deviceHash,
    seatsUsed,
    nowMs,
  });

  return {
    status: 200,
    body: {
      ok: true,
      seats_used: seatsUsed,
      envelope,
    },
  };
}

export function defaultDurationDaysForPlan(plan: LicensePlan): number | null {
  if (plan === "trial") return 14;
  if (plan === "monthly") return 31;
  if (plan === "yearly") return 366;
  return null;
}

export async function issueLicenseWithOutbox(
  env: Env,
  params: {
    plan: PaidLicensePlan | "trial";
    customerEmail: string | null;
    customerName?: string | null;
    maxDevices?: number;
    durationDays?: number | null;
    expiresAtIso?: string | null;
    externalRef?: string | null;
    provider?: string | null;
    providerSubscriptionId?: string | null;
    providerOrderId?: string | null;
    eventTs?: number | null;
    sendEmail?: boolean;
    idempotencyKeyPrefix?: string;
    extraBatchStatements?: D1PreparedStatement[];
    nowMs?: number;
  },
): Promise<{
  licenseId: string;
  rawKey: string;
  maskedKey: string;
  outboxId: string | null;
  expiresAt: string | null;
}> {
  const nowMs = params.nowMs ?? Date.now();
  const nowIso = new Date(nowMs).toISOString();
  const licenseId = crypto.randomUUID();
  const rawKey = generateLicenseKey();
  const keyHash = await sha256Hex(normalizeLicenseKey(rawKey));
  const maskedKey = maskLicenseKey(rawKey);
  const maxDevices = params.maxDevices ?? (params.plan === "trial" ? 1 : 2);

  if (isManualIssuanceOnly(env) && params.sendEmail) {
    throw new Error("Manual issuance mode requires administrator-controlled key delivery");
  }

  let expiresAt: string | null = params.expiresAtIso ?? null;
  if (expiresAt === null && params.plan !== "perpetual") {
    const days = params.durationDays ?? defaultDurationDaysForPlan(params.plan);
    if (days !== null) {
      expiresAt = new Date(nowMs + days * 24 * 60 * 60 * 1000).toISOString();
    }
  }

  const statements: D1PreparedStatement[] = [
    env.DB.prepare(
      `INSERT INTO licenses (
        id, key_hash, masked_key, customer_email, customer_name,
        plan, status, max_devices, lease_ttl_seconds,
        external_ref, provider, provider_subscription_id, provider_order_id,
        last_provider_event_ts, revoked_at, expires_at, created_at, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)`,
    ).bind(
      licenseId,
      keyHash,
      maskedKey,
      params.customerEmail,
      params.customerName ?? null,
      params.plan,
      maxDevices,
      DEFAULT_LEASE_TTL_SECONDS,
      params.externalRef ?? null,
      params.provider ?? "admin",
      params.providerSubscriptionId ?? null,
      params.providerOrderId ?? null,
      params.eventTs ?? null,
      expiresAt,
      nowIso,
      nowIso,
    ),
  ];

  let outboxId: string | null = null;
  if (params.sendEmail && params.customerEmail) {
    outboxId = crypto.randomUUID();
    const idemKey = `${params.idempotencyKeyPrefix || "license-delivery"}-${licenseId}-1`;
    statements.push(
      await prepareOutboxInsertStatement({
        db: env.DB,
        env,
        outboxId,
        licenseId,
        recipientEmail: params.customerEmail,
        recipientName: params.customerName ?? null,
        plan: params.plan,
        maxDevices,
        rawLicenseKey: rawKey,
        idempotencyKey: idemKey,
        nowIso,
      }),
    );
  }

  if (params.extraBatchStatements?.length) {
    statements.push(...params.extraBatchStatements);
  }

  await env.DB.batch(statements);

  if (outboxId) {
    await drainEmailOutbox(env, { targetId: outboxId, nowMs }).catch(() => {
      // Cron retries drain pending encrypted outbox rows on failure.
    });
  }

  return { licenseId, rawKey, maskedKey, outboxId, expiresAt };
}

export async function reissueLicenseKey(
  env: Env,
  params: {
    licenseId: string;
    sendEmail?: boolean;
    nowMs?: number;
  },
): Promise<ServiceResult<Record<string, unknown>>> {
  const nowMs = params.nowMs ?? Date.now();
  const nowIso = new Date(nowMs).toISOString();
  const license = await env.DB.prepare(`SELECT * FROM licenses WHERE id = ?`)
    .bind(params.licenseId)
    .first<LicenseRow>();

  if (!license) {
    return { status: 404, body: { ok: false, error_code: "not_found", message: "License not found." } };
  }
  if (license.status === "revoked") {
    return {
      status: 409,
      body: { ok: false, error_code: "license_revoked", message: "Cannot reissue a revoked license." },
    };
  }

  const newKey = generateLicenseKey();
  const newKeyHash = await sha256Hex(normalizeLicenseKey(newKey));
  const newMaskedKey = maskLicenseKey(newKey);
  const statements: D1PreparedStatement[] = [
    env.DB.prepare(
      `UPDATE licenses SET key_hash = ?, masked_key = ?, updated_at = ? WHERE id = ?`,
    ).bind(newKeyHash, newMaskedKey, nowIso, license.id),
    env.DB.prepare(
      `UPDATE email_outbox
       SET status = 'failed', encrypted_key_blob = NULL, last_error = 'superseded_by_reissue', updated_at = ?
       WHERE license_id = ? AND status IN ('pending', 'reconcile_required')`,
    ).bind(nowIso, license.id),
  ];

  let outboxId: string | null = null;
  if (params.sendEmail && license.customer_email) {
    outboxId = crypto.randomUUID();
    statements.push(
      await prepareOutboxInsertStatement({
        db: env.DB,
        env,
        outboxId,
        licenseId: license.id,
        recipientEmail: license.customer_email,
        recipientName: license.customer_name,
        plan: license.plan,
        maxDevices: license.max_devices,
        rawLicenseKey: newKey,
        idempotencyKey: `license-reissue-${license.id}-${outboxId}`,
        nowIso,
      }),
    );
  }

  await env.DB.batch(statements);

  if (outboxId) {
    await drainEmailOutbox(env, { targetId: outboxId, nowMs }).catch(() => {});
  }

  return {
    status: 200,
    body: {
      ok: true,
      license_id: license.id,
      license_key: newKey,
      masked_key: newMaskedKey,
      outbox_id: outboxId,
    },
  };
}
