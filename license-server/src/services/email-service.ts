import { decryptOutboxSecret, encryptOutboxSecret } from "../crypto.ts";
import type { EmailOutboxRow, Env, PaidLicensePlan } from "../types.ts";
import { getProductionConfigError } from "./production-config.ts";

const RESEND_IDEMPOTENCY_WINDOW_MS = 20 * 60 * 60 * 1000;
const MAX_OUTBOX_ATTEMPTS = 12;

export interface RenderedLicenseEmail {
  subject: string;
  html: string;
  text: string;
}

export function buildLicenseEmailContent(params: {
  licenseKey: string;
  plan: PaidLicensePlan | "trial" | string;
  maxDevices: number;
  customerName?: string | null;
  downloadUrl: string;
  installerSha256: string;
}): RenderedLicenseEmail {
  const greetingName = params.customerName?.trim() || "there";
  const planLabel =
    params.plan === "perpetual"
      ? "Perpetual License"
      : params.plan === "yearly"
        ? "Annual Pro Subscription"
        : params.plan === "monthly"
          ? "Monthly Pro Subscription"
          : "Desktop License";

  const subject = `Your Second Brain Desktop License Key (${planLabel})`;

  const text = [
    `Hi ${greetingName},`,
    "",
    `Thank you for purchasing Second Brain Desktop (${planLabel}).`,
    "",
    `License Key: ${params.licenseKey}`,
    `Seat Limit:  Up to ${params.maxDevices} PCs`,
    "",
    "1. Download Second Brain Desktop for Windows x64:",
    `   ${params.downloadUrl}`,
    `   Expected SHA-256: ${params.installerSha256}`,
    "",
    "2. Windows SmartScreen note (unsigned v1 installer):",
    '   If Windows SmartScreen appears, click "More info" -> "Run anyway" after verifying the SHA-256 checksum above.',
    "",
    "3. Activate:",
    "   Open Second Brain Desktop, paste your license key into Step 0 (License Activation) or Settings -> License & Plan.",
  ].join("\n");

  const escapeHtml = (s: string) =>
    s
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const html = `<!DOCTYPE html>
<html lang="en">
<body style="font-family:Segoe UI,Arial,sans-serif;background:#0f172a;color:#f8fafc;padding:24px;">
  <div style="max-width:600px;margin:0 auto;background:#1e293b;border:1px solid #334155;border-radius:12px;padding:24px;">
    <h1 style="margin:0 0 12px;font-size:20px;color:#38bdf8;">Second Brain Desktop License</h1>
    <p>Hi ${escapeHtml(greetingName)},</p>
    <p>Thank you for choosing <strong>Second Brain Desktop</strong> (${escapeHtml(planLabel)}, up to <strong>${params.maxDevices} PCs</strong>).</p>
    <div style="margin:18px 0;padding:14px 16px;background:#0b1120;border:1px solid #38bdf8;border-radius:8px;font-family:Consolas,monospace;font-size:18px;letter-spacing:1px;text-align:center;color:#f8fafc;">
      ${escapeHtml(params.licenseKey)}
    </div>
    <h2 style="font-size:15px;color:#e2e8f0;margin-top:20px;">Download &amp; Verify</h2>
    <p><a href="${escapeHtml(params.downloadUrl)}" style="color:#38bdf8;">Download SecondBrain-Setup-x64.exe</a></p>
    <p style="font-size:12px;color:#94a3b8;word-break:break-all;">Expected SHA-256: <code>${escapeHtml(params.installerSha256)}</code></p>
    <div style="margin-top:16px;padding:12px;background:#0f172a;border-left:4px solid #f59e0b;border-radius:6px;font-size:13px;color:#fde68a;">
      <strong>Windows SmartScreen (2 steps):</strong> If SmartScreen prompts on launch, click <strong>More info</strong> &rarr; <strong>Run anyway</strong> after verifying the SHA-256 checksum.
    </div>
  </div>
</body>
</html>`;

  return { subject, html, text };
}

export async function prepareOutboxInsertStatement(params: {
  db: D1Database;
  env: Env;
  outboxId: string;
  licenseId: string;
  recipientEmail: string;
  recipientName: string | null;
  plan: string;
  maxDevices: number;
  rawLicenseKey: string;
  idempotencyKey: string;
  nowIso: string;
}): Promise<D1PreparedStatement> {
  const outboxSecret = params.env.OUTBOX_ENCRYPTION_KEY_B64?.trim();
  if (!outboxSecret) {
    throw new Error("OUTBOX_ENCRYPTION_KEY_B64 must be configured to queue encrypted key delivery");
  }
  const encryptedBlob = await encryptOutboxSecret(params.rawLicenseKey, outboxSecret);
  return params.db
    .prepare(
      `INSERT INTO email_outbox (
        id, license_id, recipient_email, recipient_name, plan, max_devices,
        encrypted_key_blob, idempotency_key, status, attempts, next_attempt_at,
        first_queued_at, sent_at, provider_message_id, last_error, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?, NULL, NULL, NULL, ?)`,
    )
    .bind(
      params.outboxId,
      params.licenseId,
      params.recipientEmail,
      params.recipientName,
      params.plan,
      params.maxDevices,
      encryptedBlob,
      params.idempotencyKey,
      params.nowIso,
      params.nowIso,
      params.nowIso,
    );
}

export interface DrainOutboxStats {
  processed: number;
  sent: number;
  retried: number;
  reconcile_required: number;
  dry_run_pending: number;
}

export async function drainEmailOutbox(
  env: Env,
  options?: { targetId?: string; nowMs?: number; limit?: number },
): Promise<DrainOutboxStats> {
  if ((env.LICENSE_ISSUANCE_MODE || "").trim().toLowerCase() === "manual") {
    return { processed: 0, sent: 0, retried: 0, reconcile_required: 0, dry_run_pending: 0 };
  }
  if (env.DEPLOYMENT_ENV === "production") {
    const configError = getProductionConfigError(env);
    if (configError) throw new Error(`Production configuration invalid: ${configError}`);
  }

  const nowMs = options?.nowMs ?? Date.now();
  const nowIso = new Date(nowMs).toISOString();
  const limit = options?.limit ?? 20;

  let rows: EmailOutboxRow[];
  if (options?.targetId) {
    const res = await env.DB.prepare(
      `SELECT * FROM email_outbox WHERE id = ? AND status = 'pending' LIMIT 1`,
    )
      .bind(options.targetId)
      .all<EmailOutboxRow>();
    rows = res.results ?? [];
  } else {
    const res = await env.DB.prepare(
      `SELECT * FROM email_outbox
       WHERE status = 'pending' AND next_attempt_at <= ?
       ORDER BY next_attempt_at ASC
       LIMIT ?`,
    )
      .bind(nowIso, limit)
      .all<EmailOutboxRow>();
    rows = res.results ?? [];
  }

  const stats: DrainOutboxStats = {
    processed: 0,
    sent: 0,
    retried: 0,
    reconcile_required: 0,
    dry_run_pending: 0,
  };

  const resendApiKey = env.RESEND_API_KEY?.trim();
  const outboxSecret = env.OUTBOX_ENCRYPTION_KEY_B64?.trim();

  for (const row of rows) {
    stats.processed += 1;

    if (!resendApiKey) {
      stats.dry_run_pending += 1;
      await env.DB.prepare(
        `UPDATE email_outbox
         SET last_error = 'resend_not_configured', updated_at = ?
         WHERE id = ? AND status = 'pending'`,
      )
        .bind(nowIso, row.id)
        .run();
      continue;
    }

    if (!outboxSecret || !row.encrypted_key_blob) {
      stats.reconcile_required += 1;
      await env.DB.prepare(
        `UPDATE email_outbox
         SET status = 'reconcile_required',
             encrypted_key_blob = NULL,
             last_error = 'missing_outbox_secret_or_ciphertext',
             updated_at = ?
         WHERE id = ? AND status = 'pending'`,
      )
        .bind(nowIso, row.id)
        .run();
      continue;
    }

    let rawKey: string;
    try {
      rawKey = await decryptOutboxSecret(row.encrypted_key_blob, outboxSecret);
    } catch {
      stats.reconcile_required += 1;
      await env.DB.prepare(
        `UPDATE email_outbox
         SET status = 'reconcile_required',
             encrypted_key_blob = NULL,
             last_error = 'outbox_decryption_failed',
             updated_at = ?
         WHERE id = ? AND status = 'pending'`,
      )
        .bind(nowIso, row.id)
        .run();
      continue;
    }

    const emailContent = buildLicenseEmailContent({
      licenseKey: rawKey,
      plan: row.plan,
      maxDevices: row.max_devices,
      customerName: row.recipient_name,
      downloadUrl:
        env.DOWNLOAD_EXE_URL?.trim() ||
        "https://downloads.secondbrain.app/SecondBrain-Setup-x64.exe",
      installerSha256: env.INSTALLER_SHA256?.trim() || "unavailable",
    });

    const apiBase = (env.RESEND_API_BASE_URL?.trim() || "https://api.resend.com").replace(/\/+$/, "");
    let sendOk = false;
    let providerMessageId: string | null = null;
    let errorDetail = "unknown_delivery_error";

    try {
      const resp = await fetch(`${apiBase}/emails`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${resendApiKey}`,
          "Content-Type": "application/json",
          "Idempotency-Key": row.idempotency_key,
        },
        body: JSON.stringify({
          from: env.RESEND_FROM_EMAIL?.trim() || "Second Brain <licenses@secondbrain.app>",
          to: [row.recipient_email],
          subject: emailContent.subject,
          html: emailContent.html,
          text: emailContent.text,
        }),
      });

      if (resp.ok) {
        sendOk = true;
        try {
          const parsed = (await resp.json()) as { id?: string };
          providerMessageId = parsed?.id ?? null;
        } catch {
          providerMessageId = null;
        }
      } else {
        const bodyText = await resp.text().catch(() => "");
        errorDetail = `resend_http_${resp.status}:${bodyText.slice(0, 120)}`;
      }
    } catch (err) {
      errorDetail = `resend_fetch_error:${err instanceof Error ? err.message.slice(0, 120) : "network"}`;
    }

    if (sendOk) {
      stats.sent += 1;
      await env.DB.prepare(
        `UPDATE email_outbox
         SET status = 'sent',
             encrypted_key_blob = NULL,
             sent_at = ?,
             provider_message_id = ?,
             last_error = NULL,
             attempts = attempts + 1,
             updated_at = ?
         WHERE id = ? AND status = 'pending'`,
      )
        .bind(nowIso, providerMessageId, nowIso, row.id)
        .run();
      continue;
    }

    const firstQueuedMs = Date.parse(row.first_queued_at) || nowMs;
    const nextAttempts = row.attempts + 1;
    const pastWindow = nowMs - firstQueuedMs >= RESEND_IDEMPOTENCY_WINDOW_MS;

    if (pastWindow || nextAttempts >= MAX_OUTBOX_ATTEMPTS) {
      stats.reconcile_required += 1;
      await env.DB.prepare(
        `UPDATE email_outbox
         SET status = 'reconcile_required',
             encrypted_key_blob = NULL,
             attempts = ?,
             last_error = ?,
             updated_at = ?
         WHERE id = ? AND status = 'pending'`,
      )
        .bind(nextAttempts, errorDetail, nowIso, row.id)
        .run();
    } else {
      stats.retried += 1;
      const backoffSeconds = Math.min(3600, 60 * 2 ** row.attempts);
      const nextAttemptIso = new Date(nowMs + backoffSeconds * 1000).toISOString();
      await env.DB.prepare(
        `UPDATE email_outbox
         SET attempts = ?,
             next_attempt_at = ?,
             last_error = ?,
             updated_at = ?
         WHERE id = ? AND status = 'pending'`,
      )
        .bind(nextAttempts, nextAttemptIso, errorDetail, nowIso, row.id)
        .run();
    }
  }

  return stats;
}
