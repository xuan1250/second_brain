import {
  generateOrderCode,
  randomTokenBase64Url,
  sha256Hex,
  timingSafeEqualString,
} from "../crypto.ts";
import { getClientIp, htmlResponse, jsonResponse, readJsonBody } from "../http.ts";
import { checkRateLimit } from "../services/license-service.ts";
import { isManualIssuanceOnly } from "../services/production-config.ts";
import type { CheckoutOrderRow, Env, PaidLicensePlan } from "../types.ts";

const ORDER_TTL_MS = 30 * 60 * 1000;

const CHECKOUT_PAGE_HTML = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Second Brain Desktop — Checkout</title>
  <style>
    body { margin:0; font-family:Segoe UI,system-ui,sans-serif; background:#0f172a; color:#f8fafc; padding:24px; }
    .card { max-width:520px; margin:24px auto; background:#1e293b; border:1px solid #334155; border-radius:14px; padding:24px; }
    h1 { margin:0 0 8px; font-size:20px; color:#38bdf8; }
    label { display:block; margin-top:14px; font-size:13px; color:#cbd5e1; }
    input, select { width:100%; box-sizing:border-box; margin-top:6px; padding:10px 12px; border-radius:8px; border:1px solid #475569; background:#0b1120; color:#f8fafc; font-size:14px; }
    button { margin-top:18px; width:100%; padding:11px; border:none; border-radius:8px; background:#0284c7; color:#fff; font-weight:600; font-size:14px; cursor:pointer; }
    button:hover { background:#0369a1; }
    .qr-box { margin-top:20px; padding:16px; background:#0b1120; border:1px solid #334155; border-radius:10px; text-align:center; display:none; }
    .qr-box img { max-width:240px; border-radius:8px; background:#fff; padding:8px; }
    .meta { margin-top:10px; font-size:13px; color:#cbd5e1; text-align:left; line-height:1.6; }
    .err { margin-top:12px; color:#fca5a5; font-size:13px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Second Brain Desktop — VietQR Checkout</h1>
    <p style="margin:0;font-size:13px;color:#94a3b8;">Purchase a 2-PC license via VietQR bank transfer. Your license key is emailed immediately once payment is confirmed.</p>
    <form id="checkout-form">
      <label>Email address (receives license key)
        <input id="email" type="email" required placeholder="you@example.com" />
      </label>
      <label>Full name (optional)
        <input id="name" type="text" placeholder="Your name" />
      </label>
      <label>Plan
        <select id="plan">
          <option value="monthly">Monthly Pro (2 PCs)</option>
          <option value="yearly">Annual Pro (2 PCs)</option>
          <option value="perpetual">Perpetual v1.x (2 PCs)</option>
        </select>
      </label>
      <button type="submit">Generate VietQR Payment</button>
    </form>
    <div id="err" class="err"></div>
    <div id="qr-box" class="qr-box">
      <img id="qr-img" alt="VietQR Payment Code" />
      <div class="meta" id="qr-meta"></div>
    </div>
  </div>
  <script>
    const form = document.getElementById("checkout-form");
    const errEl = document.getElementById("err");
    const qrBox = document.getElementById("qr-box");
    const qrImg = document.getElementById("qr-img");
    const qrMeta = document.getElementById("qr-meta");
    let pollTimer = null;

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      errEl.textContent = "";
      if (pollTimer) clearInterval(pollTimer);
      const email = document.getElementById("email").value.trim();
      const customer_name = document.getElementById("name").value.trim() || undefined;
      const plan = document.getElementById("plan").value;
      const res = await fetch("/v1/checkout/sepay-intent", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, customer_name, plan }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        errEl.textContent = data.message || "Could not create checkout order.";
        return;
      }
      qrImg.src = data.qr_url;
      qrMeta.textContent =
        "Order: " + data.order_code +
        " | Amount: " + data.expected_amount_vnd.toLocaleString() + " VND" +
        " | Bank: " + data.receiving_bank + " " + data.receiving_account +
        " | Status: pending";
      qrBox.style.display = "block";
      pollTimer = setInterval(async () => {
        try {
          const sRes = await fetch("/v1/checkout/orders/" + encodeURIComponent(data.order_code), {
            headers: { "X-Order-Token": data.status_token },
          });
          if (!sRes.ok) return;
          const sData = await sRes.json();
          qrMeta.textContent =
            "Order: " + sData.order_code +
            " | Amount: " + sData.expected_amount_vnd.toLocaleString() + " VND" +
            " | Status: " + sData.status +
            (sData.status === "paid" ? " — License key sent to your email!" : "");
          if (sData.status === "paid" || sData.status === "expired" || sData.status === "review_required") {
            clearInterval(pollTimer);
          }
        } catch (_err) {
          // Transient poll failure; keep retrying until interval completes or terminal status reached.
        }
      }, 4000);
    });
  </script>
</body>
</html>`;

export function resolvePlanPriceVnd(env: Env, plan: PaidLicensePlan): number {
  const raw =
    plan === "monthly"
      ? env.SEPAY_MONTHLY_VND
      : plan === "yearly"
        ? env.SEPAY_YEARLY_VND
        : env.SEPAY_PERPETUAL_VND;
  const parsed = Number(raw);
  if (Number.isInteger(parsed) && parsed > 0) return parsed;
  if (env.DEPLOYMENT_ENV === "test") {
    return plan === "monthly" ? 199000 : plan === "yearly" ? 1490000 : 2990000;
  }
  throw new Error(`${plan} price is not configured`);
}

function isValidEmail(value: unknown): value is string {
  return typeof value === "string" && /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value.trim()) && value.trim().length <= 254;
}

export async function handleCheckoutRoute(
  request: Request,
  env: Env,
  url: URL,
): Promise<Response | null> {
  const isCheckoutPath =
    url.pathname === "/checkout" ||
    url.pathname === "/v1/checkout/sepay-intent" ||
    url.pathname.startsWith("/v1/checkout/orders/");
  if (isManualIssuanceOnly(env) && isCheckoutPath) {
    return jsonResponse(
      { ok: false, error_code: "payment_scope_disabled", message: "Automated checkout is disabled for this issuance mode." },
      404,
    );
  }

  if (request.method === "GET" && url.pathname === "/checkout") {
    return htmlResponse(CHECKOUT_PAGE_HTML, 200);
  }

  if (request.method === "POST" && url.pathname === "/v1/checkout/sepay-intent") {
    const allowed = await checkRateLimit({
      db: env.DB,
      bucketKey: `checkout:${getClientIp(request)}`,
      maxHits: 15,
      windowSeconds: 300,
    });
    if (!allowed) {
      return jsonResponse(
        { ok: false, error_code: "rate_limited", message: "Too many checkout attempts. Please wait." },
        429,
      );
    }

    const body = await readJsonBody<{
      email?: unknown;
      plan?: unknown;
      customer_name?: unknown;
    }>(request);
    if (!body || !isValidEmail(body.email)) {
      return jsonResponse({ ok: false, error_code: "invalid_email", message: "A valid email address is required." }, 400);
    }
    const plan = body.plan;
    if (plan !== "monthly" && plan !== "yearly" && plan !== "perpetual") {
      return jsonResponse(
        { ok: false, error_code: "invalid_plan", message: "Plan must be monthly, yearly, or perpetual." },
        400,
      );
    }

    const email = body.email.trim().toLowerCase();
    const customerName =
      typeof body.customer_name === "string" && body.customer_name.trim()
        ? body.customer_name.trim().slice(0, 120)
        : null;

    let expectedAmountVnd: number;
    try {
      expectedAmountVnd = resolvePlanPriceVnd(env, plan);
    } catch {
      return jsonResponse({ ok: false, error_code: "configuration_error", message: "Plan pricing is not configured." }, 503);
    }
    const receivingBank = env.SEPAY_BANK_NAME?.trim();
    const bankBin = env.SEPAY_BANK_BIN?.trim();
    const receivingAccount = env.SEPAY_ACCOUNT_NUMBER?.trim();
    const accountName = env.SEPAY_ACCOUNT_NAME?.trim();
    const usesTestFallbacks = env.DEPLOYMENT_ENV === "test";
    if (!usesTestFallbacks && (!receivingBank || !/^\d{6}$/.test(bankBin || "") || !receivingAccount || !/^\d{6,20}$/.test(receivingAccount) || /^0+$/.test(receivingAccount) || !accountName)) {
      return jsonResponse(
        { ok: false, error_code: "configuration_error", message: "SePay bank metadata is not configured." },
        503,
      );
    }
    const resolvedBank = receivingBank || "MBBank";
    const resolvedBin = bankBin || "970422";
    const resolvedAccount = receivingAccount || "0000000000";
    const resolvedAccountName = accountName || "SECOND BRAIN";

    const nowMs = Date.now();
    const nowIso = new Date(nowMs).toISOString();
    const expiresAt = new Date(nowMs + ORDER_TTL_MS).toISOString();
    const orderCode = generateOrderCode();
    const statusToken = randomTokenBase64Url(24);
    const statusTokenHash = await sha256Hex(statusToken);

    await env.DB.prepare(
      `INSERT INTO checkout_orders (
        order_code, status_token_hash, customer_email, customer_name, plan,
        expected_amount_vnd, receiving_account, receiving_bank,
        status, review_reason, provider_tx_id, license_id, expires_at, paid_at, created_at, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', NULL, NULL, NULL, ?, NULL, ?, ?)`,
    )
      .bind(
        orderCode,
        statusTokenHash,
        email,
        customerName,
        plan,
        expectedAmountVnd,
        resolvedAccount,
        resolvedBank,
        expiresAt,
        nowIso,
        nowIso,
      )
      .run();

    const qrUrl =
      `https://img.vietqr.io/image/${encodeURIComponent(resolvedBin)}-${encodeURIComponent(resolvedAccount)}-compact2.png` +
      `?amount=${expectedAmountVnd}&addInfo=${encodeURIComponent(orderCode)}&accountName=${encodeURIComponent(resolvedAccountName)}`;

    return jsonResponse(
      {
        ok: true,
        order_code: orderCode,
        status_token: statusToken,
        plan,
        expected_amount_vnd: expectedAmountVnd,
        receiving_bank: resolvedBank,
        receiving_account: resolvedAccount,
        account_name: resolvedAccountName,
        transfer_content: orderCode,
        qr_url: qrUrl,
        expires_at: expiresAt,
      },
      201,
    );
  }

  const orderMatch = url.pathname.match(/^\/v1\/checkout\/orders\/([A-Za-z0-9]+)$/);
  if (request.method === "GET" && orderMatch) {
    const orderCode = orderMatch[1].toUpperCase();
    const token = (url.searchParams.get("token") || request.headers.get("X-Order-Token") || "").trim();
    if (!token) {
      return jsonResponse({ ok: false, error_code: "unauthorized", message: "Order status token is required." }, 401);
    }

    const row = await env.DB.prepare(`SELECT * FROM checkout_orders WHERE order_code = ?`)
      .bind(orderCode)
      .first<CheckoutOrderRow>();
    if (!row) {
      return jsonResponse({ ok: false, error_code: "not_found", message: "Order not found." }, 404);
    }

    const tokenMatches = await timingSafeEqualString(await sha256Hex(token), row.status_token_hash);
    if (!tokenMatches) {
      return jsonResponse({ ok: false, error_code: "unauthorized", message: "Invalid order status token." }, 401);
    }

    let status = row.status;
    if (status === "pending" && Date.parse(row.expires_at) <= Date.now()) {
      status = "expired";
      await env.DB.prepare(
        `UPDATE checkout_orders SET status = 'expired', updated_at = ? WHERE order_code = ? AND status = 'pending'`,
      )
        .bind(new Date().toISOString(), orderCode)
        .run();
    }

    // Never expose buyer email, license key, or internal review reasons on public order lookup.
    return jsonResponse(
      {
        ok: true,
        order_code: row.order_code,
        plan: row.plan,
        status,
        expected_amount_vnd: row.expected_amount_vnd,
        expires_at: row.expires_at,
        paid_at: row.paid_at,
      },
      200,
    );
  }

  return null;
}
