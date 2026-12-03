import { jsonResponse } from "./http.ts";
import { handleAdminRoute } from "./routes/admin.ts";
import { handleCheckoutRoute } from "./routes/checkout.ts";
import { handleLicenseRoute } from "./routes/licenses.ts";
import { handleWebhookRoute } from "./routes/webhooks.ts";
import { drainEmailOutbox } from "./services/email-service.ts";
import type { Env } from "./types.ts";

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const pathname = url.pathname;

    if (request.method === "GET" && pathname === "/health") {
      return jsonResponse({ ok: true, service: "second-brain-license-server" }, 200);
    }

    const licenseRes = await handleLicenseRoute(request, env, pathname);
    if (licenseRes) return licenseRes;

    const checkoutRes = await handleCheckoutRoute(request, env, url);
    if (checkoutRes) return checkoutRes;

    const webhookRes = await handleWebhookRoute(request, env, pathname);
    if (webhookRes) return webhookRes;

    const adminRes = await handleAdminRoute(request, env, pathname);
    if (adminRes) return adminRes;

    return jsonResponse({ ok: false, error_code: "not_found", message: "Route not found." }, 404);
  },

  async scheduled(_controller: ScheduledController, env: Env, ctx: ExecutionContext): Promise<void> {
    ctx.waitUntil(drainEmailOutbox(env));
  },
};
