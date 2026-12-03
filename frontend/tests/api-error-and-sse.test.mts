import assert from "node:assert/strict";
import test from "node:test";
import {
  ApiError,
  buildApiError,
  isLicenseRequiredError,
  parseApiError,
} from "../src/lib/api/client.ts";
import { readSSEStream } from "../src/lib/sse.ts";

test("buildApiError and isLicenseRequiredError handle structured 402 payloads", async () => {
  const response = new Response(
    JSON.stringify({
      detail: {
        code: "license_required",
        state: "read_only",
        reason: "trial_expired",
        message: "Your 14-day free trial has ended.",
      },
    }),
    {
      status: 402,
      statusText: "Payment Required",
      headers: { "Content-Type": "application/json" },
    }
  );

  const err = await buildApiError(response.clone());
  assert.ok(err instanceof ApiError);
  assert.equal(err.status, 402);
  assert.equal(err.errorCode, "license_required");
  assert.equal(err.message, "Your 14-day free trial has ended.");
  assert.equal(isLicenseRequiredError(err), true);

  const parsedText = await parseApiError(response);
  assert.equal(parsedText, "Your 14-day free trial has ended.");
});

test("buildApiError falls back cleanly for plain string details and malformed JSON", async () => {
  const stringDetailResp = new Response(
    JSON.stringify({ detail: "Invalid provider selection" }),
    {
      status: 400,
      statusText: "Bad Request",
      headers: { "Content-Type": "application/json" },
    }
  );
  const strErr = await buildApiError(stringDetailResp);
  assert.equal(strErr.status, 400);
  assert.equal(strErr.errorCode, undefined);
  assert.equal(strErr.message, "Invalid provider selection");
  assert.equal(isLicenseRequiredError(strErr), false);

  const invalidJsonResp = new Response("<html>Bad Gateway</html>", {
    status: 502,
    statusText: "Bad Gateway",
  });
  const htmlErr = await buildApiError(invalidJsonResp);
  assert.equal(htmlErr.status, 502);
  assert.equal(htmlErr.message, "HTTP 502: Bad Gateway");
  assert.equal(isLicenseRequiredError(htmlErr), false);
});

test("readSSEStream throws typed 402 ApiError before opening stream", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async () =>
    new Response(
      JSON.stringify({
        detail: {
          code: "license_required",
          message: "Activate a license key to start new chats.",
        },
      }),
      {
        status: 402,
        statusText: "Payment Required",
        headers: { "Content-Type": "application/json" },
      }
    )) as typeof fetch;

  try {
    const controller = new AbortController();
    await assert.rejects(
      readSSEStream(
        "/api/v1/chat/completions",
        { message: "hi" },
        controller.signal,
        {}
      ),
      (caught: unknown) => {
        assert.ok(caught instanceof ApiError);
        assert.equal(caught.status, 402);
        assert.equal(isLicenseRequiredError(caught), true);
        assert.equal(caught.message, "Activate a license key to start new chats.");
        return true;
      }
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("readSSEStream routes post-200 SSE error events to onErrorEvent without 402 classification", async () => {
  const originalFetch = globalThis.fetch;
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(
        encoder.encode(
          'event: error\ndata: {"thread_id":"t1","error":"Provider quota exceeded"}\n\n'
        )
      );
      controller.close();
    },
  });

  globalThis.fetch = (async () =>
    new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    })) as typeof fetch;

  try {
    const seenErrors: Array<{ thread_id?: string; error?: string }> = [];
    const abortController = new AbortController();
    await readSSEStream(
      "/api/v1/chat/completions",
      { message: "hi" },
      abortController.signal,
      {
        onErrorEvent: (payload) => seenErrors.push(payload),
      }
    );
    assert.deepEqual(seenErrors, [
      { thread_id: "t1", error: "Provider quota exceeded" },
    ]);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
