#!/usr/bin/env node
/**
 * Generate an Ed25519 keypair + AES-256-GCM outbox secret using WebCrypto.
 * Run: `npm run keygen`
 */
import { webcrypto } from "node:crypto";

function toBase64Url(buf) {
  return Buffer.from(buf)
    .toString("base64")
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/g, "");
}

async function main() {
  const pair = await webcrypto.subtle.generateKey(
    { name: "Ed25519" },
    true,
    ["sign", "verify"],
  );
  const pkcs8 = await webcrypto.subtle.exportKey("pkcs8", pair.privateKey);
  const rawPub = await webcrypto.subtle.exportKey("raw", pair.publicKey);
  const outboxKey = webcrypto.getRandomValues(new Uint8Array(32));

  console.log("# Keep ED25519_PRIVATE_KEY_B64 and OUTBOX_ENCRYPTION_KEY_B64 secret (Cloudflare Worker secrets):");
  console.log(`ED25519_PRIVATE_KEY_B64=${toBase64Url(pkcs8)}`);
  console.log(`OUTBOX_ENCRYPTION_KEY_B64=${toBase64Url(outboxKey)}`);
  console.log("");
  console.log("# Embed ED25519_PUBLIC_KEY_B64 in backend/src/desktop/licensing.py:");
  console.log(`ED25519_PUBLIC_KEY_B64=${toBase64Url(rawPub)}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
