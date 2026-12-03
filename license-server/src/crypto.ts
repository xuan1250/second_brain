import type { SignedLeaseEnvelope, SignedLeasePayload } from "./types.ts";

const CROCKFORD_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const encoder = new TextEncoder();
const decoder = new TextDecoder();

export function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

export function base64UrlToBytes(input: string): Uint8Array {
  const padded = input.replace(/-/g, "+").replace(/_/g, "/");
  const mod = padded.length % 4;
  const normalized = mod === 0 ? padded : padded + "=".repeat(4 - mod);
  const binary = atob(normalized);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

export function base64ToBytes(input: string): Uint8Array {
  const binary = atob(input.trim());
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

export function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

export function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function sha256Hex(value: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", encoder.encode(value));
  return bytesToHex(new Uint8Array(digest));
}

export function randomTokenBase64Url(byteLength = 32): string {
  const bytes = new Uint8Array(byteLength);
  crypto.getRandomValues(bytes);
  return bytesToBase64Url(bytes);
}

function randomCrockfordString(length: number): string {
  const out: string[] = [];
  const buf = new Uint8Array(length * 2);
  while (out.length < length) {
    crypto.getRandomValues(buf);
    for (let i = 0; i < buf.length && out.length < length; i += 1) {
      // Rejection sampling avoids modulo bias across the 32-char Crockford alphabet (256 % 32 == 0).
      out.push(CROCKFORD_ALPHABET[buf[i] & 31]);
    }
  }
  return out.join("");
}

export function generateLicenseKey(): string {
  const chars = randomCrockfordString(16);
  return `SB-${chars.slice(0, 4)}-${chars.slice(4, 8)}-${chars.slice(8, 12)}-${chars.slice(12, 16)}`;
}

export function generateOrderCode(): string {
  return `SB${randomCrockfordString(8)}`;
}

export function normalizeLicenseKey(rawKey: string): string {
  const cleaned = rawKey.trim().toUpperCase().replace(/[^A-Z0-9]/g, "");
  if (cleaned.startsWith("SB") && cleaned.length === 18) {
    const body = cleaned.slice(2);
    return `SB-${body.slice(0, 4)}-${body.slice(4, 8)}-${body.slice(8, 12)}-${body.slice(12, 16)}`;
  }
  return rawKey.trim().toUpperCase();
}

export function maskLicenseKey(rawKey: string): string {
  const normalized = normalizeLicenseKey(rawKey);
  if (normalized.length < 16) {
    return `••••${normalized.slice(-2)}`;
  }
  return `••••-${normalized.slice(-4)}`;
}

export function maskEmail(email: string | null | undefined): string | null {
  if (!email) return null;
  const trimmed = email.trim();
  const atIdx = trimmed.indexOf("@");
  if (atIdx <= 0) return null;
  const local = trimmed.slice(0, atIdx);
  const domain = trimmed.slice(atIdx + 1);
  if (!domain) return null;
  return `${local[0]}•••@${domain}`;
}

export function isValidDeviceHash(deviceHash: unknown): deviceHash is string {
  return typeof deviceHash === "string" && /^[a-f0-9]{64}$/.test(deviceHash);
}

export async function timingSafeEqualString(a: string, b: string): Promise<boolean> {
  // Compare fixed-size HMAC-SHA256 digests using an ephemeral key so lengths never leak.
  const key = (await crypto.subtle.generateKey(
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  )) as CryptoKey;
  const macA = new Uint8Array(await crypto.subtle.sign("HMAC", key, encoder.encode(a)));
  const macB = new Uint8Array(await crypto.subtle.sign("HMAC", key, encoder.encode(b)));
  let diff = 0;
  for (let i = 0; i < macA.length; i += 1) {
    diff |= macA[i] ^ macB[i];
  }
  return diff === 0;
}

async function importEd25519PrivateKey(pkcs8B64Url: string): Promise<CryptoKey> {
  const keyBytes = base64UrlToBytes(pkcs8B64Url);
  return crypto.subtle.importKey(
    "pkcs8",
    keyBytes,
    { name: "Ed25519" },
    false,
    ["sign"],
  );
}

async function importEd25519PublicKey(rawB64Url: string): Promise<CryptoKey> {
  const keyBytes = base64UrlToBytes(rawB64Url);
  return crypto.subtle.importKey(
    "raw",
    keyBytes,
    { name: "Ed25519" },
    false,
    ["verify"],
  );
}

export async function signLeaseEnvelope(
  payload: SignedLeasePayload,
  privateKeyB64Url: string,
): Promise<SignedLeaseEnvelope> {
  const payloadJson = JSON.stringify(payload);
  const payloadB64 = bytesToBase64Url(encoder.encode(payloadJson));
  const privateKey = await importEd25519PrivateKey(privateKeyB64Url);
  const sigBuf = await crypto.subtle.sign(
    "Ed25519",
    privateKey,
    encoder.encode(payloadB64),
  );
  return {
    payload_b64: payloadB64,
    signature_b64: bytesToBase64Url(new Uint8Array(sigBuf)),
  };
}

export async function verifyLeaseEnvelope(
  envelope: SignedLeaseEnvelope,
  publicKeyB64Url: string,
): Promise<SignedLeasePayload | null> {
  if (!envelope?.payload_b64 || !envelope?.signature_b64) {
    return null;
  }
  const publicKey = await importEd25519PublicKey(publicKeyB64Url);
  const sigBytes = base64UrlToBytes(envelope.signature_b64);
  const valid = await crypto.subtle.verify(
    "Ed25519",
    publicKey,
    sigBytes,
    encoder.encode(envelope.payload_b64),
  );
  if (!valid) {
    return null;
  }
  const jsonText = decoder.decode(base64UrlToBytes(envelope.payload_b64));
  return JSON.parse(jsonText) as SignedLeasePayload;
}

async function deriveAesKey(secretB64Url: string): Promise<CryptoKey> {
  const raw = base64UrlToBytes(secretB64Url);
  let keyBytes = raw;
  if (keyBytes.length !== 32) {
    keyBytes = new Uint8Array(await crypto.subtle.digest("SHA-256", raw));
  }
  return crypto.subtle.importKey(
    "raw",
    keyBytes,
    { name: "AES-GCM" },
    false,
    ["encrypt", "decrypt"],
  );
}

export async function encryptOutboxSecret(
  plaintext: string,
  secretB64Url: string,
): Promise<string> {
  const key = await deriveAesKey(secretB64Url);
  const iv = new Uint8Array(12);
  crypto.getRandomValues(iv);
  const ciphertext = await crypto.subtle.encrypt(
    { name: "AES-GCM", iv },
    key,
    encoder.encode(plaintext),
  );
  return `v1.${bytesToBase64Url(iv)}.${bytesToBase64Url(new Uint8Array(ciphertext))}`;
}

export async function decryptOutboxSecret(
  blob: string,
  secretB64Url: string,
): Promise<string> {
  const parts = blob.split(".");
  if (parts.length !== 3 || parts[0] !== "v1") {
    throw new Error("Unsupported encrypted outbox payload format");
  }
  const key = await deriveAesKey(secretB64Url);
  const iv = base64UrlToBytes(parts[1]);
  const ciphertext = base64UrlToBytes(parts[2]);
  const plainBuf = await crypto.subtle.decrypt(
    { name: "AES-GCM", iv },
    key,
    ciphertext,
  );
  return decoder.decode(plainBuf);
}

function decodeStandardWebhookSecret(secret: string): Uint8Array {
  const trimmed = secret.trim();
  if (trimmed.startsWith("whsec_")) {
    return base64ToBytes(trimmed.slice("whsec_".length));
  }
  return encoder.encode(trimmed);
}

export async function verifyStandardWebhookSignature(params: {
  rawBody: string;
  webhookId: string | null;
  webhookTimestamp: string | null;
  webhookSignature: string | null;
  secret: string;
  nowEpochSeconds?: number;
  toleranceSeconds?: number;
}): Promise<boolean> {
  const {
    rawBody,
    webhookId,
    webhookTimestamp,
    webhookSignature,
    secret,
    nowEpochSeconds = Math.floor(Date.now() / 1000),
    toleranceSeconds = 300,
  } = params;

  if (!webhookId || !webhookTimestamp || !webhookSignature || !secret) {
    return false;
  }

  const tsNum = Number(webhookTimestamp);
  if (!Number.isFinite(tsNum) || Math.abs(nowEpochSeconds - tsNum) > toleranceSeconds) {
    return false;
  }

  const signedContent = `${webhookId}.${webhookTimestamp}.${rawBody}`;
  const keyBytes = decodeStandardWebhookSecret(secret);
  const key = await crypto.subtle.importKey(
    "raw",
    keyBytes,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const expectedMac = new Uint8Array(
    await crypto.subtle.sign("HMAC", key, encoder.encode(signedContent)),
  );
  const expectedB64 = bytesToBase64(expectedMac);

  const candidates = webhookSignature.trim().split(/\s+/);
  for (const candidate of candidates) {
    const [version, sigVal] = candidate.split(",", 2);
    if (version === "v1" && sigVal && (await timingSafeEqualString(sigVal, expectedB64))) {
      return true;
    }
  }
  return false;
}
