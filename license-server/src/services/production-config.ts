import type { Env } from "../types.ts";

const ZERO_HASH = /^0{64}$/;
const PKCS8_ED25519_LENGTH = 48; // DER PKCS#8 encoding for an Ed25519 private key.
const ZERO_D1_ID = /^0{8}-0{4}-0{4}-0{4}-0{12}$/;
const PLACEHOLDER_D1_ID = /^REPLACE_WITH_[A-Z0-9_]+$/;
const ZERO_ACCOUNT = /^0+$/;

function isBase64Key(value: string, expectedLengths: number[]): boolean {
  try {
    const normalized = value.replace(/-/g, "+").replace(/_/g, "/");
    const bytes = Uint8Array.from(atob(normalized.padEnd(Math.ceil(normalized.length / 4) * 4, "=")), (char) => char.charCodeAt(0));
    return expectedLengths.includes(bytes.length);
  } catch {
    return false;
  }
}

function isPolarProductMap(value: string): boolean {
  try {
    const parsed = JSON.parse(value) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return false;
    const entries = Object.entries(parsed as Record<string, unknown>);
    return entries.length === 3 && entries.every(([productId, plan]) =>
      productId.trim().length > 0 && (plan === "monthly" || plan === "yearly" || plan === "perpetual"),
    ) && new Set(entries.map(([, plan]) => plan)).size === 3;
  } catch {
    return false;
  }
}

export function isManualIssuanceOnly(env: Env): boolean {
  return (env.LICENSE_ISSUANCE_MODE || "").trim().toLowerCase() === "manual";
}

export function getProductionConfigError(env: Env): string | null {
  const commonChecks: Array<[string, string | undefined, (value: string) => boolean]> = [
    ["ED25519_PRIVATE_KEY_B64", env.ED25519_PRIVATE_KEY_B64, (value) => isBase64Key(value, [PKCS8_ED25519_LENGTH])],
    ["ADMIN_API_KEY", env.ADMIN_API_KEY, (value) => value.length >= 16],
  ];
  const automatedChecks: Array<[string, string | undefined, (value: string) => boolean]> = [
    ["DOWNLOAD_EXE_URL", env.DOWNLOAD_EXE_URL, (value) => /^https:\/\//i.test(value)],
    ["INSTALLER_SHA256", env.INSTALLER_SHA256, (value) => /^[a-f0-9]{64}$/i.test(value) && !ZERO_HASH.test(value)],
    ["SEPAY_BANK_NAME", env.SEPAY_BANK_NAME, (value) => value.length > 0],
    ["SEPAY_BANK_BIN", env.SEPAY_BANK_BIN, (value) => /^\d{6}$/.test(value)],
    ["SEPAY_ACCOUNT_NUMBER", env.SEPAY_ACCOUNT_NUMBER, (value) => /^\d{6,20}$/.test(value) && !ZERO_ACCOUNT.test(value)],
    ["SEPAY_ACCOUNT_NAME", env.SEPAY_ACCOUNT_NAME, (value) => value.length > 0],
    ["SEPAY_MONTHLY_VND", env.SEPAY_MONTHLY_VND, (value) => Number.isInteger(Number(value)) && Number(value) > 0],
    ["SEPAY_YEARLY_VND", env.SEPAY_YEARLY_VND, (value) => Number.isInteger(Number(value)) && Number(value) > 0],
    ["SEPAY_PERPETUAL_VND", env.SEPAY_PERPETUAL_VND, (value) => Number.isInteger(Number(value)) && Number(value) > 0],
    ["OUTBOX_ENCRYPTION_KEY_B64", env.OUTBOX_ENCRYPTION_KEY_B64, (value) => isBase64Key(value, [32])],
    ["POLAR_WEBHOOK_SECRET", env.POLAR_WEBHOOK_SECRET, (value) => value.length >= 16],
    ["SEPAY_WEBHOOK_API_KEY", env.SEPAY_WEBHOOK_API_KEY, (value) => value.length >= 16],
    ["RESEND_API_KEY", env.RESEND_API_KEY, (value) => value.length >= 16],
    ["POLAR_PRODUCT_MAP_JSON", env.POLAR_PRODUCT_MAP_JSON, isPolarProductMap],
  ];
  const checks = isManualIssuanceOnly(env) ? commonChecks : [...commonChecks, ...automatedChecks];

  const error = checks.find(([, value, predicate]) => !value?.trim() || !predicate(value.trim()));
  if (error) return `${error[0]} is missing or invalid`;
  return null;
}

export function isPlaceholderD1Id(value: string | undefined): boolean {
  return !value?.trim() || ZERO_D1_ID.test(value.trim()) || PLACEHOLDER_D1_ID.test(value.trim());
}
