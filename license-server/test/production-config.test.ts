import { describe, expect, it } from "vitest";
import { getProductionConfigError, isManualIssuanceOnly } from "../src/services/production-config.ts";
const validConfig = {
  DOWNLOAD_EXE_URL: "https://downloads.example.test/app.exe",
  INSTALLER_SHA256: "a".repeat(64),
  SEPAY_BANK_NAME: "MBBank",
  SEPAY_BANK_BIN: "970422",
  SEPAY_ACCOUNT_NUMBER: "9988776655",
  SEPAY_ACCOUNT_NAME: "SECOND BRAIN",
  SEPAY_MONTHLY_VND: "199000",
  SEPAY_YEARLY_VND: "1490000",
  SEPAY_PERPETUAL_VND: "2990000",
  ED25519_PRIVATE_KEY_B64: "A".repeat(64),
  OUTBOX_ENCRYPTION_KEY_B64: "A".repeat(43),
  ADMIN_API_KEY: "admin-key-123456",
  POLAR_WEBHOOK_SECRET: "polar-secret-123456",
  SEPAY_WEBHOOK_API_KEY: "sepay-key-123456",
  RESEND_API_KEY: "resend-key-123456",
  POLAR_PRODUCT_MAP_JSON: JSON.stringify({ product_monthly: "monthly", product_yearly: "yearly", product_perpetual: "perpetual" }),
};

const productionConfig = { ...validConfig };

describe("production configuration validation", () => {
  it("accepts complete non-placeholder configuration", () => {
    expect(getProductionConfigError(productionConfig as never)).toBeNull();
  });

  it.each([
    ["INSTALLER_SHA256", { INSTALLER_SHA256: "0".repeat(64) }],
    ["SEPAY_ACCOUNT_NUMBER", { SEPAY_ACCOUNT_NUMBER: "0000000000" }],
    ["POLAR_PRODUCT_MAP_JSON", { POLAR_PRODUCT_MAP_JSON: "{}" }],
  ])("rejects placeholder %s", (_name, override) => {
    expect(getProductionConfigError({ ...productionConfig, ...override } as never)).toContain(_name);
  });

  it("allows manual issuance production config without payment or delivery secrets", () => {
    const manualConfig = {
      DEPLOYMENT_ENV: "production",
      LICENSE_ISSUANCE_MODE: "manual",
      ED25519_PRIVATE_KEY_B64: "A".repeat(64),
      ADMIN_API_KEY: "admin-key-123456",
    };
    expect(isManualIssuanceOnly(manualConfig as never)).toBe(true);
    expect(getProductionConfigError(manualConfig as never)).toBeNull();
  });
});
