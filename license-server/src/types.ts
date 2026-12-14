export type LicensePlan = "trial" | "monthly" | "yearly" | "perpetual";
export type PaidLicensePlan = "monthly" | "yearly" | "perpetual";
export type LicenseRecordStatus = "active" | "expired" | "revoked";
export type SignedLeaseStatus = LicenseRecordStatus | "deactivated";

export interface SignedLeasePayload {
  schema_version: 1;
  license_id: string;
  plan: LicensePlan;
  status: SignedLeaseStatus;
  masked_key: string;
  customer_email_masked: string | null;
  device_hash: string;
  max_devices: number;
  seats_used: number;
  issued_at: string;
  lease_expires_at: string;
  license_expires_at: string | null;
}

export interface SignedLeaseEnvelope {
  payload_b64: string;
  signature_b64: string;
}

export interface LicenseRow {
  id: string;
  key_hash: string;
  masked_key: string;
  customer_email: string | null;
  customer_name: string | null;
  plan: LicensePlan;
  status: LicenseRecordStatus;
  max_devices: number;
  lease_ttl_seconds: number;
  external_ref: string | null;
  provider: string | null;
  provider_subscription_id: string | null;
  provider_order_id: string | null;
  last_provider_event_ts: number | null;
  revoked_at: string | null;
  expires_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface DeviceActivationRow {
  id: string;
  license_id: string;
  device_hash: string;
  activation_token_hash: string;
  app_version: string | null;
  os_version: string | null;
  activated_at: string;
  last_seen_at: string;
  deactivated_at: string | null;
}

export interface CheckoutOrderRow {
  order_code: string;
  status_token_hash: string;
  customer_email: string;
  customer_name: string | null;
  plan: PaidLicensePlan;
  expected_amount_vnd: number;
  receiving_account: string;
  receiving_bank: string;
  status: "pending" | "paid" | "expired" | "review_required";
  review_reason: string | null;
  provider_tx_id: string | null;
  license_id: string | null;
  expires_at: string;
  paid_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface EmailOutboxRow {
  id: string;
  license_id: string;
  recipient_email: string;
  recipient_name: string | null;
  plan: string;
  max_devices: number;
  encrypted_key_blob: string | null;
  idempotency_key: string;
  status: "pending" | "sent" | "reconcile_required" | "failed";
  attempts: number;
  next_attempt_at: string;
  first_queued_at: string;
  sent_at: string | null;
  provider_message_id: string | null;
  last_error: string | null;
  updated_at: string;
}

export interface Env {
  DB: D1Database;
  ED25519_PRIVATE_KEY_B64?: string;
  ED25519_PUBLIC_KEY_B64?: string;
  OUTBOX_ENCRYPTION_KEY_B64?: string;
  ADMIN_API_KEY?: string;
  POLAR_WEBHOOK_SECRET?: string;
  SEPAY_WEBHOOK_API_KEY?: string;
  RESEND_API_KEY?: string;
  RESEND_FROM_EMAIL?: string;
  DOWNLOAD_EXE_URL?: string;
  INSTALLER_SHA256?: string;
  SEPAY_BANK_NAME?: string;
  SEPAY_BANK_BIN?: string;
  SEPAY_ACCOUNT_NUMBER?: string;
  SEPAY_ACCOUNT_NAME?: string;
  SEPAY_MONTHLY_VND?: string;
  SEPAY_YEARLY_VND?: string;
  SEPAY_PERPETUAL_VND?: string;
  POLAR_PRODUCT_MAP_JSON?: string;
  POLAR_API_BASE_URL?: string;
  RESEND_API_BASE_URL?: string;
  DEPLOYMENT_ENV?: "test" | "staging" | "production" | string;
  LICENSE_ISSUANCE_MODE?: "manual" | "automated" | string;
}

export interface ServiceResult<T> {
  status: number;
  body: T;
}
