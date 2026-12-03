-- Second Brain License Server D1 SQLite Schema

CREATE TABLE IF NOT EXISTS licenses (
    id TEXT PRIMARY KEY,
    key_hash TEXT NOT NULL UNIQUE,
    masked_key TEXT NOT NULL,
    customer_email TEXT,
    customer_name TEXT,
    plan TEXT NOT NULL CHECK (plan IN ('trial', 'monthly', 'yearly', 'perpetual')),
    status TEXT NOT NULL CHECK (status IN ('active', 'expired', 'revoked')),
    max_devices INTEGER NOT NULL DEFAULT 2,
    lease_ttl_seconds INTEGER NOT NULL DEFAULT 86400,
    external_ref TEXT,
    provider TEXT,
    provider_subscription_id TEXT,
    provider_order_id TEXT,
    last_provider_event_ts INTEGER,
    revoked_at TEXT,
    expires_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_licenses_provider_subscription
    ON licenses (provider, provider_subscription_id)
    WHERE provider_subscription_id IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS idx_licenses_provider_order
    ON licenses (provider, provider_order_id)
    WHERE provider_order_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_licenses_email
    ON licenses (customer_email)
    WHERE customer_email IS NOT NULL;

CREATE TABLE IF NOT EXISTS device_activations (
    id TEXT PRIMARY KEY,
    license_id TEXT NOT NULL REFERENCES licenses(id),
    device_hash TEXT NOT NULL,
    activation_token_hash TEXT NOT NULL,
    app_version TEXT,
    os_version TEXT,
    activated_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    deactivated_at TEXT,
    UNIQUE (license_id, device_hash)
);

CREATE INDEX IF NOT EXISTS idx_device_activations_active_seats
    ON device_activations (license_id, deactivated_at);

CREATE TABLE IF NOT EXISTS trial_claims (
    device_hash TEXT PRIMARY KEY,
    license_id TEXT NOT NULL REFERENCES licenses(id),
    claimed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS checkout_orders (
    order_code TEXT PRIMARY KEY,
    status_token_hash TEXT NOT NULL UNIQUE,
    customer_email TEXT NOT NULL,
    customer_name TEXT,
    plan TEXT NOT NULL CHECK (plan IN ('monthly', 'yearly', 'perpetual')),
    expected_amount_vnd INTEGER NOT NULL,
    receiving_account TEXT NOT NULL,
    receiving_bank TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'paid', 'expired', 'review_required')),
    review_reason TEXT,
    provider_tx_id TEXT UNIQUE,
    license_id TEXT REFERENCES licenses(id),
    expires_at TEXT NOT NULL,
    paid_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_checkout_orders_status_expires
    ON checkout_orders (status, expires_at);

CREATE TABLE IF NOT EXISTS webhook_events (
    provider TEXT NOT NULL,
    event_id TEXT NOT NULL,
    event_type TEXT,
    outcome TEXT NOT NULL DEFAULT 'processed',
    detail TEXT,
    processed_at TEXT NOT NULL,
    PRIMARY KEY (provider, event_id)
);

CREATE TABLE IF NOT EXISTS email_outbox (
    id TEXT PRIMARY KEY,
    license_id TEXT NOT NULL REFERENCES licenses(id),
    recipient_email TEXT NOT NULL,
    recipient_name TEXT,
    plan TEXT NOT NULL,
    max_devices INTEGER NOT NULL,
    encrypted_key_blob TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL CHECK (status IN ('pending', 'sent', 'reconcile_required', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TEXT NOT NULL,
    first_queued_at TEXT NOT NULL,
    sent_at TEXT,
    provider_message_id TEXT,
    last_error TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_email_outbox_pending
    ON email_outbox (status, next_attempt_at);

CREATE TABLE IF NOT EXISTS rate_limits (
    bucket_key TEXT PRIMARY KEY,
    window_start INTEGER NOT NULL,
    hit_count INTEGER NOT NULL
);
