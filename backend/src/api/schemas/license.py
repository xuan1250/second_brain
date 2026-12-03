"""Pydantic v2 request and response schemas for desktop licensing endpoints."""
from __future__ import annotations

from pydantic import BaseModel, Field


class LicenseStatusResponse(BaseModel):
    """Current desktop license entitlement and seat summary (`snake_case` JSON)."""

    enforced: bool
    state: str
    reason: str
    can_write: bool
    plan: str | None = None
    status: str | None = None
    masked_key: str | None = None
    customer_email_masked: str | None = None
    max_devices: int | None = None
    seats_used: int | None = None
    issued_at: str | None = None
    lease_expires_at: str | None = None
    license_expires_at: str | None = None
    days_remaining: int | None = None
    requires_online_refresh: bool = False
    offline_grace: bool = False
    purchase_url: str


class LicenseActivateRequest(BaseModel):
    """License key activation request payload."""

    license_key: str = Field(..., min_length=4, max_length=128)


class LicenseTrialRequest(BaseModel):
    """14-day single-PC free trial request payload."""

    recover: bool = False


class LicenseActionResponse(BaseModel):
    """Result returned by `/system/license/{activate,trial,refresh}`."""

    ok: bool
    error_code: str | None = None
    message: str | None = None
    offline_grace: bool | None = None
    license: LicenseStatusResponse


class LicenseDeactivateResponse(BaseModel):
    """Result returned by `/system/license/deactivate` confirming remote seat release."""

    ok: bool
    seats_used: int | None = None
    error_code: str | None = None
    message: str | None = None
    license: LicenseStatusResponse
