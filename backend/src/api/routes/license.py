"""FastAPI routes for desktop license status, activation, free trial, refresh, and seat release."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_license_guard
from src.api.schemas import (
    LicenseActionResponse,
    LicenseActivateRequest,
    LicenseDeactivateResponse,
    LicenseStatusResponse,
    LicenseTrialRequest,
)
from src.services.license_guard import LicenseGuardService

router = APIRouter(prefix="/system/license", tags=["system", "license"])


@router.get("", response_model=LicenseStatusResponse)
async def get_license_status(
    guard: LicenseGuardService = Depends(get_license_guard),
) -> LicenseStatusResponse:
    """Return the active desktop entitlement status (never exposing raw keys or tokens)."""
    return LicenseStatusResponse.model_validate(guard.get_status())


@router.post("/activate", response_model=LicenseActionResponse)
async def activate_license(
    payload: LicenseActivateRequest,
    guard: LicenseGuardService = Depends(get_license_guard),
) -> LicenseActionResponse:
    """Activate a license key online, persist its signed lease locally, and update status."""
    res = await guard.activate(payload.license_key)
    return LicenseActionResponse.model_validate(res)


@router.post("/trial", response_model=LicenseActionResponse)
async def start_free_trial(
    payload: LicenseTrialRequest | None = None,
    guard: LicenseGuardService = Depends(get_license_guard),
) -> LicenseActionResponse:
    """Start or explicitly recover a 14-day single-PC free trial."""
    recover = bool(payload.recover) if payload is not None else False
    res = await guard.start_trial(recover=recover)
    return LicenseActionResponse.model_validate(res)


@router.post("/refresh", response_model=LicenseActionResponse)
async def refresh_license(
    guard: LicenseGuardService = Depends(get_license_guard),
) -> LicenseActionResponse:
    """Refresh the stored 24-hour signed lease online against the license server."""
    res = await guard.refresh()
    return LicenseActionResponse.model_validate(res)


@router.post("/deactivate", response_model=LicenseDeactivateResponse)
async def deactivate_license(
    guard: LicenseGuardService = Depends(get_license_guard),
) -> LicenseDeactivateResponse:
    """Deactivate this PC's seat online and transition local storage to deactivated Read-Only."""
    res = await guard.deactivate()
    return LicenseDeactivateResponse.model_validate(res)
