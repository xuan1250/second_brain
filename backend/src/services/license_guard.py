"""FastAPI license enforcement service with stat-cached DPAPI/Ed25519 evaluation and heartbeat."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

from src.config import Settings
from src.desktop.config import DesktopConfig, DesktopPaths
from src.desktop.licensing import (
    DesktopLicenseService,
    EntitlementResult,
    SignedLeasePayload,
    StoredLicenseRecord,
    evaluate_local_entitlement,
    parse_utc_iso,
)
from src.services.compute_profile_service import _resolve_desktop_context

logger = logging.getLogger(__name__)

_DEFAULT_HEARTBEAT_INTERVAL_SEC = 4.0 * 3600.0
_HEARTBEAT_RETRY_BACKOFF_SEC: tuple[float, ...] = (60.0, 300.0, 900.0)
_PROACTIVE_REFRESH_WINDOW_SEC = 2.0 * 3600.0
_FAILED_BG_REFRESH_COOLDOWN_SEC = 60.0


def is_license_enforcement_enabled() -> bool:
    """Return True when `SECOND_BRAIN_LICENSE_ENFORCED` enables sidecar Read-Only gating."""
    raw = (os.environ.get("SECOND_BRAIN_LICENSE_ENFORCED") or "").strip().lower()
    return raw in ("1", "true", "yes")


def build_license_required_message(status_summary: dict[str, Any]) -> str:
    """Build a user-facing Read-Only Mode explanation tailored to the license reason."""
    reason = str(status_summary.get("reason") or "missing")
    messages = {
        "missing": "Activate a license key or start a 14-day free trial to upload, ingest, or start new chats.",
        "trial_expired": "Your 14-day free trial has ended. Second Brain is in Read-Only Mode until activated.",
        "license_expired": "Your license has expired. Second Brain is in Read-Only Mode until renewed.",
        "lease_expired": "Your 24-hour offline lease expired. Connect to the internet and refresh or renew your license.",
        "revoked": "This license has been revoked or refunded. Second Brain is in Read-Only Mode.",
        "deactivated": "This PC's activation seat was released. Activate a license key to resume writing.",
        "clock_tampered": "System clock discrepancy detected. Sync your Windows clock and click Refresh Status.",
        "corrupt_storage": "Stored license credentials could not be verified on this PC. Re-activate your license key.",
    }
    return messages.get(
        reason,
        "Second Brain is in Read-Only Mode. Existing documents remain searchable and readable.",
    )


def enforce_write_license_on_app_state(app_state: Any) -> None:
    """Raise HTTP 402 if `app_state.license_guard` enforces Read-Only Mode on write triggers."""
    license_guard = getattr(app_state, "license_guard", None)
    if license_guard is None:
        return
    status_dict = license_guard.get_status()
    if status_dict.get("enforced") and not status_dict.get("can_write"):
        from fastapi import HTTPException

        raise HTTPException(
            status_code=402,
            detail={
                "code": "license_required",
                "state": status_dict.get("state"),
                "status": status_dict.get("status"),
                "reason": status_dict.get("reason"),
                "message": build_license_required_message(status_dict),
            },
        )


class LicenseGuardService:
    """Bridge `DesktopLicenseService` into FastAPI routes with stat caching and online refresh."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        paths: DesktopPaths | None = None,
        config: DesktopConfig | None = None,
        desktop_service: DesktopLicenseService | None = None,
        enforced: bool | None = None,
        heartbeat_interval_sec: float = _DEFAULT_HEARTBEAT_INTERVAL_SEC,
        retry_backoff_sec: tuple[float, ...] = _HEARTBEAT_RETRY_BACKOFF_SEC,
    ) -> None:
        self._enforced_override = enforced
        self.heartbeat_interval_sec = max(0.05, float(heartbeat_interval_sec))
        self.retry_backoff_sec = retry_backoff_sec

        if desktop_service is not None:
            self.desktop_service = desktop_service
        else:
            if paths is not None:
                resolved_paths = paths
                resolved_config = config
            elif settings is not None:
                resolved_paths, resolved_config = _resolve_desktop_context(settings)
            else:
                resolved_paths = DesktopPaths()
                resolved_config = config
            self.desktop_service = DesktopLicenseService(
                paths=resolved_paths,
                config=resolved_config,
            )

        self._refresh_lock = asyncio.Lock()
        self._cached_stat: tuple[int, int] | None = None
        self._cached_record: StoredLicenseRecord | None = None
        self._cached_payload: SignedLeasePayload | None = None
        self._cached_err: str | None = "missing"
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._inflight_refresh_task: asyncio.Task[Any] | None = None
        self._next_bg_refresh_monotonic: float = 0.0

    @property
    def enforced(self) -> bool:
        if self._enforced_override is not None:
            return self._enforced_override
        return is_license_enforcement_enabled()

    def invalidate_cache(self) -> None:
        """Force the next read to reload and verify `license.bin` from disk."""
        self._cached_stat = None
        self._next_bg_refresh_monotonic = 0.0

    def _current_file_stat(self) -> tuple[int, int]:
        lic_path = self.desktop_service.paths.license_file_path
        try:
            st = lic_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return (-1, -1)

    def _load_cached_components(
        self,
        dev_hash: str,
    ) -> tuple[StoredLicenseRecord | None, SignedLeasePayload | None, str | None]:
        stat_key = self._current_file_stat()
        if stat_key != self._cached_stat:
            record, payload, err = self.desktop_service.storage.read_record(
                expected_device_hash=dev_hash,
                public_key_b64=self.desktop_service.public_key_b64,
            )
            self._cached_stat = stat_key
            self._cached_record = record
            self._cached_payload = payload
            self._cached_err = err
        return self._cached_record, self._cached_payload, self._cached_err

    def _format_unrestricted_status(self) -> dict[str, Any]:
        return {
            "enforced": False,
            "state": "unrestricted",
            "reason": "not_enforced",
            "can_write": True,
            "plan": None,
            "status": "unrestricted",
            "masked_key": None,
            "customer_email_masked": None,
            "max_devices": None,
            "seats_used": None,
            "issued_at": None,
            "lease_expires_at": None,
            "license_expires_at": None,
            "days_remaining": None,
            "requires_online_refresh": False,
            "offline_grace": False,
            "purchase_url": self.desktop_service._purchase_url(),
        }

    def evaluate_entitlement(self, *, now_utc: datetime | None = None) -> EntitlementResult:
        """Evaluate current license entitlement re-checking time/rollback on every call."""
        dev_hash = self.desktop_service._device_hash_fn()
        record, payload, err = self._load_cached_components(dev_hash)
        now = now_utc or self.desktop_service._now_fn().astimezone(timezone.utc)
        return evaluate_local_entitlement(
            record,
            payload=payload,
            storage_error=err,
            now_utc=now,
            expected_device_hash=dev_hash,
            public_key_b64=self.desktop_service.public_key_b64,
        )

    def _schedule_background_refresh(self) -> None:
        if not self.enforced:
            return
        if time.monotonic() < self._next_bg_refresh_monotonic:
            return
        record = self._cached_record
        if record is None or not record.activation_token:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._inflight_refresh_task is not None and not self._inflight_refresh_task.done():
            return
        self._inflight_refresh_task = asyncio.create_task(self._run_background_refresh())

    async def _run_background_refresh(self) -> None:
        try:
            res = await self.refresh()
            if res.get("ok"):
                self._next_bg_refresh_monotonic = 0.0
            else:
                self._next_bg_refresh_monotonic = time.monotonic() + _FAILED_BG_REFRESH_COOLDOWN_SEC
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._next_bg_refresh_monotonic = time.monotonic() + _FAILED_BG_REFRESH_COOLDOWN_SEC
            logger.debug("Background license lease refresh skipped/failed: %s", exc)

    def get_status(self, *, trigger_refresh: bool = True) -> dict[str, Any]:
        """Return API-ready license status dictionary and schedule soft refresh when < 2h left."""
        if not self.enforced:
            return self._format_unrestricted_status()
        entitlement = self.evaluate_entitlement()
        near_expiry = False
        if entitlement.can_write and entitlement.payload is not None:
            lease_dt = parse_utc_iso(entitlement.payload.lease_expires_at)
            if lease_dt is not None:
                now_utc = self.desktop_service._now_fn().astimezone(timezone.utc)
                remaining_sec = (lease_dt - now_utc).total_seconds()
                if 0.0 < remaining_sec <= _PROACTIVE_REFRESH_WINDOW_SEC:
                    near_expiry = True
        if trigger_refresh and (entitlement.requires_online_refresh or near_expiry):
            self._schedule_background_refresh()
        summary = self.desktop_service.format_summary(entitlement)
        summary["enforced"] = True
        return summary

    def _attach_enforced(self, result: dict[str, Any]) -> dict[str, Any]:
        lic = result.get("license")
        if isinstance(lic, dict):
            lic["enforced"] = self.enforced
        return result

    async def activate(self, license_key: str) -> dict[str, Any]:
        """Activate a license key online, persist DPAPI storage, and refresh cache."""
        async with self._refresh_lock:
            res = await asyncio.to_thread(self.desktop_service.activate, license_key)
            self.invalidate_cache()
            return self._attach_enforced(res)

    async def start_trial(self, *, recover: bool = False) -> dict[str, Any]:
        """Provision or recover a 14-day single-PC free trial."""
        async with self._refresh_lock:
            res = await asyncio.to_thread(self.desktop_service.start_trial, recover=recover)
            self.invalidate_cache()
            return self._attach_enforced(res)

    async def refresh(self) -> dict[str, Any]:
        """Perform an online lease refresh serialized under `_refresh_lock`."""
        async with self._refresh_lock:
            res = await asyncio.to_thread(self.desktop_service.verify_online)
            self.invalidate_cache()
            return self._attach_enforced(res)

    async def deactivate(self) -> dict[str, Any]:
        """Deactivate this PC's seat online and transition local storage cleanly."""
        async with self._refresh_lock:
            res = await asyncio.to_thread(self.desktop_service.deactivate)
            self.invalidate_cache()
            return self._attach_enforced(res)

    async def _heartbeat_loop(self) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_interval_sec)
            if not self.enforced:
                continue
            self.evaluate_entitlement()
            if self._cached_record is None or not self._cached_record.activation_token:
                continue

            res = await self.refresh()
            if res.get("ok"):
                continue

            if res.get("error_code") == "network_unreachable":
                for delay in self.retry_backoff_sec:
                    await asyncio.sleep(delay)
                    retry_res = await self.refresh()
                    if retry_res.get("ok") or retry_res.get("error_code") != "network_unreachable":
                        break

    def start_heartbeat(self) -> None:
        """Start periodic 4-hour background lease renewal task when enforcement is active."""
        if not self.enforced:
            return
        if self._heartbeat_task is not None and not self._heartbeat_task.done():
            return
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def stop_heartbeat(self) -> None:
        """Cancel and await background heartbeat and inflight refresh tasks cleanly."""
        for task_attr in ("_heartbeat_task", "_inflight_refresh_task"):
            task: asyncio.Task[Any] | None = getattr(self, task_attr, None)
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            setattr(self, task_attr, None)
