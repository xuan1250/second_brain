"""Windows DPAPI license storage, machine fingerprinting, Ed25519 lease verification, and online client."""
from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import hashlib
import hmac
import json
import logging
import os
import platform
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from pydantic import BaseModel, ConfigDict

from src.desktop.config import (
    DEFAULT_LICENSE_SERVER_URL,
    DEFAULT_PURCHASE_URL,
    DesktopConfig,
    DesktopPaths,
    load_desktop_config,
)

logger = logging.getLogger(__name__)

# Replace via SECOND_BRAIN_LICENSE_PUBLIC_KEY or release-time build configuration before distribution.
DEFAULT_LICENSE_PUBLIC_KEY_B64 = "b8YtaQqMZJUP6UUd_7mNHxyzNPdAf1W0DOeqXrwXVLE"
_DEVICE_HMAC_KEY = b"second-brain-device-v1"
_CLOCK_ROLLBACK_GRACE = timedelta(minutes=5)
_SERVER_CLOCK_ALIGN_TOLERANCE = timedelta(minutes=10)
_PORTABLE_PREFIX = b"SBDPAPI_PORTABLE_V1:"

LicenseState = Literal["unlicensed", "active", "read_only"]
LicenseReason = Literal[
    "ok",
    "offline_grace",
    "missing",
    "corrupt_storage",
    "clock_tampered",
    "license_expired",
    "lease_expired",
    "revoked",
    "deactivated",
]


def _b64url_decode(data: str) -> bytes:
    cleaned = data.strip().replace("-", "+").replace("_", "/")
    pad = (-len(cleaned)) % 4
    return base64.b64decode(cleaned + ("=" * pad), validate=True)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def parse_utc_iso(value: str | None) -> datetime | None:
    """Parse an ISO-8601 UTC timestamp string into an aware UTC datetime."""
    if not value or not isinstance(value, str):
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def mask_license_key(key: str | None) -> str | None:
    """Mask a license key, protecting shorter bearer tokens."""
    if not key or not isinstance(key, str):
        return None
    cleaned = key.strip()
    if not cleaned:
        return None
    if len(cleaned) < 16:
        return "••••" + cleaned[-2:]
    return "••••-" + cleaned[-4:]


def get_app_version(default: str = "0.1.0") -> str:
    """Read application version from installed config/package metadata when available."""
    try:
        from importlib.metadata import version

        return version("second-brain")
    except Exception:
        return default


def get_os_version() -> str:
    """Return a concise non-identifying OS platform string."""
    return f"{platform.system()}-{platform.release()}"


def _read_windows_machine_guid() -> str | None:
    """Read HKLM\\SOFTWARE\\Microsoft\\Cryptography\\MachineGuid using 64-bit registry view."""
    if sys.platform != "win32":
        return None
    try:
        import winreg

        access = winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0)
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
            0,
            access,
        ) as key:
            val, _ = winreg.QueryValueEx(key, "MachineGuid")
            cleaned = str(val or "").strip()
            return cleaned or None
    except OSError:
        return None


def compute_device_hash() -> str:
    """Compute privacy-safe 64-char hex HMAC-SHA256 machine fingerprint."""
    raw_id = _read_windows_machine_guid()
    if not raw_id:
        raw_id = f"{uuid.getnode()}|{platform.node()}"
    return hmac.new(_DEVICE_HMAC_KEY, raw_id.encode("utf-8"), hashlib.sha256).hexdigest()


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


def _win32_crypt_protect(data: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.wintypes.LPCWSTR,
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptProtectData.restype = ctypes.wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    in_buf = (ctypes.c_ubyte * max(1, len(data))).from_buffer_copy(data or b"\x00")
    in_blob = _DataBlob(cbData=len(data), pbData=in_buf)
    out_blob = _DataBlob()

    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "SecondBrainLicense",
        None,
        None,
        None,
        0x1,  # CRYPTPROTECT_UI_FORBIDDEN
        ctypes.byref(out_blob),
    )
    if not ok:
        raise ctypes.WinError()
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)


def _win32_crypt_unprotect(blob: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.POINTER(ctypes.wintypes.LPWSTR),
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptUnprotectData.restype = ctypes.wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    in_buf = (ctypes.c_ubyte * max(1, len(blob))).from_buffer_copy(blob or b"\x00")
    in_blob = _DataBlob(cbData=len(blob), pbData=in_buf)
    out_blob = _DataBlob()

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        0x1,  # CRYPTPROTECT_UI_FORBIDDEN
        ctypes.byref(out_blob),
    )
    if not ok:
        raise ctypes.WinError()
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)


def seal_bytes_dpapi(data: bytes) -> bytes:
    """Encrypt bytes with Win32 DPAPI on Windows, or portable tagged encoding on POSIX test hosts."""
    if sys.platform == "win32":
        return _win32_crypt_protect(data)
    return _PORTABLE_PREFIX + base64.urlsafe_b64encode(data)


def unseal_bytes_dpapi(blob: bytes) -> bytes:
    """Decrypt DPAPI bytes on Windows, or portable tagged encoding on POSIX test hosts."""
    if sys.platform == "win32":
        return _win32_crypt_unprotect(blob)
    if not blob.startswith(_PORTABLE_PREFIX):
        raise ValueError("Invalid portable license blob header")
    return base64.urlsafe_b64decode(blob[len(_PORTABLE_PREFIX) :])


class SignedLeaseEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payload_b64: str
    signature_b64: str


class SignedLeasePayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: Literal[1]
    license_id: str
    plan: Literal["trial", "monthly", "yearly", "perpetual"]
    status: Literal["active", "expired", "revoked", "deactivated"]
    masked_key: str
    customer_email_masked: str | None = None
    device_hash: str
    max_devices: int
    seats_used: int
    issued_at: str
    lease_expires_at: str
    license_expires_at: str | None = None


class StoredLicenseRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: int = 1
    license_key: str | None = None
    activation_token: str | None = None
    envelope: SignedLeaseEnvelope
    last_seen_utc: str
    generation: int = 1


@dataclass(frozen=True)
class EntitlementResult:
    state: LicenseState
    reason: LicenseReason
    can_write: bool
    requires_online_refresh: bool
    offline_grace: bool
    payload: SignedLeasePayload | None = None
    days_remaining: int | None = None


def resolve_public_key_bytes(public_key_b64: str | None = None) -> bytes:
    """Resolve the 32-byte Ed25519 verifying key, honoring SECOND_BRAIN_LICENSE_PUBLIC_KEY."""
    raw_b64 = (
        (public_key_b64 or "").strip()
        or (os.environ.get("SECOND_BRAIN_LICENSE_PUBLIC_KEY") or "").strip()
        or DEFAULT_LICENSE_PUBLIC_KEY_B64
    )
    raw_bytes = _b64url_decode(raw_b64)
    if len(raw_bytes) != 32:
        raise ValueError(f"Expected 32-byte Ed25519 public key, got {len(raw_bytes)} bytes")
    return raw_bytes


def verify_signed_lease(
    envelope: SignedLeaseEnvelope | dict[str, Any],
    *,
    expected_device_hash: str | None = None,
    public_key_b64: str | None = None,
) -> SignedLeasePayload:
    """Verify Ed25519 signature over `payload_b64` ASCII bytes and validate schema/binding."""
    env_obj = envelope if isinstance(envelope, SignedLeaseEnvelope) else SignedLeaseEnvelope.model_validate(envelope)
    pub_bytes = resolve_public_key_bytes(public_key_b64)
    pub_key = Ed25519PublicKey.from_public_bytes(pub_bytes)
    sig_bytes = _b64url_decode(env_obj.signature_b64)
    try:
        pub_key.verify(sig_bytes, env_obj.payload_b64.encode("ascii"))
    except InvalidSignature as exc:
        raise ValueError("Invalid Ed25519 lease signature") from exc

    raw_json = _b64url_decode(env_obj.payload_b64).decode("utf-8")
    data = json.loads(raw_json)
    payload = SignedLeasePayload.model_validate(data)

    issued_dt = parse_utc_iso(payload.issued_at)
    lease_dt = parse_utc_iso(payload.lease_expires_at)
    if issued_dt is None or lease_dt is None:
        raise ValueError("Missing or invalid lease timestamps")
    if lease_dt < issued_dt:
        raise ValueError("lease_expires_at precedes issued_at")
    if payload.license_expires_at is not None and parse_utc_iso(payload.license_expires_at) is None:
        raise ValueError("Invalid license_expires_at timestamp")

    target_hash = expected_device_hash or compute_device_hash()
    if payload.device_hash != target_hash:
        raise ValueError("Lease device_hash does not match this machine")

    return payload


def evaluate_local_entitlement(
    record: StoredLicenseRecord | None,
    *,
    payload: SignedLeasePayload | None = None,
    storage_error: str | None = None,
    now_utc: datetime | None = None,
    expected_device_hash: str | None = None,
    public_key_b64: str | None = None,
    offline_grace: bool = False,
) -> EntitlementResult:
    """Evaluate write entitlement dynamically from verified lease state and current UTC time."""
    if storage_error == "corrupt_storage":
        return EntitlementResult(
            state="read_only",
            reason="corrupt_storage",
            can_write=False,
            requires_online_refresh=False,
            offline_grace=False,
        )

    if record is None:
        return EntitlementResult(
            state="unlicensed",
            reason="missing",
            can_write=False,
            requires_online_refresh=False,
            offline_grace=False,
        )

    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)

    verified_payload = payload
    if verified_payload is None:
        try:
            verified_payload = verify_signed_lease(
                record.envelope,
                expected_device_hash=expected_device_hash,
                public_key_b64=public_key_b64,
            )
        except Exception:
            return EntitlementResult(
                state="read_only",
                reason="corrupt_storage",
                can_write=False,
                requires_online_refresh=False,
                offline_grace=False,
            )

    last_seen = parse_utc_iso(record.last_seen_utc)
    if last_seen is None or now < (last_seen - _CLOCK_ROLLBACK_GRACE):
        return EntitlementResult(
            state="read_only",
            reason="clock_tampered",
            can_write=False,
            requires_online_refresh=True,
            offline_grace=False,
            payload=verified_payload,
        )

    days_remaining: int | None = None
    license_exp = parse_utc_iso(verified_payload.license_expires_at)
    if license_exp is not None:
        delta = license_exp - now
        days_remaining = max(0, int(delta.total_seconds() // 86400))

    if verified_payload.status == "deactivated":
        return EntitlementResult(
            state="read_only",
            reason="deactivated",
            can_write=False,
            requires_online_refresh=False,
            offline_grace=False,
            payload=verified_payload,
            days_remaining=days_remaining,
        )
    if verified_payload.status == "revoked":
        return EntitlementResult(
            state="read_only",
            reason="revoked",
            can_write=False,
            requires_online_refresh=False,
            offline_grace=False,
            payload=verified_payload,
            days_remaining=days_remaining,
        )
    if verified_payload.status == "expired" or (license_exp is not None and license_exp <= now):
        return EntitlementResult(
            state="read_only",
            reason="license_expired",
            can_write=False,
            requires_online_refresh=False,
            offline_grace=False,
            payload=verified_payload,
            days_remaining=0 if license_exp is not None else days_remaining,
        )

    lease_exp = parse_utc_iso(verified_payload.lease_expires_at)
    if lease_exp is None or lease_exp <= now:
        return EntitlementResult(
            state="read_only",
            reason="lease_expired",
            can_write=False,
            requires_online_refresh=True,
            offline_grace=False,
            payload=verified_payload,
            days_remaining=days_remaining,
        )

    return EntitlementResult(
        state="active",
        reason="offline_grace" if offline_grace else "ok",
        can_write=True,
        requires_online_refresh=False,
        offline_grace=offline_grace,
        payload=verified_payload,
        days_remaining=days_remaining,
    )


class LicenseStorage:
    """Interprocess-locked, DPAPI-sealed, generation-checked storage for `license.bin`."""

    _thread_lock = threading.RLock()

    def __init__(self, paths: DesktopPaths | None = None) -> None:
        self.paths = paths or DesktopPaths()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.paths.config_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.paths.license_lock_path
        with self._thread_lock:
            with open(lock_path, "a+b") as lock_fh:
                if lock_path.stat().st_size == 0:
                    lock_fh.write(b"\x00")
                    lock_fh.flush()
                if sys.platform == "win32":
                    import msvcrt

                    lock_fh.seek(0)
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if sys.platform == "win32":
                        import msvcrt

                        lock_fh.seek(0)
                        msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _read_unlocked(
        self,
        *,
        expected_device_hash: str | None = None,
        public_key_b64: str | None = None,
    ) -> tuple[StoredLicenseRecord | None, SignedLeasePayload | None, str | None]:
        lic_path = self.paths.license_file_path
        if not lic_path.is_file():
            return None, None, "missing"
        try:
            sealed = lic_path.read_bytes()
            if not sealed:
                return None, None, "corrupt_storage"
            raw_json = unseal_bytes_dpapi(sealed).decode("utf-8")
            record = StoredLicenseRecord.model_validate_json(raw_json)
            payload = verify_signed_lease(
                record.envelope,
                expected_device_hash=expected_device_hash,
                public_key_b64=public_key_b64,
            )
            return record, payload, None
        except Exception as exc:
            logger.warning("License storage unreadable or invalid (%s): %s", lic_path, exc)
            return None, None, "corrupt_storage"

    def read_record(
        self,
        *,
        expected_device_hash: str | None = None,
        public_key_b64: str | None = None,
    ) -> tuple[StoredLicenseRecord | None, SignedLeasePayload | None, str | None]:
        """Load and verify DPAPI-sealed `license.bin` under the interprocess lock."""
        with self._locked():
            return self._read_unlocked(
                expected_device_hash=expected_device_hash,
                public_key_b64=public_key_b64,
            )

    def _write_unlocked(self, record: StoredLicenseRecord) -> None:
        target = self.paths.license_file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        sealed = seal_bytes_dpapi(record.model_dump_json().encode("utf-8"))
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(target.parent),
                prefix=f".{target.stem}_",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = tmp_fh.name
                tmp_fh.write(sealed)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
            for attempt in range(3):
                try:
                    os.replace(tmp_path, target)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.02)
        except Exception:
            if tmp_path:
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def write_record_cas(
        self,
        record: StoredLicenseRecord,
        *,
        expected_generation: int | None = None,
        allow_clock_reset: bool = False,
        expected_device_hash: str | None = None,
        public_key_b64: str | None = None,
    ) -> tuple[bool, StoredLicenseRecord | None]:
        """Atomically persist `record` if generation matches `expected_generation`."""
        with self._locked():
            current, _, err = self._read_unlocked(
                expected_device_hash=expected_device_hash,
                public_key_b64=public_key_b64,
            )
            current_gen = current.generation if current is not None else 0
            if expected_generation is not None:
                can_replace_generation_zero = (
                    expected_generation == 0 and current is None and err in ("missing", "corrupt_storage")
                )
                if not can_replace_generation_zero and (err == "corrupt_storage" or current_gen != expected_generation):
                    return False, current

            last_seen = record.last_seen_utc
            if current is not None and not allow_clock_reset:
                prev_dt = parse_utc_iso(current.last_seen_utc)
                next_dt = parse_utc_iso(record.last_seen_utc)
                if prev_dt is not None and (next_dt is None or prev_dt > next_dt):
                    last_seen = current.last_seen_utc

            next_record = StoredLicenseRecord(
                schema_version=1,
                license_key=record.license_key,
                activation_token=record.activation_token,
                envelope=record.envelope,
                last_seen_utc=last_seen,
                generation=current_gen + 1,
            )
            self._write_unlocked(next_record)
            return True, next_record

    def bump_last_seen(
        self,
        now_utc: datetime,
        *,
        expected_device_hash: str | None = None,
        public_key_b64: str | None = None,
    ) -> None:
        """Advance monotonic `last_seen_utc` high-water mark without altering generation or lease."""
        with self._locked():
            current, _, _ = self._read_unlocked(
                expected_device_hash=expected_device_hash,
                public_key_b64=public_key_b64,
            )
            if current is None:
                return
            prev_dt = parse_utc_iso(current.last_seen_utc)
            if prev_dt is not None and now_utc <= prev_dt:
                return
            updated = current.model_copy(update={"last_seen_utc": now_utc.isoformat()})
            self._write_unlocked(updated)


class LicenseClientError(RuntimeError):
    """Structured error from the remote license server or transport layer."""

    def __init__(self, error_code: str, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code


class LicenseClient:
    """Stdlib HTTPS client for `/v1/licenses/{trial,activate,verify,deactivate}`."""

    def __init__(self, base_url: str, *, timeout: float = 8.0) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.default_timeout = float(timeout)

    def _post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": f"SecondBrainDesktop/{get_app_version()}",
            },
        )
        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise LicenseClientError("invalid_response", "License server returned non-object JSON.")
            return parsed
        except urllib.error.HTTPError as exc:
            raw_err = exc.read().decode("utf-8", errors="replace")
            err_code = f"http_{exc.code}"
            err_msg = f"License server returned HTTP {exc.code}."
            try:
                err_json = json.loads(raw_err)
                if isinstance(err_json, dict):
                    if isinstance(err_json.get("error_code"), str):
                        err_code = err_json["error_code"]
                    if isinstance(err_json.get("message"), str):
                        err_msg = err_json["message"]
            except ValueError:
                pass
            raise LicenseClientError(err_code, err_msg, status_code=exc.code) from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise LicenseClientError(
                "network_unreachable",
                f"Could not reach license server: {exc}",
            ) from exc

    def start_trial(
        self,
        *,
        device_hash: str,
        activation_token: str | None = None,
        recover: bool = False,
        app_version: str | None = None,
        os_version: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "device_hash": device_hash,
            "app_version": app_version or get_app_version(),
            "os_version": os_version or get_os_version(),
        }
        if activation_token:
            body["activation_token"] = activation_token
        if recover:
            body["recover"] = True
        return self._post("/v1/licenses/trial", body, timeout=timeout)

    def activate(
        self,
        *,
        license_key: str,
        device_hash: str,
        app_version: str | None = None,
        os_version: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self._post(
            "/v1/licenses/activate",
            {
                "license_key": license_key.strip(),
                "device_hash": device_hash,
                "app_version": app_version or get_app_version(),
                "os_version": os_version or get_os_version(),
            },
            timeout=timeout,
        )

    def verify_online(
        self,
        *,
        activation_token: str,
        license_id: str,
        device_hash: str,
        app_version: str | None = None,
        os_version: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self._post(
            "/v1/licenses/verify",
            {
                "activation_token": activation_token,
                "license_id": license_id,
                "device_hash": device_hash,
                "app_version": app_version or get_app_version(),
                "os_version": os_version or get_os_version(),
            },
            timeout=timeout,
        )

    def deactivate(
        self,
        *,
        activation_token: str,
        license_id: str,
        device_hash: str,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self._post(
            "/v1/licenses/deactivate",
            {
                "activation_token": activation_token,
                "license_id": license_id,
                "device_hash": device_hash,
            },
            timeout=timeout,
        )


def resolve_license_server_url(
    paths: DesktopPaths | None = None,
    config: DesktopConfig | None = None,
) -> str:
    """Resolve license server URL honoring env override over DesktopConfig."""
    env_url = (os.environ.get("SECOND_BRAIN_LICENSE_SERVER_URL") or "").strip()
    if env_url:
        return env_url.rstrip("/")
    cfg = config or load_desktop_config(paths)
    return (cfg.license_server_url or DEFAULT_LICENSE_SERVER_URL).strip().rstrip("/")


class DesktopLicenseService:
    """High-level coordinator for desktop activation, trial, DPAPI persistence, and refresh."""

    def __init__(
        self,
        paths: DesktopPaths | None = None,
        config: DesktopConfig | None = None,
        *,
        client: LicenseClient | None = None,
        storage: LicenseStorage | None = None,
        public_key_b64: str | None = None,
        device_hash_fn: Any | None = None,
        now_fn: Any | None = None,
    ) -> None:
        self.paths = paths or DesktopPaths()
        self.config = config or load_desktop_config(self.paths)
        self.storage = storage or LicenseStorage(self.paths)
        self._client = client
        self.public_key_b64 = public_key_b64
        self._device_hash_fn = device_hash_fn or compute_device_hash
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

    @property
    def client(self) -> LicenseClient:
        if self._client is None:
            self._client = LicenseClient(resolve_license_server_url(self.paths, self.config))
        return self._client

    def _purchase_url(self) -> str:
        """Return a checkout URL only when automated issuance is explicitly enabled."""
        issuance_mode = (os.environ.get("SECOND_BRAIN_LICENSE_ISSUANCE_MODE") or "manual").strip().lower()
        if issuance_mode != "automated":
            return ""
        env_purchase = (os.environ.get("SECOND_BRAIN_PURCHASE_URL") or "").strip()
        return env_purchase or DEFAULT_PURCHASE_URL

    def format_summary(self, entitlement: EntitlementResult) -> dict[str, Any]:
        p = entitlement.payload
        return {
            "state": entitlement.state,
            "reason": entitlement.reason,
            "can_write": entitlement.can_write,
            "plan": p.plan if p else None,
            "status": p.status if p else None,
            "masked_key": p.masked_key if p else None,
            "customer_email_masked": p.customer_email_masked if p else None,
            "max_devices": p.max_devices if p else None,
            "seats_used": p.seats_used if p else None,
            "issued_at": p.issued_at if p else None,
            "lease_expires_at": p.lease_expires_at if p else None,
            "license_expires_at": p.license_expires_at if p else None,
            "days_remaining": entitlement.days_remaining,
            "requires_online_refresh": entitlement.requires_online_refresh,
            "offline_grace": entitlement.offline_grace,
            "purchase_url": self._purchase_url(),
        }

    def evaluate_local(
        self,
        *,
        now_utc: datetime | None = None,
        offline_grace: bool = False,
    ) -> EntitlementResult:
        dev_hash = self._device_hash_fn()
        record, payload, err = self.storage.read_record(
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        now = now_utc or self._now_fn()
        return evaluate_local_entitlement(
            record,
            payload=payload,
            storage_error=err,
            now_utc=now,
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
            offline_grace=offline_grace,
        )

    def get_status_summary(self, *, now_utc: datetime | None = None) -> dict[str, Any]:
        return self.format_summary(self.evaluate_local(now_utc=now_utc))

    def activate(self, license_key: str) -> dict[str, Any]:
        cleaned_key = (license_key or "").strip()
        if not cleaned_key:
            return {
                "ok": False,
                "error_code": "invalid_key",
                "message": "Please enter a valid license key.",
                "license": self.get_status_summary(),
            }

        dev_hash = self._device_hash_fn()
        current_record, _, _ = self.storage.read_record(
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        captured_generation = current_record.generation if current_record is not None else 0
        try:
            resp = self.client.activate(license_key=cleaned_key, device_hash=dev_hash)
        except LicenseClientError as exc:
            return {
                "ok": False,
                "error_code": exc.error_code,
                "message": exc.message,
                "license": self.get_status_summary(),
            }

        try:
            envelope = SignedLeaseEnvelope.model_validate(resp["envelope"])
            payload = verify_signed_lease(
                envelope,
                expected_device_hash=dev_hash,
                public_key_b64=self.public_key_b64,
            )
            token = str(resp.get("activation_token") or "").strip()
            if not token:
                raise ValueError("Missing activation_token in server response")
        except Exception as exc:
            return {
                "ok": False,
                "error_code": "invalid_server_envelope",
                "message": f"Server returned an invalid signed lease: {exc}",
                "license": self.get_status_summary(),
            }

        now = self._now_fn().astimezone(timezone.utc)
        server_issued = parse_utc_iso(payload.issued_at)
        clock_aligned = (
            server_issued is not None and abs((now - server_issued).total_seconds()) <= _SERVER_CLOCK_ALIGN_TOLERANCE.total_seconds()
        )
        record = StoredLicenseRecord(
            license_key=cleaned_key,
            activation_token=token,
            envelope=envelope,
            last_seen_utc=(server_issued if clock_aligned and server_issued is not None else now).isoformat(),
            generation=captured_generation + 1,
        )
        written, persisted = self.storage.write_record_cas(
            record,
            expected_generation=captured_generation,
            allow_clock_reset=clock_aligned,
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        if not written or persisted is None:
            latest_ent = self.evaluate_local(now_utc=now)
            return {
                "ok": latest_ent.state == "active",
                "stale_activation_discarded": True,
                "license": self.format_summary(latest_ent),
            }
        ent = evaluate_local_entitlement(
            persisted,
            payload=payload,
            now_utc=now,
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        return {
            "ok": ent.state == "active",
            "license": self.format_summary(ent),
        }

    def start_trial(self, *, recover: bool = False) -> dict[str, Any]:
        dev_hash = self._device_hash_fn()
        existing, _, _ = self.storage.read_record(
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        captured_generation = existing.generation if existing is not None else 0
        existing_token = existing.activation_token if existing else None

        try:
            resp = self.client.start_trial(
                device_hash=dev_hash,
                activation_token=existing_token,
                recover=recover,
            )
        except LicenseClientError as exc:
            return {
                "ok": False,
                "error_code": exc.error_code,
                "message": exc.message,
                "license": self.get_status_summary(),
            }

        try:
            envelope = SignedLeaseEnvelope.model_validate(resp["envelope"])
            payload = verify_signed_lease(
                envelope,
                expected_device_hash=dev_hash,
                public_key_b64=self.public_key_b64,
            )
            token = str(resp.get("activation_token") or existing_token or "").strip()
            if not token:
                raise ValueError("Missing activation_token in trial response")
        except Exception as exc:
            return {
                "ok": False,
                "error_code": "invalid_server_envelope",
                "message": f"Server returned an invalid trial lease: {exc}",
                "license": self.get_status_summary(),
            }

        now = self._now_fn().astimezone(timezone.utc)
        server_issued = parse_utc_iso(payload.issued_at)
        clock_aligned = (
            server_issued is not None and abs((now - server_issued).total_seconds()) <= _SERVER_CLOCK_ALIGN_TOLERANCE.total_seconds()
        )
        raw_trial_key = resp.get("license_key") or (existing.license_key if existing else None)
        record = StoredLicenseRecord(
            license_key=raw_trial_key,
            activation_token=token,
            envelope=envelope,
            last_seen_utc=(server_issued if clock_aligned and server_issued is not None else now).isoformat(),
            generation=captured_generation + 1,
        )
        written, persisted = self.storage.write_record_cas(
            record,
            expected_generation=captured_generation,
            allow_clock_reset=clock_aligned,
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        if not written or persisted is None:
            latest_ent = self.evaluate_local(now_utc=now)
            return {
                "ok": latest_ent.state == "active",
                "stale_trial_discarded": True,
                "license": self.format_summary(latest_ent),
            }
        ent = evaluate_local_entitlement(
            persisted,
            payload=payload,
            now_utc=now,
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        return {
            "ok": ent.state == "active",
            "license": self.format_summary(ent),
        }

    def verify_online(self, *, timeout: float | None = None) -> dict[str, Any]:
        dev_hash = self._device_hash_fn()
        record, payload, err = self.storage.read_record(
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        now = self._now_fn().astimezone(timezone.utc)

        if err == "corrupt_storage" or record is None or payload is None:
            ent = evaluate_local_entitlement(
                record,
                payload=payload,
                storage_error=err,
                now_utc=now,
                expected_device_hash=dev_hash,
                public_key_b64=self.public_key_b64,
            )
            return {
                "ok": False,
                "error_code": "corrupt_storage" if err == "corrupt_storage" else "missing_license",
                "message": "No active stored credentials to refresh.",
                "license": self.format_summary(ent),
            }

        if not record.activation_token:
            ent = evaluate_local_entitlement(
                record,
                payload=payload,
                now_utc=now,
                expected_device_hash=dev_hash,
                public_key_b64=self.public_key_b64,
            )
            return {
                "ok": False,
                "error_code": "deactivated" if payload.status == "deactivated" else "missing_activation_token",
                "message": "This device seat is not active. Activate a license key to re-enable writes.",
                "license": self.format_summary(ent),
            }

        captured_generation = record.generation

        try:
            resp = self.client.verify_online(
                activation_token=record.activation_token,
                license_id=payload.license_id,
                device_hash=dev_hash,
                timeout=timeout,
            )
        except LicenseClientError as exc:
            if exc.error_code == "network_unreachable":
                ent = evaluate_local_entitlement(
                    record,
                    payload=payload,
                    now_utc=now,
                    expected_device_hash=dev_hash,
                    public_key_b64=self.public_key_b64,
                    offline_grace=True,
                )
                if ent.state == "active":
                    self.storage.bump_last_seen(
                        now,
                        expected_device_hash=dev_hash,
                        public_key_b64=self.public_key_b64,
                    )
                return {
                    "ok": ent.state == "active",
                    "offline_grace": ent.state == "active",
                    "error_code": exc.error_code,
                    "message": exc.message,
                    "license": self.format_summary(ent),
                }
            ent = evaluate_local_entitlement(
                record,
                payload=payload,
                now_utc=now,
                expected_device_hash=dev_hash,
                public_key_b64=self.public_key_b64,
            )
            return {
                "ok": False,
                "error_code": exc.error_code,
                "message": exc.message,
                "license": self.format_summary(ent),
            }

        try:
            new_envelope = SignedLeaseEnvelope.model_validate(resp["envelope"])
            new_payload = verify_signed_lease(
                new_envelope,
                expected_device_hash=dev_hash,
                public_key_b64=self.public_key_b64,
            )
        except Exception as exc:
            ent = evaluate_local_entitlement(
                record,
                payload=payload,
                now_utc=now,
                expected_device_hash=dev_hash,
                public_key_b64=self.public_key_b64,
            )
            return {
                "ok": False,
                "error_code": "invalid_server_envelope",
                "message": f"Invalid signed refresh lease: {exc}",
                "license": self.format_summary(ent),
            }

        server_issued = parse_utc_iso(new_payload.issued_at)
        clock_aligned = (
            server_issued is not None
            and abs((now - server_issued).total_seconds()) <= _SERVER_CLOCK_ALIGN_TOLERANCE.total_seconds()
        )
        next_record = StoredLicenseRecord(
            license_key=record.license_key,
            activation_token=None if new_payload.status == "deactivated" else record.activation_token,
            envelope=new_envelope,
            last_seen_utc=(server_issued if clock_aligned and server_issued is not None else now).isoformat(),
            generation=captured_generation + 1,
        )
        written, actual_record = self.storage.write_record_cas(
            next_record,
            expected_generation=captured_generation,
            allow_clock_reset=clock_aligned,
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        if not written:
            # Concurrent activation/deactivation superseded this refresh; honor the newer disk record.
            if actual_record is None:
                latest_ent = self.evaluate_local(now_utc=now)
            else:
                latest_ent = evaluate_local_entitlement(
                    actual_record,
                    now_utc=now,
                    expected_device_hash=dev_hash,
                    public_key_b64=self.public_key_b64,
                )
            return {
                "ok": latest_ent.state == "active",
                "stale_refresh_discarded": True,
                "license": self.format_summary(latest_ent),
            }

        assert actual_record is not None
        ent = evaluate_local_entitlement(
            actual_record,
            payload=new_payload,
            now_utc=now,
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        return {
            "ok": ent.state == "active",
            "license": self.format_summary(ent),
        }

    def startup_check(self, *, timeout: float = 4.0) -> dict[str, Any]:
        """Short-timeout startup license refresh; falls back gracefully offline or on corrupt state."""
        dev_hash = self._device_hash_fn()
        record, payload, err = self.storage.read_record(
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        if err == "corrupt_storage" or record is None or payload is None or not record.activation_token:
            return self.get_status_summary()
        result = self.verify_online(timeout=timeout)
        return result["license"]

    def deactivate(self) -> dict[str, Any]:
        """Release this PC's seat on the license server and retain a signed deactivated record locally."""
        dev_hash = self._device_hash_fn()
        record, payload, err = self.storage.read_record(
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        if err == "corrupt_storage" or record is None or payload is None:
            return {
                "ok": False,
                "error_code": "missing_license",
                "message": "No active license record found on this PC.",
                "license": self.get_status_summary(),
            }
        if not record.activation_token:
            return {
                "ok": False,
                "error_code": "already_deactivated",
                "message": "This PC is already deactivated.",
                "license": self.get_status_summary(),
            }

        try:
            resp = self.client.deactivate(
                activation_token=record.activation_token,
                license_id=payload.license_id,
                device_hash=dev_hash,
            )
        except LicenseClientError as exc:
            return {
                "ok": False,
                "error_code": exc.error_code,
                "message": f"Seat release could not be confirmed online: {exc.message}",
                "license": self.get_status_summary(),
            }

        try:
            deact_envelope = SignedLeaseEnvelope.model_validate(resp["envelope"])
            deact_payload = verify_signed_lease(
                deact_envelope,
                expected_device_hash=dev_hash,
                public_key_b64=self.public_key_b64,
            )
            if deact_payload.status != "deactivated":
                raise ValueError(f"Expected deactivated status, got {deact_payload.status}")
        except Exception as exc:
            return {
                "ok": False,
                "error_code": "invalid_server_envelope",
                "message": f"Deactivation response could not be verified: {exc}",
                "license": self.get_status_summary(),
            }

        now = self._now_fn().astimezone(timezone.utc)
        next_record = StoredLicenseRecord(
            license_key=None,
            activation_token=None,
            envelope=deact_envelope,
            last_seen_utc=now.isoformat(),
            generation=record.generation + 1,
        )
        written, persisted = self.storage.write_record_cas(
            next_record,
            expected_generation=record.generation,
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        if not written or persisted is None:
            latest_ent = self.evaluate_local(now_utc=now)
            return {
                "ok": False,
                "stale_deactivation_discarded": True,
                "error_code": "stale_license_update",
                "message": "A newer local license change won this deactivation race; no seat release was claimed.",
                "license": self.format_summary(latest_ent),
            }
        ent = evaluate_local_entitlement(
            persisted,
            payload=deact_payload,
            now_utc=now,
            expected_device_hash=dev_hash,
            public_key_b64=self.public_key_b64,
        )
        return {
            "ok": True,
            "seats_used": resp.get("seats_used", deact_payload.seats_used),
            "license": self.format_summary(ent),
        }


__all__ = [
    "DEFAULT_LICENSE_PUBLIC_KEY_B64",
    "DesktopLicenseService",
    "EntitlementResult",
    "LicenseClient",
    "LicenseClientError",
    "LicenseReason",
    "LicenseState",
    "LicenseStorage",
    "SignedLeaseEnvelope",
    "SignedLeasePayload",
    "StoredLicenseRecord",
    "compute_device_hash",
    "evaluate_local_entitlement",
    "mask_license_key",
    "parse_utc_iso",
    "resolve_license_server_url",
    "resolve_public_key_bytes",
    "seal_bytes_dpapi",
    "unseal_bytes_dpapi",
    "verify_signed_lease",
]
