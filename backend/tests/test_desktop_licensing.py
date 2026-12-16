"""Unit and lifecycle tests for desktop machine fingerprinting, DPAPI sealing, Ed25519 leases, and pre-bootstrap gating."""
from __future__ import annotations

import base64
import json
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.desktop import (
    DesktopApp,
    DesktopConfig,
    DesktopLicenseService,
    DesktopPaths,
    LicenseClient,
    LicenseStorage,
    RuntimeBootstrapService,
    SidecarSupervisor,
    SystemTrayController,
    compute_device_hash,
    evaluate_local_entitlement,
    mask_license_key,
    save_desktop_config,
    verify_signed_lease,
)
from src.desktop.compute_runtime import _BASE_SYNCED_MARKER, compute_base_sync_token
from src.desktop.config import DEFAULT_LICENSE_SERVER_URL
from src.desktop.licensing import (
    LicenseClientError,
    SignedLeaseEnvelope,
    StoredLicenseRecord,
    seal_bytes_dpapi,
    unseal_bytes_dpapi,
)
from src.desktop.models import MODEL_SPECS


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _make_keypair() -> tuple[Ed25519PrivateKey, str]:
    priv = Ed25519PrivateKey.generate()
    pub_b64 = _b64u(priv.public_key().public_bytes_raw())
    return priv, pub_b64


def _sign_envelope(
    priv: Ed25519PrivateKey,
    *,
    device_hash: str,
    status: str = "active",
    plan: str = "monthly",
    issued_at: datetime | None = None,
    lease_delta: timedelta = timedelta(hours=24),
    license_delta: timedelta | None = timedelta(days=30),
    license_id: str = "lic-test-001",
    max_devices: int = 2,
    seats_used: int = 1,
) -> SignedLeaseEnvelope:
    now = (issued_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    payload = {
        "schema_version": 1,
        "license_id": license_id,
        "plan": plan,
        "status": status,
        "masked_key": "••••-9XYZ",
        "customer_email_masked": "u•••@example.com",
        "device_hash": device_hash,
        "max_devices": max_devices,
        "seats_used": seats_used,
        "issued_at": now.isoformat(),
        "lease_expires_at": (now + lease_delta).isoformat(),
        "license_expires_at": (now + license_delta).isoformat() if license_delta is not None else None,
    }
    payload_b64 = _b64u(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = priv.sign(payload_b64.encode("ascii"))
    return SignedLeaseEnvelope(payload_b64=payload_b64, signature_b64=_b64u(sig))


def _make_paths(tmp_path: Path) -> DesktopPaths:
    app_dir = tmp_path / "staged"
    (app_dir / "app" / "backend").mkdir(parents=True, exist_ok=True)
    (app_dir / "app" / "frontend" / "dist").mkdir(parents=True, exist_ok=True)
    (app_dir / "bin").mkdir(parents=True, exist_ok=True)
    (app_dir / "venv" / "Scripts").mkdir(parents=True, exist_ok=True)
    (app_dir / "venv" / "Scripts" / "python.exe").write_text("", encoding="utf-8")
    return DesktopPaths(app_dir=app_dir, user_data_dir=tmp_path / "LocalAppData" / "SecondBrain")


def _populate_models(models_dir: Path) -> None:
    for repo in ("BAAI/bge-m3", "convaiinnovations/laya-multilingual"):
        snap = models_dir / "huggingface" / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / "rev1"
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "config.json").write_text('{"ok": true}', encoding="utf-8")
    bm25 = models_dir / "fastembed" / "models--Qdrant--bm25" / "snapshots" / "rev1"
    bm25.mkdir(parents=True, exist_ok=True)
    (bm25 / "config.json").write_text('{"bm25": true}', encoding="utf-8")
    fr = models_dir / "flashrank" / "ms-marco-MultiBERT-L-12"
    fr.mkdir(parents=True, exist_ok=True)
    (fr / "flashrank-MultiBERT-L-12.onnx").write_bytes(b"onnx")
    ocr = models_dir / "rapidocr"
    ocr.mkdir(parents=True, exist_ok=True)
    (ocr / "det.onnx").write_bytes(b"det")
    dl_layout = models_dir / "docling" / "models" / "docling-project--docling-layout-heron"
    dl_tf = models_dir / "docling" / "models" / "docling-project--docling-models"
    dl_layout.mkdir(parents=True, exist_ok=True)
    dl_tf.mkdir(parents=True, exist_ok=True)
    (dl_layout / "layout.safetensors").write_bytes(b"layout")
    (dl_tf / "tableformer.safetensors").write_bytes(b"tf")
    manifest = {
        "schema_version": 1,
        "models_ready": True,
        "models": {spec.key: {"cached": True} for spec in MODEL_SPECS},
    }
    (models_dir / "models_ready.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_python_verifies_worker_interoperability_vector():
    fixture_path = (
        Path(__file__).resolve().parents[2]
        / "license-server"
        / "test"
        / "fixtures"
        / "interoperability-vector.json"
    )
    vector = json.loads(fixture_path.read_text(encoding="utf-8"))
    payload = verify_signed_lease(
        vector["envelope"],
        expected_device_hash=vector["expected_device_hash"],
        public_key_b64=vector["public_key_b64"],
    )
    assert payload.schema_version == 1
    assert payload.status == "active"
    assert payload.plan == "monthly"


def test_device_hash_masking_and_real_dpapi_roundtrip(tmp_path: Path):
    h1 = compute_device_hash()
    h2 = compute_device_hash()
    assert len(h1) == 64
    assert h1 == h2

    assert mask_license_key("SB-ABCD-EFGH-JKLM-9XYZ") == "••••-9XYZ"
    assert mask_license_key("short_token") == "••••en"

    raw = b'{"secret":"SB-ABCD-EFGH-JKLM-9XYZ"}'
    sealed = seal_bytes_dpapi(raw)
    assert sealed != raw
    if sys.platform == "win32":
        assert b"SB-ABCD" not in sealed
    assert unseal_bytes_dpapi(sealed) == raw

    # Uninstall target safety preserves license.bin on app upgrade / non-purge uninstall
    paths = _make_paths(tmp_path)
    paths.config_dir.mkdir(parents=True, exist_ok=True)
    paths.license_file_path.write_bytes(sealed)
    keep_targets = paths.iter_uninstall_targets(include_models=True, include_user_data=False)
    assert paths.config_dir not in keep_targets
    assert paths.license_file_path not in keep_targets
    purge_targets = paths.iter_uninstall_targets(include_models=True, include_user_data=True)
    assert paths.config_dir in purge_targets


def test_ed25519_forged_signature_device_mismatch_and_corrupt_storage(tmp_path: Path):
    priv, pub_b64 = _make_keypair()
    dev_hash = "1" * 64
    env = _sign_envelope(priv, device_hash=dev_hash)

    # Valid signature passes
    verified = verify_signed_lease(env, expected_device_hash=dev_hash, public_key_b64=pub_b64)
    assert verified.license_id == "lic-test-001"

    # Forged signature fails
    bad_sig = SignedLeaseEnvelope(payload_b64=env.payload_b64, signature_b64=_b64u(b"x" * 64))
    with pytest.raises(ValueError, match="signature"):
        verify_signed_lease(bad_sig, expected_device_hash=dev_hash, public_key_b64=pub_b64)

    # Device hash mismatch fails
    with pytest.raises(ValueError, match="device_hash"):
        verify_signed_lease(env, expected_device_hash="2" * 64, public_key_b64=pub_b64)

    # Corrupt license.bin transitions completed setup cleanly to read_only(corrupt_storage)
    paths = _make_paths(tmp_path)
    paths.config_dir.mkdir(parents=True, exist_ok=True)
    paths.license_file_path.write_bytes(b"truncated-not-dpapi")

    svc = DesktopLicenseService(paths=paths, public_key_b64=pub_b64, device_hash_fn=lambda: dev_hash)
    summary = svc.get_status_summary()
    assert summary["state"] == "read_only"
    assert summary["reason"] == "corrupt_storage"
    assert summary["can_write"] is False


def test_manual_pilot_does_not_advertise_checkout_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    paths = _make_paths(tmp_path)
    monkeypatch.delenv("SECOND_BRAIN_PURCHASE_URL", raising=False)
    svc = DesktopLicenseService(paths=paths, config=DesktopConfig(license_server_url=DEFAULT_LICENSE_SERVER_URL))

    assert svc._purchase_url() == ""
    assert svc.get_status_summary()["purchase_url"] == ""


def test_purchase_override_does_not_bypass_manual_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    paths = _make_paths(tmp_path)
    monkeypatch.setenv("SECOND_BRAIN_LICENSE_ISSUANCE_MODE", "manual")
    monkeypatch.setenv("SECOND_BRAIN_PURCHASE_URL", "https://checkout.example.test")
    svc = DesktopLicenseService(paths=paths)

    assert svc._purchase_url() == ""


def test_explicit_checkout_override_remains_available_for_automated_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    paths = _make_paths(tmp_path)
    monkeypatch.setenv("SECOND_BRAIN_LICENSE_ISSUANCE_MODE", "automated")
    monkeypatch.setenv("SECOND_BRAIN_PURCHASE_URL", "https://checkout.example.test")
    svc = DesktopLicenseService(paths=paths)

    assert svc._purchase_url() == "https://checkout.example.test"


def test_clock_rollback_offline_grace_lease_expiry_and_server_time_recovery(tmp_path: Path):
    priv, pub_b64 = _make_keypair()
    dev_hash = "a" * 64
    paths = _make_paths(tmp_path)
    t0 = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
    clock_box = {"now": t0}

    client = MagicMock(spec=LicenseClient)
    env0 = _sign_envelope(priv, device_hash=dev_hash, issued_at=t0)
    client.activate.return_value = {
        "ok": True,
        "activation_token": "tok-1",
        "envelope": env0.model_dump(),
    }

    svc = DesktopLicenseService(
        paths=paths,
        client=client,
        public_key_b64=pub_b64,
        device_hash_fn=lambda: dev_hash,
        now_fn=lambda: clock_box["now"],
    )
    act_res = svc.activate("SB-TEST-1111-2222-3333")
    assert act_res["ok"] is True
    assert act_res["license"]["state"] == "active"

    # 1. Offline 12 hours later -> offline_grace remains active without touching disk
    client.verify_online.side_effect = LicenseClientError("network_unreachable", "offline")
    clock_box["now"] = t0 + timedelta(hours=12)
    off_res = svc.verify_online()
    assert off_res["ok"] is True
    assert off_res["license"]["state"] == "active"
    assert off_res["license"]["reason"] == "offline_grace"

    # 2. Lease expires at 25 hours with unchanged file on disk -> read_only(lease_expired)
    clock_box["now"] = t0 + timedelta(hours=25)
    exp_summary = svc.get_status_summary()
    assert exp_summary["state"] == "read_only"
    assert exp_summary["reason"] == "lease_expired"
    assert exp_summary["can_write"] is False

    # 3. Roll system clock backward by 10 minutes before last_seen_utc -> clock_tampered
    clock_box["now"] = t0 + timedelta(hours=12) - timedelta(minutes=10)
    tamper_summary = svc.get_status_summary()
    assert tamper_summary["state"] == "read_only"
    assert tamper_summary["reason"] == "clock_tampered"
    assert tamper_summary["can_write"] is False

    # 4. Online refresh returning stale server issued_at (mismatched from now) must NOT clear clock_tampered
    # Wait: if server issued_at IS aligned with current real clock (t0 + 26h), recovery succeeds;
    # if local clock is still rolled back vs server issued_at, clock_tampered persists!
    real_now = t0 + timedelta(hours=26)
    fresh_env = _sign_envelope(priv, device_hash=dev_hash, issued_at=real_now)
    client.verify_online.side_effect = None
    client.verify_online.return_value = {"ok": True, "envelope": fresh_env.model_dump()}

    bad_clock_refresh = svc.verify_online()
    assert bad_clock_refresh["ok"] is False
    assert bad_clock_refresh["license"]["reason"] == "clock_tampered"

    # Once user fixes OS clock to match server time -> authenticated online refresh resolves rollback cleanly
    clock_box["now"] = real_now
    recovered = svc.verify_online()
    assert recovered["ok"] is True
    assert recovered["license"]["state"] == "active"
    assert recovered["license"]["reason"] == "ok"


def test_generation_cas_prevents_stale_refresh_from_overwriting_deactivation(tmp_path: Path):
    priv, pub_b64 = _make_keypair()
    dev_hash = "b" * 64
    paths = _make_paths(tmp_path)
    t0 = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)

    refresh_entered = threading.Event()
    release_refresh = threading.Event()

    class RacingClient(LicenseClient):
        def __init__(self) -> None:
            super().__init__("https://license.test")

        def activate(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "ok": True,
                "activation_token": "tok-live",
                "envelope": _sign_envelope(priv, device_hash=dev_hash, issued_at=t0).model_dump(),
            }

        def verify_online(self, **_kwargs: Any) -> dict[str, Any]:
            refresh_entered.set()
            release_refresh.wait(timeout=5.0)
            return {
                "ok": True,
                "envelope": _sign_envelope(priv, device_hash=dev_hash, issued_at=t0, status="active").model_dump(),
            }

        def deactivate(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "ok": True,
                "seats_used": 0,
                "envelope": _sign_envelope(priv, device_hash=dev_hash, issued_at=t0, status="deactivated", seats_used=0).model_dump(),
            }

    svc = DesktopLicenseService(
        paths=paths,
        client=RacingClient(),
        public_key_b64=pub_b64,
        device_hash_fn=lambda: dev_hash,
        now_fn=lambda: t0,
    )
    assert svc.activate("SB-RACE-1111-2222-3333")["ok"] is True

    refresh_result: list[dict[str, Any]] = []
    t = threading.Thread(target=lambda: refresh_result.append(svc.verify_online()), daemon=True)
    t.start()
    assert refresh_entered.wait(timeout=3.0)

    # Concurrent deactivate wins while verify_online is in flight
    deact_res = svc.deactivate()
    assert deact_res["ok"] is True
    assert deact_res["license"]["state"] == "read_only"
    assert deact_res["license"]["reason"] == "deactivated"

    release_refresh.set()
    t.join(timeout=3.0)
    assert refresh_result[0].get("stale_refresh_discarded") is True
    assert svc.get_status_summary()["state"] == "read_only"
    assert svc.get_status_summary()["reason"] == "deactivated"


def test_activation_discards_stale_remote_result_after_newer_local_record(tmp_path: Path):
    priv, pub_b64 = _make_keypair()
    dev_hash = "e" * 64
    paths = _make_paths(tmp_path)
    t0 = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
    client = MagicMock(spec=LicenseClient)
    old_env = _sign_envelope(priv, device_hash=dev_hash, issued_at=t0, license_id="old")
    remote_env = _sign_envelope(priv, device_hash=dev_hash, issued_at=t0, license_id="remote")
    newer_env = _sign_envelope(priv, device_hash=dev_hash, issued_at=t0, license_id="newer")

    svc = DesktopLicenseService(
        paths=paths,
        client=client,
        public_key_b64=pub_b64,
        device_hash_fn=lambda: dev_hash,
        now_fn=lambda: t0,
    )
    svc.storage.write_record_cas(
        StoredLicenseRecord(
            license_key="SB-OLD-1111-2222-3333",
            activation_token="old-token",
            envelope=old_env,
            last_seen_utc=t0.isoformat(),
        ),
        expected_generation=0,
        expected_device_hash=dev_hash,
        public_key_b64=pub_b64,
    )

    def activate_then_newer(**_kwargs: Any) -> dict[str, Any]:
        svc.storage.write_record_cas(
            StoredLicenseRecord(
                license_key="SB-NEWER-1111-2222-3333",
                activation_token="newer-token",
                envelope=newer_env,
                last_seen_utc=t0.isoformat(),
            ),
            expected_generation=1,
            expected_device_hash=dev_hash,
            public_key_b64=pub_b64,
        )
        return {"activation_token": "remote-token", "envelope": remote_env.model_dump()}

    client.activate.side_effect = activate_then_newer
    result = svc.activate("SB-REMOTE-1111-2222-3333")
    assert result["stale_activation_discarded"] is True
    assert result["license"]["masked_key"] == "••••-9XYZ"
    current, payload, err = svc.storage.read_record(
        expected_device_hash=dev_hash,
        public_key_b64=pub_b64,
    )
    assert err is None
    assert current is not None and current.activation_token == "newer-token"
    assert payload is not None and payload.license_id == "newer"


def test_stale_deactivation_does_not_claim_seat_release(tmp_path: Path):
    priv, pub_b64 = _make_keypair()
    dev_hash = "f" * 64
    paths = _make_paths(tmp_path)
    t0 = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
    active_env = _sign_envelope(priv, device_hash=dev_hash, issued_at=t0, license_id="active")
    newer_env = _sign_envelope(priv, device_hash=dev_hash, issued_at=t0, license_id="newer", status="active")
    client = MagicMock(spec=LicenseClient)
    client.deactivate.return_value = {
        "seats_used": 0,
        "envelope": _sign_envelope(priv, device_hash=dev_hash, issued_at=t0, license_id="active", status="deactivated", seats_used=0).model_dump(),
    }
    svc = DesktopLicenseService(
        paths=paths,
        client=client,
        public_key_b64=pub_b64,
        device_hash_fn=lambda: dev_hash,
        now_fn=lambda: t0,
    )
    svc.storage.write_record_cas(
        StoredLicenseRecord(
            license_key="SB-ACTIVE-1111-2222-3333",
            activation_token="active-token",
            envelope=active_env,
            last_seen_utc=t0.isoformat(),
        ),
        expected_generation=0,
        expected_device_hash=dev_hash,
        public_key_b64=pub_b64,
    )
    original_read = svc.storage.read_record
    read_count = {"value": 0}

    def read_then_newer(*args: Any, **kwargs: Any):
        result = original_read(*args, **kwargs)
        read_count["value"] += 1
        if read_count["value"] == 1:
            svc.storage.write_record_cas(
                StoredLicenseRecord(
                    license_key="SB-NEWER-1111-2222-3333",
                    activation_token="newer-token",
                    envelope=newer_env,
                    last_seen_utc=t0.isoformat(),
                ),
                expected_generation=1,
                expected_device_hash=dev_hash,
                public_key_b64=pub_b64,
            )
        return result

    with patch.object(svc.storage, "read_record", side_effect=read_then_newer):
        result = svc.deactivate()
    assert result["stale_deactivation_discarded"] is True
    assert result["ok"] is False
    current, payload, err = original_read(
        expected_device_hash=dev_hash,
        public_key_b64=pub_b64,
    )
    assert err is None
    assert current is not None and current.activation_token == "newer-token"
    assert payload is not None and payload.license_id == "newer"


def test_failed_network_deactivation_does_not_claim_seat_release(tmp_path: Path):
    priv, pub_b64 = _make_keypair()
    dev_hash = "c" * 64
    paths = _make_paths(tmp_path)
    t0 = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)

    client = MagicMock(spec=LicenseClient)
    client.activate.return_value = {
        "ok": True,
        "activation_token": "tok-1",
        "envelope": _sign_envelope(priv, device_hash=dev_hash, issued_at=t0).model_dump(),
    }
    client.deactivate.side_effect = LicenseClientError("network_unreachable", "timeout")

    svc = DesktopLicenseService(
        paths=paths,
        client=client,
        public_key_b64=pub_b64,
        device_hash_fn=lambda: dev_hash,
        now_fn=lambda: t0,
    )
    svc.activate("SB-OFFL-1111-2222-3333")
    res = svc.deactivate()
    assert res["ok"] is False
    assert res["error_code"] == "network_unreachable"
    assert svc.get_status_summary()["state"] == "active"


def test_pre_bootstrap_gates_block_unlicensed_setup_repair_import_and_switch_while_warm_launch_allows_readonly(
    tmp_path: Path,
):
    priv, pub_b64 = _make_keypair()
    dev_hash = "d" * 64
    paths = _make_paths(tmp_path)
    cfg = DesktopConfig(models_ready=False, compute_profile="cpu")
    save_desktop_config(cfg, paths)

    sup = MagicMock(spec=SidecarSupervisor)
    sup.api_url = "http://127.0.0.1:18444"
    sup.qdrant_url = "http://127.0.0.1:16444"
    sup.api_port = 18444
    sup.is_backend_running = False
    sup.is_qdrant_running = False

    bootstrap = MagicMock(spec=RuntimeBootstrapService)
    bootstrap.config = cfg
    bootstrap.inspect_models_status.return_value = {"models_ready": False, "models": []}

    lic_svc = DesktopLicenseService(
        paths=paths,
        config=cfg,
        public_key_b64=pub_b64,
        device_hash_fn=lambda: dev_hash,
    )

    app = DesktopApp(
        paths=paths,
        config=cfg,
        supervisor=sup,
        bootstrap=bootstrap,
        license_service=lic_svc,
    )

    # 1. Clean unlicensed install blocks start_setup, pick_models_folder, and switch_compute_profile
    res_setup = app.bridge_api.start_setup("cpu")
    assert res_setup["ok"] is False
    assert res_setup["error_category"] == "license_required"

    res_pick = app.bridge_api.pick_models_folder()
    assert res_pick["ok"] is False
    assert res_pick["error_category"] == "license_required"

    res_switch = app.bridge_api.switch_compute_profile("cuda")
    assert res_switch["ok"] is False
    assert res_switch["error_category"] == "license_required"

    # 2. Model repair (config says models_ready=True, but model cache was deleted) also blocks until licensed
    cfg.models_ready = True
    assert app.needs_bootstrap() is True
    assert app.bridge_api.start_setup("cpu")["error_category"] == "license_required"

    # 3. Completed setup with models ready + revoked/deactivated license opens workspace in Read-Only Mode!
    _populate_models(paths.models_dir)
    save_desktop_config(cfg, paths)
    bootstrap.inspect_models_status.return_value = {"models_ready": True, "models": []}
    t0 = datetime.now(timezone.utc)
    revoked_env = _sign_envelope(priv, device_hash=dev_hash, issued_at=t0, status="revoked")
    lic_svc.storage.write_record_cas(
        StoredLicenseRecord(
            license_key=None,
            activation_token="tok-rev",
            envelope=revoked_env,
            last_seen_utc=t0.isoformat(),
        ),
        expected_device_hash=dev_hash,
        public_key_b64=pub_b64,
    )
    mock_client = MagicMock(spec=LicenseClient)
    mock_client.verify_online.return_value = {"ok": True, "envelope": revoked_env.model_dump()}
    lic_svc._client = mock_client

    launched_urls: list[str] = []
    app_warm = DesktopApp(
        paths=paths,
        config=cfg,
        supervisor=sup,
        bootstrap=bootstrap,
        license_service=lic_svc,
        edge_launcher=lambda u, _d: (launched_urls.append(u), app_warm.request_quit()),
        tray_controller=SystemTrayController(paths=paths, config=cfg, pystray_module=MagicMock()),
        mutex=MagicMock(acquire=MagicMock(return_value=True)),
        webview_module=None,
    )
    with patch("src.desktop.webview_host.resolve_webview", return_value=None):
        assert app_warm.run() == 0
    sup.start.assert_called_once()
    mock_client.verify_online.assert_called_once()
    assert mock_client.verify_online.call_args.kwargs["timeout"] == 4.0
    mock_client.start_trial.assert_not_called()
    assert len(launched_urls) == 1


def test_cuda_base_synced_marker_resyncs_when_lockfile_changes(tmp_path: Path):
    paths = _make_paths(tmp_path)
    (paths.backend_dir / "uv.lock").write_text("lock-v1", encoding="utf-8")
    paths.cuda_venv_python.parent.mkdir(parents=True, exist_ok=True)
    paths.cuda_venv_python.write_text("", encoding="utf-8")

    # Simulate pre-upgrade .base_synced="ok\n"
    (paths.cuda_venv_dir / _BASE_SYNCED_MARKER).write_text("ok\n", encoding="utf-8")

    sync_calls: list[list[str]] = []

    def fake_stream(cmd: list[str], _cwd: Any, _env: Any, _on_line: Any) -> int:
        sync_calls.append(cmd)
        return 0

    boot = RuntimeBootstrapService(paths=paths, stream_runner=fake_stream)
    res = boot.ensure_compute_runtime("cuda", is_backend_running=lambda: False)
    assert res.ok is True
    assert any(len(c) >= 2 and c[1] == "sync" for c in sync_calls)
    assert (paths.cuda_venv_dir / _BASE_SYNCED_MARKER).read_text(encoding="utf-8") == compute_base_sync_token(
        paths.backend_dir
    )

    # Subsequent run with matching lockfile skips sync cleanly
    sync_calls.clear()
    res2 = boot.ensure_compute_runtime("cuda", is_backend_running=lambda: False)
    assert res2.ok is True
    assert not any(len(c) >= 2 and c[1] == "sync" for c in sync_calls)
