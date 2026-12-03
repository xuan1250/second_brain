"""Integration tests for FastAPI loopback session auth, Read-Only enforcement, and lease heartbeat."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import urllib.parse
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import openpyxl
import pytest
from asgi_lifespan import LifespanManager
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from httpx import ASGITransport, AsyncClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.api.desktop_auth import (
    DESKTOP_SESSION_COOKIE,
    DESKTOP_TOKEN_HEADER,
    mint_desktop_auth_code,
)
from src.api.main import create_app
from src.config import get_settings
from src.desktop.config import DesktopConfig, DesktopPaths
from src.desktop.licensing import (
    DesktopLicenseService,
    LicenseClientError,
    SignedLeaseEnvelope,
    SignedLeasePayload,
    StoredLicenseRecord,
)
from src.ingestion.indexer import (
    DeterministicBM25Encoder,
    DeterministicStubEmbedder,
    set_embedder,
    set_sparse_encoder,
)
from src.rag.graph import close_checkpointer
from src.rag.llm import clear_ui_credentials, set_chat_model
from src.rag.reranker import set_reranker
from src.rag.retriever import set_active_qdrant_client
from src.services.license_guard import LicenseGuardService

STUB_DIM = 32


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _make_ephemeral_keypair() -> tuple[Ed25519PrivateKey, str]:
    priv = Ed25519PrivateKey.generate()
    raw_pub = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return priv, _b64url_encode(raw_pub)


def _sign_envelope(
    priv: Ed25519PrivateKey,
    *,
    device_hash: str,
    now_utc: datetime,
    lease_delta: timedelta = timedelta(hours=24),
    license_delta: timedelta | None = timedelta(days=365),
    plan: str = "yearly",
    status: str = "active",
    license_id: str = "lic_api_01",
    masked_key: str = "••••-9999",
    max_devices: int = 2,
    seats_used: int = 1,
) -> SignedLeaseEnvelope:
    payload = SignedLeasePayload(
        schema_version=1,
        license_id=license_id,
        plan=plan,
        status=status,
        masked_key=masked_key,
        customer_email_masked="a•••@example.com",
        device_hash=device_hash,
        max_devices=max_devices,
        seats_used=seats_used,
        issued_at=now_utc.isoformat(),
        lease_expires_at=(now_utc + lease_delta).isoformat(),
        license_expires_at=(now_utc + license_delta).isoformat() if license_delta else None,
        nonce="api-test-nonce",
    )
    payload_bytes = json.dumps(payload.model_dump(), separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig_bytes = priv.sign(payload_b64.encode("ascii"))
    return SignedLeaseEnvelope(
        payload_b64=payload_b64,
        signature_b64=_b64url_encode(sig_bytes),
    )


def _sample_xlsx_bytes(tmp_path: Path, name: str = "sample.xlsx") -> bytes:
    path = tmp_path / name
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Metrics"
    ws.append(["Metric", "Value"])
    ws.append(["Revenue", "$100M"])
    wb.save(path)
    return path.read_bytes()


class _MutableClock:
    def __init__(self, current: datetime) -> None:
        self.current = current

    def __call__(self) -> datetime:
        return self.current


class _FakeOnlineLicenseClient:
    def __init__(self, priv: Ed25519PrivateKey, dev_hash: str, clock: _MutableClock) -> None:
        self.priv = priv
        self.dev_hash = dev_hash
        self.clock = clock
        self.offline: bool = False
        self.activate_calls: list[str] = []
        self.verify_calls: int = 0
        self.deactivate_calls: int = 0

    def activate(self, *, license_key: str, device_hash: str, **_kwargs: Any) -> dict[str, Any]:
        self.activate_calls.append(license_key)
        env = _sign_envelope(
            self.priv,
            device_hash=device_hash,
            now_utc=self.clock(),
            plan="perpetual",
            license_delta=None,
            masked_key="••••-LIVE",
        )
        return {"activation_token": "tok-live-1", "envelope": env.model_dump()}

    def start_trial(self, *, device_hash: str, **_kwargs: Any) -> dict[str, Any]:
        env = _sign_envelope(
            self.priv,
            device_hash=device_hash,
            now_utc=self.clock(),
            plan="trial",
            license_delta=timedelta(days=14),
            masked_key="••••-TRIAL",
            max_devices=1,
            seats_used=1,
        )
        return {"activation_token": "tok-trial-1", "envelope": env.model_dump()}

    def verify_online(self, **_kwargs: Any) -> dict[str, Any]:
        if self.offline:
            raise LicenseClientError("network_unreachable", "Simulated offline mode")
        self.verify_calls += 1
        env = _sign_envelope(
            self.priv,
            device_hash=self.dev_hash,
            now_utc=self.clock(),
            plan="yearly",
            masked_key="••••-REF1",
        )
        return {"envelope": env.model_dump()}

    def deactivate(self, **_kwargs: Any) -> dict[str, Any]:
        self.deactivate_calls += 1
        env = _sign_envelope(
            self.priv,
            device_hash=self.dev_hash,
            now_utc=self.clock(),
            status="deactivated",
            seats_used=0,
            masked_key="••••-9999",
        )
        return {"seats_used": 0, "envelope": env.model_dump()}


@asynccontextmanager
async def _spawn_test_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    enforced: bool = False,
    desktop_token: str | None = None,
    guard_factory: Any | None = None,
):
    desktop_home = tmp_path / "desktop_home"
    data_dir = tmp_path / "data"
    db_dir = data_dir / "db"
    dist_dir = tmp_path / "frontend_dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<html><body>SPA</body></html>", encoding="utf-8")

    monkeypatch.setenv("SECOND_BRAIN_DESKTOP_HOME", str(desktop_home))
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("DB_DIR", str(db_dir))
    monkeypatch.setenv("FRONTEND_DIST_DIR", str(dist_dir))
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    monkeypatch.setenv("INGESTION_USE_PROCESS_POOL", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("INGESTION_ENABLE_LLM_CLASSIFICATION_FALLBACK", "false")

    if enforced:
        monkeypatch.setenv("SECOND_BRAIN_LICENSE_ENFORCED", "true")
    else:
        monkeypatch.delenv("SECOND_BRAIN_LICENSE_ENFORCED", raising=False)

    if desktop_token:
        monkeypatch.setenv("SECOND_BRAIN_DESKTOP_TOKEN", desktop_token)
    else:
        monkeypatch.delenv("SECOND_BRAIN_DESKTOP_TOKEN", raising=False)

    get_settings.cache_clear()
    set_embedder(DeterministicStubEmbedder(dimensions=STUB_DIM))
    set_sparse_encoder(DeterministicBM25Encoder())
    set_chat_model(GenericFakeChatModel(messages=iter([AIMessage(content="Test answer")])))
    set_reranker(None)
    set_active_qdrant_client(None)

    app = create_app()
    guard = guard_factory(desktop_home, data_dir) if guard_factory is not None else None
    if guard is not None:
        app.state.license_guard = guard

    try:
        async with LifespanManager(app, startup_timeout=30.0, shutdown_timeout=15.0) as manager:
            transport = ASGITransport(app=manager.app)
            async with AsyncClient(transport=transport, base_url="http://127.0.0.1:18432") as client:
                yield app, client, data_dir, desktop_home
    finally:
        clear_ui_credentials()
        set_chat_model(None)
        set_embedder(None)
        set_sparse_encoder(None)
        set_reranker(None)
        set_active_qdrant_client(None)
        await close_checkpointer()
        get_settings.cache_clear()


async def test_unrestricted_docker_default_mode_disables_license_and_loopback_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    async with _spawn_test_app(tmp_path, monkeypatch, enforced=False, desktop_token=None) as (_app, client, _data, _home):
        lic_resp = await client.get("/api/v1/system/license")
        assert lic_resp.status_code == 200
        body = lic_resp.json()
        assert body["enforced"] is False
        assert body["state"] == "unrestricted"
        assert body["status"] == "unrestricted"
        assert body["reason"] == "not_enforced"
        assert body["can_write"] is True

        # Uploads succeed without any auth token or license when enforcement is off
        xlsx = _sample_xlsx_bytes(tmp_path)
        up = await client.post(
            "/api/v1/documents/upload?approval_mode=auto_all",
            files={"file": ("unrestricted.xlsx", xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        )
        assert up.status_code == 202


async def test_loopback_auth_cookie_exchange_single_use_raw_fetch_and_header_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    token = "desktop-secret-token-for-unit-test"
    async with _spawn_test_app(
        tmp_path,
        monkeypatch,
        enforced=False,
        desktop_token=token,
    ) as (app, client, _data, _home):
        # Health endpoint and SPA root are exempted
        health = await client.get("/api/v1/system/health")
        assert health.status_code == 200
        root = await client.get("/")
        assert root.status_code == 200

        # Unauthenticated API calls return 401
        docs_unauth = await client.get("/api/v1/documents")
        assert docs_unauth.status_code == 401
        assert docs_unauth.json()["detail"]["code"] == "desktop_auth_required"

        # Invalid/expired code rejected with 401
        expired_code = mint_desktop_auth_code(token, now_ts=1000)
        bad_exchange = await client.get(
            f"/api/v1/system/desktop-auth?code={urllib.parse.quote(expired_code, safe='')}",
            follow_redirects=False,
        )
        assert bad_exchange.status_code == 401

        # Valid code sets HttpOnly Strict cookie and redirects to `/`
        valid_code = mint_desktop_auth_code(token)
        exchange_url = f"/api/v1/system/desktop-auth?code={urllib.parse.quote(valid_code, safe='')}"
        good_exchange = await client.get(exchange_url, follow_redirects=False)
        assert good_exchange.status_code == 302
        assert good_exchange.headers["location"] == "/"
        set_cookie_hdr = good_exchange.headers.get("set-cookie", "").lower()
        assert f"{DESKTOP_SESSION_COOKIE}=" in set_cookie_hdr
        assert "httponly" in set_cookie_hdr
        assert "samesite=strict" in set_cookie_hdr

        # Replaying the same single-use code fails with 401
        replay = await client.get(exchange_url, follow_redirects=False)
        assert replay.status_code == 401

        # Authenticated session cookie now accesses API + uploads + `/raw` file streaming without custom headers
        assert (await client.get("/api/v1/documents")).status_code == 200
        xlsx = _sample_xlsx_bytes(tmp_path)
        up = await client.post(
            "/api/v1/documents/upload?approval_mode=auto_all",
            files={"file": ("cookie_doc.xlsx", xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        )
        assert up.status_code == 202
        doc_id = up.json()["id"]

        raw_resp = await client.get(f"/api/v1/documents/{doc_id}/raw")
        assert raw_resp.status_code == 200
        assert len(raw_resp.content) > 0

        # Range request (as used by pdfjs-dist streaming viewer) succeeds with session cookie
        range_resp = await client.get(
            f"/api/v1/documents/{doc_id}/raw",
            headers={"Range": "bytes=0-15"},
        )
        assert range_resp.status_code in (200, 206)
        assert len(range_resp.content) > 0

        # Minting a fresh auth code renews cookie session cleanly (simulating sidecar restart navigation)
        renewed_code = mint_desktop_auth_code(token)
        renewed = await client.get(
            f"/api/v1/system/desktop-auth?code={urllib.parse.quote(renewed_code, safe='')}",
            follow_redirects=False,
        )
        assert renewed.status_code == 302
        assert (await client.get("/api/v1/documents")).status_code == 200

        # Background task cleanup check
        bg_tasks = getattr(app.state, "background_tasks", set())
        if bg_tasks:
            await asyncio.gather(*list(bg_tasks), return_exceptions=True)

        # Fresh client without cookies authenticates via X-Desktop-Token header
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1:18432") as header_client:
            unauth = await header_client.post("/api/v1/system/memory/reclaim")
            assert unauth.status_code == 401

            authed = await header_client.post(
                "/api/v1/system/memory/reclaim",
                headers={DESKTOP_TOKEN_HEADER: token},
            )
            assert authed.status_code == 200


async def test_readonly_mode_blocks_all_write_surfaces_and_allows_reads_and_profile_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    priv, pub_b64 = _make_ephemeral_keypair()
    dev_hash = "device-hash-readonly-test"
    clock = _MutableClock(datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc))
    fake_online = _FakeOnlineLicenseClient(priv, dev_hash, clock)

    def _build_guard(desktop_home: Path, data_dir: Path) -> LicenseGuardService:
        paths = DesktopPaths(user_data_dir=desktop_home, data_dir_override=data_dir)
        lic_svc = DesktopLicenseService(
            paths=paths,
            config=DesktopConfig(),
            client=fake_online,  # type: ignore[arg-type]
            public_key_b64=pub_b64,
            device_hash_fn=lambda: dev_hash,
            now_fn=clock,
        )
        # Seed an active license initially outside the <2h proactive refresh window so we can
        # ingest a document cleanly, then advance clock past 12h while offline without touching disk.
        env = _sign_envelope(
            priv,
            device_hash=dev_hash,
            now_utc=clock(),
            lease_delta=timedelta(hours=12),
            license_delta=timedelta(days=10),
        )
        lic_svc.storage.write_record_cas(
            StoredLicenseRecord(
                license_key="SB-TEST-READONLY-KEY",
                activation_token="tok-seed-1",
                envelope=env,
                last_seen_utc=clock().isoformat(),
            ),
            expected_device_hash=dev_hash,
            public_key_b64=pub_b64,
        )
        return LicenseGuardService(
            paths=paths,
            desktop_service=lic_svc,
            enforced=True,
        )

    async with _spawn_test_app(
        tmp_path,
        monkeypatch,
        enforced=True,
        guard_factory=_build_guard,
    ) as (app, client, _data, _home):
        # 1. Upload & process a document while license is active
        xlsx = _sample_xlsx_bytes(tmp_path)
        up_ok = await client.post(
            "/api/v1/documents/upload?approval_mode=review_all",
            files={"file": ("corpus.xlsx", xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        )
        assert up_ok.status_code == 202
        doc_id = up_ok.json()["id"]

        bg_tasks = getattr(app.state, "background_tasks", set())
        if bg_tasks:
            await asyncio.gather(*list(bg_tasks), return_exceptions=True)

        # 2. Simulate offline state and advance clock past lease_expires_at WITHOUT touching license.bin on disk
        fake_online.offline = True
        clock.current = clock.current + timedelta(hours=13)

        status_resp = await client.get("/api/v1/system/license")
        assert status_resp.status_code == 200
        status_json = status_resp.json()
        assert status_json["enforced"] is True
        assert status_json["state"] == "read_only"
        assert status_json["reason"] == "lease_expired"
        assert status_json["can_write"] is False

        # 3. Verify all 8 guarded write/compute endpoints fail immediately with HTTP 402
        guarded_factories = [
            lambda: client.post(
                "/api/v1/documents/upload",
                files={"file": ("blocked.xlsx", xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
            ),
            lambda: client.post(f"/api/v1/documents/{doc_id}/retry"),
            lambda: client.post(f"/api/v1/documents/{doc_id}/approve-classification", json={}),
            lambda: client.post("/api/v1/documents/approve-batch", json={"doc_ids": [doc_id]}),
            lambda: client.post("/api/v1/chat/completions", json={"message": "Should be blocked"}),
            lambda: client.post("/api/v1/system/reindex"),
            lambda: client.post("/api/v1/system/ingestion/resume"),
            lambda: client.post(
                "/api/v1/system/compute-profile",
                json={"profile": "cpu", "reindex_sparse": True},
            ),
            lambda: client.patch(
                "/api/v1/domains/engineering",
                json={"re_index": True},
            ),
            lambda: client.delete("/api/v1/domains/custom_missing?re_index=true"),
        ]
        for make_req in guarded_factories:
            resp = await make_req()
            assert resp.status_code == 402
            detail = resp.json()["detail"]
            assert detail["code"] == "license_required"
            assert detail["reason"] == "lease_expired"

        # 4. Verify Read-Only permitted routes keep working
        assert (await client.get("/api/v1/documents")).status_code == 200
        assert (await client.get(f"/api/v1/documents/{doc_id}")).status_code == 200
        assert (await client.get(f"/api/v1/documents/{doc_id}/raw")).status_code == 200
        assert (await client.get("/api/v1/chat/threads")).status_code == 200
        assert (await client.get("/api/v1/domains")).status_code == 200
        assert (await client.get("/api/v1/settings")).status_code == 200
        assert (
            await client.patch(
                "/api/v1/settings",
                json={"default_upload_mode": "fast"},
            )
        ).status_code == 200
        assert (
            await client.patch(
                f"/api/v1/documents/{doc_id}/metadata",
                json={"jurisdiction": "vn"},
            )
        ).status_code == 200
        assert (await client.post("/api/v1/system/ingestion/pause")).status_code == 200
        assert (
            await client.post(
                "/api/v1/system/compute-profile",
                json={"profile": "cpu", "reindex_sparse": False},
            )
        ).status_code == 200

        # 5. Live activation recovers writes immediately without restarting FastAPI
        fake_online.offline = False
        act_resp = await client.post(
            "/api/v1/system/license/activate",
            json={"license_key": "SB-LIVE-RECOVERY-KEY"},
        )
        assert act_resp.status_code == 200
        act_json = act_resp.json()
        assert act_json["ok"] is True
        assert act_json["license"]["can_write"] is True
        assert act_json["license"]["masked_key"] == "••••-LIVE"

        chat_ok = await client.post(
            "/api/v1/chat/completions",
            json={"message": "What is Revenue?"},
        )
        assert chat_ok.status_code == 200

        # 6. Delete cleanup succeeds cleanly
        assert (await client.delete(f"/api/v1/documents/{doc_id}")).status_code == 200


async def test_license_heartbeat_refreshes_and_stops_cleanly_on_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    priv, pub_b64 = _make_ephemeral_keypair()
    dev_hash = "device-hash-heartbeat"
    clock = _MutableClock(datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc))
    fake_online = _FakeOnlineLicenseClient(priv, dev_hash, clock)
    holder: dict[str, LicenseGuardService] = {}

    def _build_guard(desktop_home: Path, data_dir: Path) -> LicenseGuardService:
        paths = DesktopPaths(user_data_dir=desktop_home, data_dir_override=data_dir)
        lic_svc = DesktopLicenseService(
            paths=paths,
            config=DesktopConfig(),
            client=fake_online,  # type: ignore[arg-type]
            public_key_b64=pub_b64,
            device_hash_fn=lambda: dev_hash,
            now_fn=clock,
        )
        env = _sign_envelope(priv, device_hash=dev_hash, now_utc=clock())
        lic_svc.storage.write_record_cas(
            StoredLicenseRecord(
                license_key="SB-HEARTBEAT",
                activation_token="tok-hb-1",
                envelope=env,
                last_seen_utc=clock().isoformat(),
            ),
            expected_device_hash=dev_hash,
            public_key_b64=pub_b64,
        )
        guard = LicenseGuardService(
            paths=paths,
            desktop_service=lic_svc,
            enforced=True,
            heartbeat_interval_sec=0.05,
        )
        holder["guard"] = guard
        return guard

    async with _spawn_test_app(
        tmp_path,
        monkeypatch,
        enforced=True,
        guard_factory=_build_guard,
    ):
        deadline = asyncio.get_running_loop().time() + 2.0
        while fake_online.verify_calls < 1 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.03)
        assert fake_online.verify_calls >= 1

    # Lifespan exit must cancel and clear the background heartbeat task cleanly
    guard = holder["guard"]
    assert guard._heartbeat_task is None
