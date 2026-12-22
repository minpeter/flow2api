import ast
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import admin as admin_api
from src.api import routes
from src.core.auth import AuthManager
from src.core.config import config
from src.core.database import Database
from src.core.models import Token
from src.services.alert_notifier import AlertNotifier
from src.services.egress_failover import EgressFailoverManager
from src.services.flow_client import FlowClient
from src.services.token_manager import TokenManager


class TestP2AuthAndAdminSecurity(unittest.IsolatedAsyncioTestCase):
    def test_constant_time_auth_helpers(self):
        with (
            patch.object(type(config), "api_key", new="secret-api-key-123"),
            patch.object(type(config), "admin_username", new="admin-user"),
            patch.object(type(config), "admin_password", new="admin-pass-xyz"),
        ):
            self.assertTrue(AuthManager.verify_api_key("secret-api-key-123"))
            self.assertFalse(AuthManager.verify_api_key("secret-api-key-124"))
            self.assertFalse(AuthManager.verify_api_key(""))

            self.assertTrue(AuthManager.verify_admin("admin-user", "admin-pass-xyz"))
            self.assertFalse(AuthManager.verify_admin("admin-user", "wrong"))
            self.assertFalse(AuthManager.verify_admin("wrong", "admin-pass-xyz"))

    def test_stateless_hmac_admin_session_survives_restart_and_revokes(self):
        orig_tokens = set(admin_api.active_admin_tokens)
        orig_revoked = set(admin_api._revoked_admin_tokens)
        try:
            admin_api.active_admin_tokens.clear()
            admin_api._revoked_admin_tokens.clear()

            with patch.object(admin_api, "PASSWORDLESS_ADMIN", False):
                signed = admin_api._mint_signed_admin_token(ttl_seconds=3600)
                self.assertTrue(signed.startswith("admin-hmac."))

                # Valid even when active_admin_tokens is empty (simulated restart)
                self.assertTrue(admin_api.is_admin_session_token_valid(signed))

                # Tampered signature rejected
                tampered = signed[:-4] + ("0000" if not signed.endswith("0000") else "1111")
                self.assertFalse(admin_api.is_admin_session_token_valid(tampered))

                # Expired token rejected
                expired = admin_api._mint_signed_admin_token(ttl_seconds=60)
                parts = expired.split(".")
                parts[1] = "1000"
                self.assertFalse(admin_api.is_admin_session_token_valid(".".join(parts)))

                # Revocation invalidates signed token
                admin_api._revoked_admin_tokens.add(signed)
                self.assertFalse(admin_api.is_admin_session_token_valid(signed))
        finally:
            admin_api.active_admin_tokens.clear()
            admin_api.active_admin_tokens.update(orig_tokens)
            admin_api._revoked_admin_tokens.clear()
            admin_api._revoked_admin_tokens.update(orig_revoked)

    def test_captcha_score_test_request_defaults_match_antcpt(self):
        req = admin_api.CaptchaScoreTestRequest()
        self.assertIn("antcpt.com", req.website_url or "")
        self.assertIn("antcpt.com", req.verify_url or "")
        self.assertEqual(req.website_key, "6LcR_okUAAAAAPYrPe-HK_0RULO1aZM15ENyM-Mf")

    async def test_update_token_returns_404_when_missing(self):
        mock_tm = MagicMock()
        mock_tm.get_token = AsyncMock(return_value=None)
        orig_tm = admin_api.token_manager
        admin_api.token_manager = mock_tm
        try:
            req = admin_api.UpdateTokenRequest(remark="hello")
            with self.assertRaises(admin_api.HTTPException) as ctx:
                await admin_api.update_token(99999, req, token="ok")
            self.assertEqual(ctx.exception.status_code, 404)
        finally:
            admin_api.token_manager = orig_tm


class TestP2MainOpsEndpoints(unittest.TestCase):
    def test_ready_metrics_auth_and_headers(self):
        import src.main as main_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_file = Path(tmpdir) / "sample.png"
            tmp_file.write_bytes(b"\x89PNG\r\n\x1a\n")

            fake_token = SimpleNamespace(id=1, image_enabled=True, video_enabled=True)
            with (
                patch.object(main_mod.db, "get_active_tokens", AsyncMock(return_value=[fake_token])),
                patch.object(main_mod.generation_queue, "is_draining", return_value=False),
                patch.object(main_mod, "render_main_metrics", AsyncMock(return_value="flow2api_up 1.0\n")),
            ):
                client = TestClient(main_mod.app)

                # /ready -> 200 when active tokens >= 1 and not draining
                resp = client.get("/ready")
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
                data = resp.json()
                self.assertEqual(data["status"], "ready")
                self.assertEqual(data["active_tokens"], 1)

                # /metrics without FLOW2API_METRICS_TOKEN -> 200
                with patch.dict(os.environ, {"FLOW2API_METRICS_TOKEN": ""}):
                    m_resp = client.get("/metrics")
                    self.assertEqual(m_resp.status_code, 200)
                    self.assertIn("flow2api_up 1.0", m_resp.text)

                # /metrics with FLOW2API_METRICS_TOKEN -> 401 without bearer, 200 with bearer
                with patch.dict(os.environ, {"FLOW2API_METRICS_TOKEN": "prom-secret"}):
                    unauth = client.get("/metrics")
                    self.assertEqual(unauth.status_code, 401)

                    authed = client.get(
                        "/metrics", headers={"Authorization": "Bearer prom-secret"}
                    )
                    self.assertEqual(authed.status_code, 200)

                    query_authed = client.get("/metrics?token=prom-secret")
                    self.assertEqual(query_authed.status_code, 200)

            # /ready -> 503 when 0 active tokens
            with (
                patch.object(main_mod.db, "get_active_tokens", AsyncMock(return_value=[])),
                patch.object(main_mod.generation_queue, "is_draining", return_value=False),
            ):
                client = TestClient(main_mod.app)
                resp503 = client.get("/ready")
                self.assertEqual(resp503.status_code, 503)
                self.assertEqual(resp503.json()["status"], "not_ready")

            # CORS middleware uses allow_credentials=False when wildcard origin is active
            cors_mw = [
                m for m in main_mod.app.user_middleware if "CORSMiddleware" in str(m.cls)
            ]
            self.assertTrue(cors_mw)
            if "*" in main_mod._cors_origins:
                self.assertFalse(main_mod._cors_allow_credentials)


class TestP2AlertAntiFlapWiring(unittest.IsolatedAsyncioTestCase):
    async def test_token_manager_pool_recovery_and_delayed_refresh_alert(self):
        notifier = MagicMock(spec=AlertNotifier)
        notifier.get_min_video_tokens.return_value = 2
        db = MagicMock()
        db.get_active_tokens = AsyncMock(
            side_effect=[
                [SimpleNamespace(id=1, video_enabled=True)],
                [
                    SimpleNamespace(id=1, video_enabled=True),
                    SimpleNamespace(id=2, video_enabled=True),
                ],
            ]
        )
        db.update_token = AsyncMock()
        db.reset_error_count = AsyncMock()
        db.update_token_if_cookie_matches = AsyncMock(return_value=True)

        tm = TokenManager(db=db, flow_client=MagicMock(), alert_notifier=notifier)

        # Below threshold -> notify video_pool_low
        count1 = await tm._check_video_pool_health()
        self.assertEqual(count1, 1)
        notifier.notify.assert_called_once()
        self.assertEqual(notifier.notify.call_args[0][0], "video_pool_low")

        # Recovered -> mark_recovered video_pool_low
        count2 = await tm._check_video_pool_health()
        self.assertEqual(count2, 2)
        notifier.mark_recovered.assert_any_call(
            "video_pool_low",
            dedup_key="video_pool_low",
            title="Active video token pool recovered",
            message="Active video-enabled tokens recovered to 2 (threshold=2).",
            details={"active_video_tokens": 2, "min_video_tokens": 2},
        )

        # 3 non-fatal cookie refresh failures -> notify_delayed
        tok = Token(
            id=7,
            st="st",
            email="u@example.com",
            google_cookies="SID=abc",
            refresh_interval_minutes=10,
        )
        for _ in range(3):
            await tm._record_cookie_refresh_failure(tok, "temporary timeout")
        notifier.notify_delayed.assert_called_once()
        self.assertEqual(notifier.notify_delayed.call_args[0][0], "token_refresh_failing")

    async def test_egress_failover_delayed_and_recovery_alerts(self):
        notifier = MagicMock(spec=AlertNotifier)
        token = SimpleNamespace(
            id=3,
            email="egress@example.com",
            is_active=True,
            proxy_url="http://127.0.0.1:8080#slot=us1",
        )
        db = MagicMock()
        db.get_token = AsyncMock(return_value=token)
        db.get_all_tokens = AsyncMock(return_value=[token])

        mgr = EgressFailoverManager(db=db, alert_notifier=notifier)
        cfg = {
            "enabled": True,
            "failure_threshold": 3,
            "chains": {"egress@example.com": ["slot=us1", "slot=us2"]},
        }
        await mgr._handle_failure(token, cfg, "connection reset")
        notifier.notify_delayed.assert_called_once()
        self.assertEqual(notifier.notify_delayed.call_args[0][0], "egress_degraded")

        mgr.record_generation_success(3, proxy_url=token.proxy_url)
        notifier.mark_recovered.assert_called_once()
        self.assertEqual(notifier.mark_recovered.call_args[0][0], "egress_degraded")


class TestP2FlowRpcsCapabilitiesAndMcp(unittest.IsolatedAsyncioTestCase):
    async def test_flow_current_new_rpcs(self):
        client = FlowClient(proxy_manager=MagicMock())
        calls = []

        async def fake_current_rpc(*, rpc_id, argument, **kwargs):
            calls.append((rpc_id, argument))
            if rpc_id == "Zzl0ze":
                return [
                    [
                        [
                            "media-uuid-1234",
                            "https://storage.googleapis.com/flow/video.mp4",
                        ]
                    ]
                ]
            if rpc_id == "JJH6Ub":
                raise RuntimeError("UNIMPLEMENTED")
            return ["ok"]

        client._current_rpc = fake_current_rpc

        arch = await client.archive_media(
            "st", ["media-1"], google_cookies="SID=1", token_id=1, project_id="proj-1"
        )
        self.assertEqual(arch["archived"], ["media-1"])
        self.assertEqual(calls[-1], ("pGCYOe", [["media-1"], True, "proj-1"]))

        rest = await client.restore_media(
            "st", ["media-1"], google_cookies="SID=1", token_id=1, project_id="proj-1"
        )
        self.assertEqual(rest["restored"], ["media-1"])
        self.assertEqual(calls[-1], ("pGCYOe", [["media-1"], False, "proj-1"]))

        listed = await client.list_project_media(
            "st", "proj-1", page_size=25, google_cookies="SID=1", token_id=1
        )
        self.assertEqual(listed["frontendRpc"], "Zzl0ze")
        self.assertEqual(calls[-1], ("Zzl0ze", ["projects/proj-1"]))
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["items"][0]["mediaId"], "media-uuid-1234")

        renamed = await client.rename_project(
            "st", "proj-1", "New Title", google_cookies="SID=1", token_id=1
        )
        self.assertEqual(renamed["title"], "New Title")
        self.assertEqual(calls[-1], ("o8DA4", ["proj-1", "New Title"]))

        consent = await client.dismiss_upload_consent(
            "st", "proj-1", google_cookies="SID=1", token_id=1
        )
        self.assertTrue(consent["dismissed"])
        self.assertEqual(consent["frontendRpc"], "NfrxTb")

    async def test_routes_flow_archive_restore_project_media_rename_capabilities_and_mcp(self):
        app = FastAPI()
        app.include_router(routes.router)
        app.dependency_overrides[routes.verify_api_key_flexible] = lambda: "test-key"

        fake_token = SimpleNamespace(
            id=1,
            st="st-1",
            google_cookies="SID=1",
            image_enabled=True,
            video_enabled=True,
            current_project_id="proj-1",
        )
        fake_db = MagicMock()
        fake_db.get_active_tokens = AsyncMock(return_value=[fake_token])

        fake_flow_client = MagicMock()
        fake_flow_client.archive_media = AsyncMock(
            return_value={"archived": ["m1"], "projectId": "proj-1", "frontendRpc": "pGCYOe"}
        )
        fake_flow_client.restore_media = AsyncMock(
            return_value={"restored": ["m1"], "projectId": "proj-1", "frontendRpc": "pGCYOe"}
        )
        fake_flow_client.list_project_media = AsyncMock(
            return_value={
                "projectId": "proj-1",
                "items": [{"mediaId": "m1", "url": "https://example.com/m1.png"}],
                "count": 1,
                "frontendRpc": "Zzl0ze",
            }
        )
        fake_flow_client.rename_project = AsyncMock(
            return_value={"projectId": "proj-1", "title": "Renamed", "frontendRpc": "o8DA4"}
        )

        fake_handler = MagicMock()
        fake_handler.db = fake_db
        fake_handler.flow_client = fake_flow_client
        fake_handler.token_manager = MagicMock()
        fake_handler.token_manager.db = fake_db
        fake_handler.token_manager.persist_rotated_cookies = AsyncMock()
        fake_handler._refresh_token_credentials_snapshot = AsyncMock()
        fake_handler.concurrency_manager = MagicMock()
        fake_handler.concurrency_manager.get_status.return_value = {"draining": False}

        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            with patch.object(
                routes,
                "_select_flow_control_context",
                AsyncMock(return_value=(fake_handler, fake_token, "proj-1")),
            ):
                client = TestClient(app)

                r_arch = client.post("/v1/flow/media/archive", json={"mediaIds": ["m1"]})
                self.assertEqual(r_arch.status_code, 200)
                self.assertEqual(r_arch.json()["archived"], ["m1"])

                r_rest = client.post("/v1/flow/media/restore", json={"mediaIds": ["m1"]})
                self.assertEqual(r_rest.status_code, 200)
                self.assertEqual(r_rest.json()["restored"], ["m1"])

                r_list = client.get("/v1/flow/projects/proj-1/media")
                self.assertEqual(r_list.status_code, 200)
                self.assertEqual(r_list.json()["count"], 1)

                r_ren = client.patch("/v1/flow/projects/proj-1", json={"title": "Renamed"})
                self.assertEqual(r_ren.status_code, 200)
                self.assertEqual(r_ren.json()["title"], "Renamed")

                # Capabilities endpoint
                r_cap = client.get("/v1/flow/capabilities")
                self.assertEqual(r_cap.status_code, 200)
                cap = r_cap.json()
                self.assertEqual(cap["service"], "flow2api")
                self.assertEqual(cap["tokens"]["active"], 1)
                self.assertIn("generate_image", cap["mcp"]["tools"])
                self.assertGreater(cap["models"]["active"], 0)

                # MCP initialize (defaults to latest supported protocol version)
                r_init = client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                )
                self.assertEqual(r_init.status_code, 200)
                self.assertEqual(
                    r_init.json()["result"]["protocolVersion"],
                    routes._MCP_PROTOCOL_VERSION,
                )

                # MCP notifications/initialized -> 202 Accepted
                r_notif = client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                )
                self.assertEqual(r_notif.status_code, 202)

                # MCP tools/list
                r_tools = client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                )
                self.assertEqual(r_tools.status_code, 200)
                tool_names = [t["name"] for t in r_tools.json()["result"]["tools"]]
                self.assertEqual(
                    tool_names,
                    [
                        "generate_image",
                        "edit_image",
                        "generate_video",
                        "get_video_status",
                        "list_models",
                        "get_capabilities",
                        "segment_image",
                        "crop_image",
                        "decompose_layers",
                        "generate_svg",
                        "get_usage",
                        "upload_media",
                        "upsample_image",
                        "upsample_video",
                        "edit_video",
                    ],
                )

                # MCP tools/call -> list_models
                r_call_models = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "list_models", "arguments": {"type": "image"}},
                    },
                )
                self.assertEqual(r_call_models.status_code, 200)
                models_payload = json.loads(
                    r_call_models.json()["result"]["content"][0]["text"]
                )
                self.assertGreater(models_payload["count"], 0)
                self.assertTrue(
                    all(m["type"] == "image" for m in models_payload["models"])
                )

                # MCP tools/call -> get_capabilities
                r_call_cap = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "get_capabilities", "arguments": {}},
                    },
                )
                self.assertEqual(r_call_cap.status_code, 200)
                cap_payload = json.loads(r_call_cap.json()["result"]["content"][0]["text"])
                self.assertEqual(cap_payload["service"], "flow2api")

                # MCP unknown tool -> -32602
                r_bad_tool = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {"name": "no_such_tool", "arguments": {}},
                    },
                )
                self.assertEqual(r_bad_tool.json()["error"]["code"], -32602)

                # MCP unknown method -> -32601
                r_bad_method = client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 6, "method": "unknown/method"},
                )
                self.assertEqual(r_bad_method.json()["error"]["code"], -32601)
        finally:
            routes.set_generation_handler(orig_handler)


class TestZzl0zeGetMediaAndPredictMimeFixes(unittest.IsolatedAsyncioTestCase):
    async def test_list_project_media_parses_real_ky_payload_and_paginates(self):
        client = FlowClient(proxy_manager=MagicMock())
        calls = []

        async def fake_current_rpc(*, rpc_id, argument, **kwargs):
            calls.append((rpc_id, argument))
            return [
                None,
                [
                    [
                        "wf-old",
                        None,
                        None,
                        ["Old Image", [1700000100, 0], None, None, "img-1"],
                        "proj-99",
                    ],
                    [
                        "wf-new",
                        None,
                        None,
                        ["Ocean waves", [1700000500, 0], None, None, "vid-2"],
                        "proj-99",
                    ],
                ],
                [
                    [
                        "img-1",
                        "proj-99",
                        "wf-old",
                        None,
                        None,
                        [[1700000100, 0], "blue crane", None, None, None, None, None, None, None, 1, None, None, None, 12345],
                        [None, [None, None, None, None, 0, None, "image/jpeg"], [1024, 1024]],
                    ],
                    [
                        "vid-2",
                        "proj-99",
                        "wf-new",
                        None,
                        None,
                        [
                            [1700000500, 0],
                            "ocean waves",
                            None,
                            None,
                            None,
                            None,
                            [None, [["veo_3_1_t2v_lite_4s_low_priority", 1]]],
                            None,
                            None,
                            1,
                            None,
                            None,
                            None,
                            2464793,
                        ],
                        None,
                        [[None, 123], [None, None, [4]], ["vid-2"]],
                    ],
                ],
            ]

        client._current_rpc = fake_current_rpc
        page1 = await client.list_project_media(
            "st", "proj-99", page_size=1, google_cookies="SID=1", token_id=1
        )
        self.assertEqual(calls[-1], ("Zzl0ze", ["projects/proj-99"]))
        self.assertEqual(page1["totalCount"], 2)
        self.assertEqual(page1["count"], 1)
        self.assertEqual(page1["nextPageToken"], "1")
        self.assertEqual(page1["items"][0]["mediaId"], "vid-2")
        self.assertEqual(page1["items"][0]["mediaType"], "video")
        self.assertEqual(page1["items"][0]["title"], "Ocean waves")
        self.assertEqual(page1["items"][0]["modelKey"], "veo_3_1_t2v_lite_4s_low_priority")

        page2 = await client.list_project_media(
            "st", "proj-99", page_size=1, page_token="1", google_cookies="SID=1", token_id=1
        )
        self.assertIsNone(page2["nextPageToken"])
        self.assertEqual(page2["items"][0]["mediaId"], "img-1")
        self.assertEqual(page2["items"][0]["mediaType"], "image")
        self.assertEqual(page2["items"][0]["mimeType"], "image/jpeg")
        self.assertEqual(page2["items"][0]["width"], 1024)
        self.assertEqual(page2["items"][0]["height"], 1024)

    async def test_get_media_does_not_leak_image_url_into_video_url(self):
        client = FlowClient(proxy_manager=MagicMock())

        async def fake_current_rpc(*, rpc_id, argument, **kwargs):
            return [
                "img-id-1",
                "proj-1",
                "https://flow-content.google/image/img-id-1?Signature=abc",
            ]

        client._current_rpc = fake_current_rpc
        res = await client.get_media("at", "img-id-1", google_cookies="SID=1", token_id=1)
        self.assertEqual(
            res["imageUrl"],
            "https://flow-content.google/image/img-id-1?Signature=abc",
        )
        self.assertEqual(res["videoUrl"], "")
        self.assertEqual(res["video"]["fifeUrl"], "")

    async def test_predict_imagen_sniffs_actual_jpeg_mime_type(self):
        import base64

        app = FastAPI()
        app.include_router(routes.router)
        app.dependency_overrides[routes.verify_api_key_flexible] = lambda: "test-key"

        jpeg_b64 = base64.b64encode(b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 32).decode()
        fake_resp = routes.JSONResponse(
            status_code=200,
            content={"created": 1, "data": [{"b64_json": jpeg_b64}]},
        )

        with patch.object(
            routes,
            "_execute_openai_images_request",
            new=AsyncMock(return_value=fake_resp),
        ) as mock_exec:
            client = TestClient(app)
            resp = client.post(
                "/v1beta/models/gemini-3.1-flash-lite-image:predict",
                json={"instances": [{"prompt": "crane"}], "parameters": {"sampleCount": 1}},
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["predictions"][0]["mimeType"], "image/jpeg")
            # Default output_format should stay None unless caller asks for outputOptions.mimeType
            self.assertIsNone(mock_exec.call_args.kwargs["output_format"])

    async def test_project_owner_routing_and_get_media_cross_token_fallback(self):
        app = FastAPI()
        app.include_router(routes.router)
        app.dependency_overrides[routes.verify_api_key_flexible] = lambda: "test-key"

        t1 = SimpleNamespace(
            id=1, at="at-1", st="st-1", google_cookies="SID=1", is_active=True, current_project_id="p1"
        )
        t2 = SimpleNamespace(
            id=2, at="at-2", st="st-2", google_cookies="SID=2", is_active=True, current_project_id="p2"
        )
        fake_db = MagicMock()
        fake_db.get_project_by_id = AsyncMock(return_value=SimpleNamespace(project_id="p2", token_id=2))
        fake_db.get_active_tokens = AsyncMock(return_value=[t1, t2])

        fake_flow_client = MagicMock()
        fake_flow_client.clear_request_fingerprint = MagicMock()
        fake_flow_client.list_project_media = AsyncMock(
            return_value={"projectId": "p2", "items": [], "count": 0, "totalCount": 0, "frontendRpc": "Zzl0ze"}
        )

        async def fake_get_media(at, media_id, **kwargs):
            if kwargs.get("token_id") == 1:
                raise RuntimeError("Flow frontend RPC rejected: rpc=as29s, code=[5]")
            return {
                "name": media_id,
                "projectId": "p2",
                "video": {"fifeUrl": ""},
                "image": {"generatedImage": {"fifeUrl": "https://flow-content.google/image/img-2"}},
                "audio": {"fifeUrl": ""},
                "frontendRpc": "as29s",
            }

        fake_flow_client.get_media = AsyncMock(side_effect=fake_get_media)

        fake_tm = MagicMock()
        fake_tm.db = fake_db
        fake_tm.get_token = AsyncMock(side_effect=lambda tid: t2 if tid == 2 else t1)
        fake_tm.ensure_valid_token = AsyncMock(side_effect=lambda tok: tok)
        fake_tm.persist_rotated_cookies = AsyncMock()

        fake_lb = MagicMock()
        fake_lb.select_token = AsyncMock(return_value=t1)

        fake_handler = MagicMock()
        fake_handler.db = fake_db
        fake_handler.flow_client = fake_flow_client
        fake_handler.token_manager = fake_tm
        fake_handler.load_balancer = fake_lb
        fake_handler._get_video_media_origin = AsyncMock(return_value=None)
        fake_handler._refresh_token_credentials_snapshot = AsyncMock()

        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            client = TestClient(app)
            # Project listing without token_id resolves owner token #2 via db.get_project_by_id
            r_list = client.get("/v1/flow/projects/p2/media?pageSize=5")
            self.assertEqual(r_list.status_code, 200)
            self.assertEqual(r_list.json()["tokenId"], 2)

            # get_media without token_id falls back from token #1 (code=[5]) to token #2
            r_media = client.get("/v1/flow/media/img-2")
            self.assertEqual(r_media.status_code, 200)
            self.assertEqual(r_media.json()["tokenId"], 2)
            self.assertEqual(r_media.json()["imageUrl"], "https://flow-content.google/image/img-2")
            self.assertEqual(r_media.json()["videoUrl"], "")
        finally:
            routes.set_generation_handler(orig_handler)

    async def test_image_tool_context_resolves_media_owner_via_get_media_fallback(self):
        from src.api import routes

        t1 = SimpleNamespace(
            id=1,
            at="at-1",
            is_active=True,
            image_enabled=True,
            google_cookies="c1",
            current_project_id="p1",
        )
        t2 = SimpleNamespace(
            id=2,
            at="at-2",
            is_active=True,
            image_enabled=True,
            google_cookies="c2",
            current_project_id="p2",
        )

        fake_db = MagicMock()
        fake_db.get_active_tokens = AsyncMock(return_value=[t1, t2])

        fake_flow_client = MagicMock()
        fake_flow_client.clear_request_fingerprint = MagicMock()

        async def fake_get_media(at, media_id, **kwargs):
            if kwargs.get("token_id") == 1:
                raise RuntimeError("Flow frontend RPC rejected: rpc=as29s, code=[5]")
            return {
                "name": media_id,
                "projectId": "p2-real",
                "imageUrl": "https://flow-content.google/image/img-owned-by-2",
                "videoUrl": "",
            }

        fake_flow_client.get_media = AsyncMock(side_effect=fake_get_media)

        fake_tm = MagicMock()
        fake_tm.db = fake_db
        fake_tm.get_token = AsyncMock(side_effect=lambda tid: t2 if tid == 2 else t1)
        fake_tm.ensure_valid_token = AsyncMock(side_effect=lambda tok: tok)
        fake_tm.ensure_project_exists = AsyncMock(return_value="p-fallback")

        fake_lb = MagicMock()
        fake_lb.select_token = AsyncMock(return_value=t1)

        fake_handler = MagicMock()
        fake_handler.db = fake_db
        fake_handler.flow_client = fake_flow_client
        fake_handler.token_manager = fake_tm
        fake_handler.load_balancer = fake_lb
        fake_handler._get_video_media_origin = AsyncMock(return_value=None)
        fake_handler._record_video_media_origin = AsyncMock()
        fake_handler._refresh_token_credentials_snapshot = AsyncMock()

        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            _, token, project_id, media_id = await routes._prepare_flow_image_tool_context(
                media_id="img-owned-by-2",
                require_media=True,
            )
            self.assertEqual(token.id, 2)
            self.assertEqual(project_id, "p2-real")
            self.assertEqual(media_id, "img-owned-by-2")
            fake_lb.select_token.assert_not_awaited()
            fake_handler._record_video_media_origin.assert_awaited_once_with(
                "img-owned-by-2", 2, "p2-real"
            )
        finally:
            routes.set_generation_handler(orig_handler)

    def test_openai_video_job_model_resolves_360p_from_size_and_image_size(self):
        from src.api import routes

        self.assertEqual(
            routes._resolve_openai_video_job_model(
                "omni-1.2-flash", size="640x360", seconds="3"
            ),
            "omni-1.2-flash-3s-landscape-360p",
        )
        self.assertEqual(
            routes._resolve_openai_video_job_model(
                "omni-1.2-flash", size="360x640", seconds="3"
            ),
            "omni-1.2-flash-3s-portrait-360p",
        )
        self.assertEqual(
            routes._resolve_openai_video_job_model(
                "omni-1.2-flash", size="16:9", seconds="3", image_size="360p"
            ),
            "omni-1.2-flash-3s-landscape-360p",
        )
        self.assertEqual(
            routes._resolve_openai_video_job_model(
                "veo-3.1-lite", size="1280x720", seconds="4"
            ),
            "veo-3.1-lite-4s-landscape",
        )

    async def test_openai_video_content_retries_stale_socket_reset(self):
        from src.api import routes

        fake_task = SimpleNamespace(
            task_id="video_retry_1",
            status="completed",
            result_urls=["https://storage.googleapis.com/mock/video.mp4"],
        )
        fake_db = MagicMock()
        fake_db.get_task = AsyncMock(return_value=fake_task)
        fake_handler = MagicMock()
        fake_handler.db = fake_db

        broken_shared = MagicMock()
        broken_shared.get = AsyncMock(
            side_effect=ConnectionError("curl: (55) Recv failure: Connection reset by peer")
        )
        ok_resp = SimpleNamespace(status_code=200, content=b"\x00\x00\x00\x18ftypmp42DATA")
        fresh_session = MagicMock()
        fresh_session.get = AsyncMock(return_value=ok_resp)
        fresh_session.close = AsyncMock()

        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            with (
                patch.object(routes, "_validate_remote_media_url", new=AsyncMock()),
                patch.object(routes, "_get_shared_media_session", return_value=broken_shared),
                patch.object(routes, "close_http_sessions", new=AsyncMock()) as mock_close,
                patch.object(routes, "AsyncSession", return_value=fresh_session),
            ):
                resp = await routes.get_openai_video_content("video_retry_1", api_key="k")
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.body, ok_resp.content)
                mock_close.assert_awaited_once()
                fresh_session.get.assert_awaited_once()
                fresh_session.close.assert_awaited_once()
        finally:
            routes.set_generation_handler(orig_handler)

    async def test_video_content_get_retries_transient_http_and_empty_body(self):
        from src.api import homelab_media_routes, routes

        fake_task = SimpleNamespace(
            task_id="video_retry_http",
            status="completed",
            result_urls=["https://flow-content.google/video/abc?sig=secret_token_do_not_log"],
        )
        fake_db = MagicMock()
        fake_db.get_task = AsyncMock(return_value=fake_task)
        fake_handler = MagicMock()
        fake_handler.db = fake_db

        # Attempt 0: transient 404 (post-completion propagation lag)
        # Attempt 1: 200 with empty body
        # Attempt 2: 503 Service Unavailable
        # Attempt 3: 200 with MP4 bytes
        shared_session = MagicMock()
        shared_session.get = AsyncMock(
            return_value=SimpleNamespace(status_code=404, content=b"", aclose=AsyncMock())
        )
        fresh_sessions = [
            MagicMock(
                get=AsyncMock(
                    return_value=SimpleNamespace(status_code=200, content=b"", aclose=AsyncMock())
                ),
                close=AsyncMock(),
            ),
            MagicMock(
                get=AsyncMock(
                    return_value=SimpleNamespace(status_code=503, content=b"unavailable", aclose=AsyncMock())
                ),
                close=AsyncMock(),
            ),
            MagicMock(
                get=AsyncMock(
                    return_value=SimpleNamespace(status_code=200, content=b"\x00\x00\x00\x18ftypmp42OK")
                ),
                close=AsyncMock(),
            ),
        ]

        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            with (
                patch.object(routes, "_validate_remote_media_url", new=AsyncMock()),
                patch.object(routes, "_get_shared_media_session", return_value=shared_session),
                patch.object(routes, "close_http_sessions", new=AsyncMock()),
                patch.object(routes, "AsyncSession", side_effect=fresh_sessions),
                patch.object(homelab_media_routes.asyncio, "sleep", new=AsyncMock()) as mock_sleep,
                patch.object(homelab_media_routes.debug_logger, "log_ops") as mock_log_ops,
            ):
                resp = await routes.get_openai_video_content("video_retry_http", api_key="k")
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.body, b"\x00\x00\x00\x18ftypmp42OK")
                self.assertEqual(mock_sleep.await_count, 3)
                for s in fresh_sessions:
                    s.close.assert_awaited_once()
                mock_log_ops.assert_called_once()
                logged_msg = mock_log_ops.call_args[0][0]
                self.assertIn("video_retry_http", logged_msg)
                self.assertIn("flow-content.google", logged_msg)
                self.assertNotIn("secret_token_do_not_log", logged_msg)
        finally:
            routes.set_generation_handler(orig_handler)

    async def test_video_content_get_does_not_retry_non_transient_403_and_logs_safely(self):
        from fastapi import HTTPException
        from src.api import homelab_media_routes, routes

        fake_task = SimpleNamespace(
            task_id="video_403_fail",
            status="completed",
            result_urls=["https://flow-content.google/video/xyz?token=super_secret_sig"],
        )
        fake_db = MagicMock()
        fake_db.get_task = AsyncMock(return_value=fake_task)
        fake_handler = MagicMock()
        fake_handler.db = fake_db

        shared_session = MagicMock()
        shared_session.get = AsyncMock(
            return_value=SimpleNamespace(status_code=403, content=b"forbidden", aclose=AsyncMock())
        )

        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            with (
                patch.object(routes, "_validate_remote_media_url", new=AsyncMock()),
                patch.object(routes, "_get_shared_media_session", return_value=shared_session),
                patch.object(homelab_media_routes.asyncio, "sleep", new=AsyncMock()) as mock_sleep,
                patch.object(homelab_media_routes.debug_logger, "log_ops") as mock_log_ops,
            ):
                with self.assertRaises(HTTPException) as ctx:
                    await routes.get_openai_video_content("video_403_fail", api_key="k")
                self.assertEqual(ctx.exception.status_code, 502)
                self.assertEqual(shared_session.get.await_count, 1)
                mock_sleep.assert_not_awaited()
                mock_log_ops.assert_called_once()
                logged_msg = mock_log_ops.call_args[0][0]
                self.assertIn("HTTP 403", logged_msg)
                self.assertNotIn("super_secret_sig", logged_msg)
        finally:
            routes.set_generation_handler(orig_handler)

    async def test_video_content_head_retries_transient_503_before_succeeding(self):
        from src.api import homelab_media_routes, routes

        fake_task = SimpleNamespace(
            task_id="video_head_retry",
            status="completed",
            result_urls=["https://flow-content.google/video/head123"],
        )
        fake_db = MagicMock()
        fake_db.get_task = AsyncMock(return_value=fake_task)
        fake_handler = MagicMock()
        fake_handler.db = fake_db

        shared_session = MagicMock()
        shared_session.head = AsyncMock(
            return_value=SimpleNamespace(status_code=503, headers={}, aclose=AsyncMock())
        )
        fresh_session = MagicMock()
        fresh_session.head = AsyncMock(
            return_value=SimpleNamespace(status_code=200, headers={"Content-Length": "4096"}, aclose=AsyncMock())
        )
        fresh_session.close = AsyncMock()

        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            with (
                patch.object(routes, "_validate_remote_media_url", new=AsyncMock()),
                patch.object(routes, "_get_shared_media_session", return_value=shared_session),
                patch.object(routes, "close_http_sessions", new=AsyncMock()) as mock_close,
                patch.object(routes, "AsyncSession", return_value=fresh_session),
                patch.object(homelab_media_routes.asyncio, "sleep", new=AsyncMock()) as mock_sleep,
            ):
                req = SimpleNamespace(method="HEAD", headers={})
                resp = await routes.get_openai_video_content(
                    "video_head_retry", raw_request=req, api_key="k"
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("content-length"), "4096")
                mock_close.assert_awaited_once()
                mock_sleep.assert_awaited_once()
                fresh_session.close.assert_awaited_once()
        finally:
            routes.set_generation_handler(orig_handler)

    async def test_shared_media_session_disables_connection_reuse(self):
        from curl_cffi import CurlOpt
        from src.api import routes

        await routes.close_http_sessions()
        try:
            with patch.object(routes, "AsyncSession") as mock_session_cls:
                mock_session = MagicMock()
                mock_session.close = AsyncMock()
                mock_session_cls.return_value = mock_session

                session = routes._get_shared_media_session()
                self.assertIs(session, mock_session)
                mock_session_cls.assert_called_once_with(
                    curl_options={CurlOpt.FORBID_REUSE: 1}
                )
        finally:
            await routes.close_http_sessions()

    async def test_retrieve_image_data_retries_once_on_stale_socket_reset(self):
        from src.api import routes

        broken_shared = MagicMock()
        broken_shared.get = AsyncMock(
            side_effect=ConnectionError("curl: (55) Recv failure: Connection reset by peer")
        )
        fresh_session = MagicMock()
        fresh_session.get = AsyncMock(
            return_value=SimpleNamespace(status_code=200, content=b"\x89PNG\r\nOK")
        )
        fresh_session.close = AsyncMock()

        orig_handler = routes.generation_handler
        routes.set_generation_handler(SimpleNamespace(file_cache=None))
        try:
            with (
                patch.object(routes, "_validate_remote_media_url", new=AsyncMock()),
                patch.object(routes, "_get_shared_media_session", return_value=broken_shared),
                patch.object(routes, "close_http_sessions", new=AsyncMock()) as mock_close,
                patch.object(routes, "AsyncSession", return_value=fresh_session),
                patch.object(routes.debug_logger, "log_ops") as mock_log_ops,
            ):
                data = await routes.retrieve_image_data(
                    "https://flow-content.google/image/img1?sig=secret_query_token"
                )
                self.assertEqual(data, b"\x89PNG\r\nOK")
                mock_close.assert_awaited_once()
                fresh_session.get.assert_awaited_once()
                fresh_session.close.assert_awaited_once()
                mock_log_ops.assert_called_once()
                logged = mock_log_ops.call_args[0][0]
                self.assertIn("flow-content.google", logged)
                self.assertIn("ConnectionError", logged)
                self.assertNotIn("secret_query_token", logged)
        finally:
            routes.set_generation_handler(orig_handler)

    async def test_video_content_recovery_and_failure_logs_include_sanitized_cause(self):
        from fastapi import HTTPException
        from src.api import homelab_media_routes, routes

        fake_task = SimpleNamespace(
            task_id="video_cause_log",
            status="completed",
            result_urls=["https://flow-content.google/video/vid1?sig=top_secret_sig"],
        )
        fake_db = MagicMock()
        fake_db.get_task = AsyncMock(return_value=fake_task)
        fake_handler = MagicMock()
        fake_handler.db = fake_db

        broken_shared = MagicMock()
        broken_shared.get = AsyncMock(
            side_effect=ConnectionError(
                "curl: (55) Recv failure for https://flow-content.google/video/vid1?sig=top_secret_sig"
            )
        )
        fresh_session = MagicMock()
        fresh_session.get = AsyncMock(
            return_value=SimpleNamespace(status_code=200, content=b"\x00\x00\x00\x18ftypmp42OK")
        )
        fresh_session.close = AsyncMock()

        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            with (
                patch.object(routes, "_validate_remote_media_url", new=AsyncMock()),
                patch.object(routes, "_get_shared_media_session", return_value=broken_shared),
                patch.object(routes, "close_http_sessions", new=AsyncMock()),
                patch.object(routes, "AsyncSession", return_value=fresh_session),
                patch.object(homelab_media_routes.asyncio, "sleep", new=AsyncMock()),
                patch.object(homelab_media_routes.debug_logger, "log_ops") as mock_log_ops,
            ):
                resp = await routes.get_openai_video_content("video_cause_log", api_key="k")
                self.assertEqual(resp.status_code, 200)
                logged_msg = mock_log_ops.call_args[0][0]
                self.assertIn("first_failure=ConnectionError: curl: (55)", logged_msg)
                self.assertIn("?<redacted>", logged_msg)
                self.assertNotIn("top_secret_sig", logged_msg)

            # Final failure also redacts signed query string in both ops log and HTTPException detail
            always_fail = MagicMock()
            always_fail.get = AsyncMock(
                side_effect=ConnectionError(
                    "curl: (56) failure on https://flow-content.google/video/vid1?sig=top_secret_sig"
                )
            )
            always_fail.close = AsyncMock()
            with (
                patch.object(routes, "_validate_remote_media_url", new=AsyncMock()),
                patch.object(routes, "_get_shared_media_session", return_value=always_fail),
                patch.object(routes, "close_http_sessions", new=AsyncMock()),
                patch.object(routes, "AsyncSession", return_value=always_fail),
                patch.object(homelab_media_routes.asyncio, "sleep", new=AsyncMock()),
                patch.object(homelab_media_routes.debug_logger, "log_ops") as mock_log_ops,
            ):
                with self.assertRaises(HTTPException) as ctx:
                    await routes.get_openai_video_content("video_cause_log", api_key="k")
                self.assertEqual(ctx.exception.status_code, 502)
                self.assertNotIn("top_secret_sig", ctx.exception.detail)
                self.assertIn("?<redacted>", ctx.exception.detail)
                self.assertNotIn("top_secret_sig", mock_log_ops.call_args[0][0])
        finally:
            routes.set_generation_handler(orig_handler)


class TestP2DeadCodeRemoved(unittest.TestCase):
    def test_no_duplicate_methods_in_generation_handler_or_flow_client(self):
        gh_tree = ast.parse(Path("src/services/generation_handler.py").read_text())
        gh_names = [
            node.name
            for node in ast.walk(gh_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        for name in (
            "_handle_svg_generation",
            "_handle_layers_generation",
            "_handle_segments_generation",
        ):
            self.assertEqual(gh_names.count(name), 1, f"Duplicate {name} in generation_handler.py")

        fc_tree = ast.parse(Path("src/services/flow_client.py").read_text())
        fc_names = [
            node.name
            for node in ast.walk(fc_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        self.assertEqual(
            fc_names.count("_build_video_media_generation_context"),
            1,
            "Duplicate _build_video_media_generation_context in flow_client.py",
        )


if __name__ == "__main__":
    unittest.main()
