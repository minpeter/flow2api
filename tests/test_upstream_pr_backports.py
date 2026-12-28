"""Focused unit tests for Tier A + Tier B upstream PR backports (#228, #229, #231, #232, #209)."""

import asyncio
import base64
import hashlib
import json
import os
import struct
import tempfile
import time
import unittest
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.api import admin, routes
from src.core.database import Database
from src.core.models import Project, RequestLog, Token
from src.services.file_cache import FileCache
from src.services.flow_current import CurrentFlowClientMixin
from src.services.flow_frontend import FlowFrontendMixin
from src.services.svg_export import embed_svg_rasters, postprocess_svg_result


def _make_minimal_png(width: int = 80, height: int = 60) -> bytes:
    """Build a valid tiny RGB PNG using pure stdlib (no Pillow)."""
    sig = b"\x89PNG\r\n\x1a\n"

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_scanlines = b"".join(b"\x00" + (b"\x10\x20\x30" * width) for _ in range(height))
    idat = zlib.compress(raw_scanlines)
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


class _DummyFrontend(FlowFrontendMixin):
    FRONTEND_ACCESS_TOKEN = "frontend-at"

    def __init__(self):
        self.get_media = AsyncMock()


class _DummyFlowClient(CurrentFlowClientMixin, FlowFrontendMixin):
    def __init__(self, db=None):
        self.db = db
        self._current_rpc = AsyncMock()

    def _get_runtime_config(self):
        class _Cfg:
            flow_image_request_timeout = 90

        return _Cfg()


class TestPR228SvgAppletAndExport(unittest.TestCase):
    def test_svg_generation_argument_includes_applet_context(self):
        fe = _DummyFrontend()
        arg = fe._build_frontend_svg_generation_argument(
            project_id="proj-123",
            prompt="minimalist fox logo",
            recaptcha_token="tok-abc",
            aspect_ratio="1:1",
            source_media_id="src-1",
            reference_media_ids=["ref-1", "ref-2"],
        )
        self.assertEqual(len(arg), 11)
        self.assertEqual(arg[0], "minimalist fox logo")
        self.assertEqual(
            arg[6],
            [
                None,
                None,
                [
                    FlowFrontendMixin.SVG_EDITOR_APPLET_ID,
                    None,
                    FlowFrontendMixin.SVG_EDITOR_APPLET_VERSION,
                ],
            ],
        )
        self.assertEqual(
            arg[10],
            [
                ["src-1", None, None, None, 2],
                ["ref-1", None, None, None, 1],
                ["ref-2", None, None, None, 1],
            ],
        )

    def test_embed_and_zip_export_pure_stdlib(self):
        png = _make_minimal_png(16, 16)
        svg = '<svg><image href="https://flow.example/bg.png" /><image xlink:href="fg.png" /></svg>'
        embedded = embed_svg_rasters(
            svg,
            {
                "https://flow.example/bg.png": ("image/png", png),
                "fg.png": ("image/png", png),
            },
        )
        b64 = base64.b64encode(png).decode("ascii")
        self.assertIn(f'href="data:image/png;base64,{b64}"', embedded)
        self.assertIn(f'xlink:href="data:image/png;base64,{b64}"', embedded)

        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                result = {
                    "svg": svg,
                    "layers": [
                        {"index": 0, "name": "bg.png", "mimeType": "image/png", "url": "https://flow.example/bg.png"},
                        {"index": 1, "name": "fg.png", "mimeType": "image/png", "url": "https://flow.example/fg.png"},
                    ],
                }
                out = await postprocess_svg_result(
                    result,
                    embed=True,
                    download_local=True,
                    downloader=AsyncMock(return_value=png),
                    cache_dir=Path(tmp),
                    base_url="https://api.example",
                )
                self.assertTrue(out["embedded"])
                self.assertTrue(out["svg_local_url"].startswith("https://api.example/tmp/svg_"))
                self.assertTrue(out["zip_url"].startswith("https://api.example/tmp/svg_"))
                zip_name = out["zip_url"].rsplit("/", 1)[-1]
                with zipfile.ZipFile(Path(tmp) / zip_name, "r") as zf:
                    names = set(zf.namelist())
                    self.assertIn("output.svg", names)
                    self.assertIn("bg.png", names)
                    self.assertIn("fg.png", names)

        asyncio.run(_run())


class TestPR229DecomposeLayersAndRetry(unittest.IsolatedAsyncioTestCase):
    async def test_normalize_and_resolve_b7qelb_layers_prioritizes_name_uuid(self):
        fe = _DummyFrontend()
        bg_uuid = "11111111-1111-4111-8111-111111111111"
        fg_uuid = "22222222-2222-4222-8222-222222222222"
        wf_uuid = "33333333-3333-4333-8333-333333333333"
        payload = [
            [
                [bg_uuid, None, wf_uuid],
                [fg_uuid, None, wf_uuid],
            ]
        ]

        async def _fake_get_media(at, media_id, **kwargs):
            return {
                "image": {
                    "generatedImage": {
                        "fifeUrl": f"https://storage.googleapis.com/flow/{media_id}.png"
                    }
                }
            }

        fe.get_media.side_effect = _fake_get_media
        resolved = await fe._resolve_frontend_layers_response(
            payload, project_id="proj-1", token_id=1
        )
        self.assertEqual(resolved["frontendRpc"], "b7qELb+as29s")
        self.assertEqual(len(resolved["layers"]), 2)
        self.assertTrue(resolved["layers"][0]["is_background"])
        self.assertFalse(resolved["layers"][1]["is_background"])
        self.assertEqual(
            resolved["layers"][0]["url"],
            f"https://storage.googleapis.com/flow/{bg_uuid}.png",
        )
        self.assertEqual(
            resolved["layers"][1]["url"],
            f"https://storage.googleapis.com/flow/{fg_uuid}.png",
        )

    async def test_retryable_policy_and_multi_token_failover(self):
        self.assertFalse(
            routes._is_retryable_flow_tool_error(
                RuntimeError("FLOW_SDK_REQUIRED"), has_fixed_media_id=True
            )
        )
        self.assertTrue(
            routes._is_retryable_flow_tool_error(
                RuntimeError("code=[7] PERMISSION_DENIED"),
                has_fixed_media_id=True,
                origin_confirmed=False,
            )
        )
        self.assertFalse(
            routes._is_retryable_flow_tool_error(
                RuntimeError("code=[7] PERMISSION_DENIED"),
                has_fixed_media_id=True,
                origin_confirmed=True,
            )
        )

        tok1 = SimpleNamespace(id=1, at="at1", is_active=True, google_cookies="c1")
        tok2 = SimpleNamespace(id=2, at="at2", is_active=True, google_cookies="c2")
        selected = []

        async def _select_token(**kwargs):
            excluded = set(kwargs.get("exclude_token_ids") or [])
            for t in (tok1, tok2):
                if t.id not in excluded:
                    selected.append(t.id)
                    return t
            return None

        db = SimpleNamespace(add_request_log=AsyncMock())
        flow_client = SimpleNamespace(
            lookup_media_origin=AsyncMock(return_value=None),
            record_media_origin=AsyncMock(),
            decompose_image_layers=AsyncMock(
                side_effect=[
                    RuntimeError("Flow RPC b7qELb failed: code=[7] PERMISSION_DENIED"),
                    {"layers": [{"index": 0, "is_background": True, "url": "https://img/0.png"}], "frontendRpc": "b7qELb+as29s"},
                ]
            ),
        )
        handler = SimpleNamespace(
            db=db,
            flow_client=flow_client,
            load_balancer=SimpleNamespace(select_token=_select_token),
            token_manager=SimpleNamespace(
                ensure_valid_token=AsyncMock(side_effect=lambda t: t),
                ensure_project_exists=AsyncMock(return_value="proj-2"),
            ),
        )
        with patch.object(routes, "_ensure_generation_handler", return_value=handler):
            res = await routes._execute_flow_image_tool_with_retry(
                operation="flow_decompose_layers",
                model_for_tier="gemini-flow-layers",
                media_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                require_media=True,
                execute_fn=lambda h, tok, proj, mid, _img: h.flow_client.decompose_image_layers(
                    tok.at,
                    proj,
                    mid,
                    token_id=tok.id,
                    google_cookies=getattr(tok, "google_cookies", None),
                ),
            )
        self.assertEqual(selected, [1, 2])
        self.assertEqual(res["frontendRpc"], "b7qELb+as29s")
        flow_client.record_media_origin.assert_awaited_once()
        db.add_request_log.assert_awaited_once()

    async def test_segments_pillow_free_pixel_box_and_graceful_crop_skip(self):
        png = _make_minimal_png(100, 200)
        self.assertEqual(routes._sniff_image_dimensions(png), (100, 200))
        res = {"segments": [{"label": "cat", "box": [100, 200, 500, 800]}]}
        with patch.dict("sys.modules", {"PIL": None}):
            from src.api import homelab_flow_tools_routes as ft

            out = ft._enrich_segments_with_optional_pillow_sync(
                res, png, include_crops=True, cache_dir=None, base_url=""
            )
        self.assertEqual(out["image_size"], {"width": 100, "height": 200})
        self.assertEqual(
            out["segments"][0]["pixel_box"],
            {"x1": 20, "y1": 20, "x2": 80, "y2": 100, "width": 60, "height": 80},
        )
        self.assertEqual(out["crops_skipped_reason"], "pillow_not_installed")


class TestPR231MediaOriginsCropAndLh3Guard(unittest.IsolatedAsyncioTestCase):
    async def test_media_origin_persists_and_cascades_on_token_and_project_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(db_path=str(Path(tmp) / "flow.db"))
            await db.init_db()
            try:
                t1 = await db.add_token(Token(st="st-1", email="a@example.com"))
                t2 = await db.add_token(Token(st="st-2", email="b@example.com"))
                await db.add_project(Project(project_id="p1", token_id=t1, project_name="P1"))
                await db.add_project(Project(project_id="p2", token_id=t2, project_name="P2"))

                c1 = _DummyFlowClient(db=db)
                await c1.record_media_origin("11111111-1111-4111-8111-111111111111", t1, "p1", source="generate")
                await c1.record_media_origin("22222222-2222-4222-8222-222222222222", t2, "p2", source="upload")

                c2 = _DummyFlowClient(db=db)
                found = await c2.lookup_media_origin("11111111-1111-4111-8111-111111111111")
                self.assertEqual(found["token_id"], t1)
                self.assertEqual(found["project_id"], "p1")

                await db.delete_project("p1")
                self.assertIsNone(await db.get_media_origin("11111111-1111-4111-8111-111111111111"))
                self.assertIsNotNone(await db.get_media_origin("22222222-2222-4222-8222-222222222222"))

                await db.delete_token(t2)
                self.assertIsNone(await db.get_media_origin("22222222-2222-4222-8222-222222222222"))
            finally:
                await db.close()

    async def test_get_media_retries_transient_not_found_only(self):
        client = _DummyFlowClient()
        client._current_rpc.side_effect = [
            RuntimeError("Flow RPC as29s failed: code=[5] NOT_FOUND"),
            ["https://flow-content.google/image/final.png", "proj-1"],
        ]
        res = await client.get_media(
            "at",
            "22222222-2222-4222-8222-222222222222",
            project_id="proj-1",
            max_attempts=3,
            retry_delays=(0.0, 0.0),
        )
        self.assertEqual(client._current_rpc.await_count, 2)
        self.assertEqual(
            res["image"]["generatedImage"]["fifeUrl"],
            "https://flow-content.google/image/final.png",
        )

    async def test_crop_image_validates_bounds_and_records_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(db_path=str(Path(tmp) / "flow.db"))
            await db.init_db()
            try:
                client = _DummyFlowClient(db=db)
                with self.assertRaises(ValueError):
                    await client.crop_image("at", "proj-1", "src-1", 0.5, 0.0, 0.2, 1.0)

                new_id = "33333333-3333-4333-8333-333333333333"
                client._current_rpc.side_effect = [
                    [[new_id]],
                    ["https://flow-content.google/image/cropped.png", "proj-1"],
                ]
                out = await client.crop_image(
                    "at",
                    "proj-1",
                    "11111111-1111-4111-8111-111111111111",
                    0.1,
                    0.2,
                    0.8,
                    0.9,
                    token_id=4,
                )
                self.assertEqual(out["mediaId"], new_id)
                self.assertEqual(out["frontendRpc"], "sAVZzc+as29s")
                origin = await db.get_media_origin(new_id)
                self.assertEqual(origin["token_id"], 4)
                self.assertEqual(origin["source"], "crop")
            finally:
                await db.close()

    async def test_download_lh3_rejects_non_google_hosts(self):
        client = _DummyFlowClient()
        self.assertTrue(
            client._is_allowed_lh3_cookie_url("https://lh3.googleusercontent.com/abc=w200")
        )
        self.assertFalse(
            client._is_allowed_lh3_cookie_url("http://lh3.googleusercontent.com/abc")
        )
        self.assertFalse(
            client._is_allowed_lh3_cookie_url("https://evil.example/lh3.googleusercontent.com/a")
        )
        with self.assertRaises(ValueError):
            await client.download_lh3_with_cookies("https://evil.example/steal")


class TestPR232SizeCapRefStoreAndUsage(unittest.IsolatedAsyncioTestCase):
    async def test_file_cache_size_cap_evicts_oldest_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            p_old = cache_dir / "old.bin"
            p_mid = cache_dir / "mid.bin"
            p_new = cache_dir / "new.bin"
            p_old.write_bytes(b"a" * 1000)
            p_mid.write_bytes(b"b" * 1000)
            p_new.write_bytes(b"c" * 1000)
            now = time.time()
            os.utime(p_old, (now - 300, now - 300))
            os.utime(p_mid, (now - 200, now - 200))
            os.utime(p_new, (now - 100, now - 100))

            removed = FileCache._enforce_size_cap_sync(cache_dir, max_bytes=1500)
            self.assertEqual(removed, 2)
            self.assertFalse(p_old.exists())
            self.assertFalse(p_mid.exists())
            self.assertTrue(p_new.exists())

    async def test_media_ref_upload_head_and_load_resolution(self):
        png = _make_minimal_png(12, 12)
        expected_sha = hashlib.sha256(png).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"FLOW2API_MEDIA_UPLOADS_DIR": tmp}):
                app = FastAPI()
                app.include_router(routes.router)
                app.dependency_overrides[routes.verify_api_key_flexible] = lambda: "k"
                client = TestClient(app)

                resp = client.post(
                    "/v1/media/upload",
                    content=png,
                    headers={"content-type": "image/png"},
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["id"], f"ref://{expected_sha}")
                self.assertEqual(body["mime_type"], "image/png")

                head_resp = client.head(f"/v1/media/{expected_sha}")
                self.assertEqual(head_resp.status_code, 200)
                self.assertEqual(head_resp.headers["X-Media-Ref"], f"ref://{expected_sha}")

                loaded = await routes._load_flow_tool_image_bytes(f"ref://{expected_sha}")
                self.assertEqual(loaded, png)

    async def test_today_usage_summary_and_v1_usage_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(db_path=str(Path(tmp) / "usage.db"))
            await db.init_db()
            try:
                tok_id = await db.add_token(
                    Token(
                        st="st-usage",
                        email="u@example.com",
                        credits=250,
                        user_paygate_tier="PAYGATE_TIER_TWO",
                        is_active=True,
                    )
                )
                await db.add_request_log(
                    RequestLog(
                        token_id=tok_id,
                        operation="generate_image",
                        status_code=200,
                        duration=1.2,
                    )
                )
                await db.add_request_log(
                    RequestLog(
                        token_id=tok_id,
                        operation="generate_image",
                        status_code=500,
                        duration=0.4,
                    )
                )
                summary = await db.get_today_usage_summary()
                self.assertEqual(summary["total"], 2)
                self.assertEqual(summary["succeeded"], 1)
                self.assertEqual(summary["failed"], 1)

                fake_handler = SimpleNamespace(db=db, flow_client=SimpleNamespace())
                with patch.object(routes, "_ensure_generation_handler", return_value=fake_handler):
                    payload = await routes.get_usage_summary(refresh=False, api_key="k")
                self.assertEqual(len(payload["accounts"]), 1)
                self.assertEqual(payload["accounts"][0]["credits"], 250)
                self.assertEqual(payload["accounts"][0]["tier_label"], "Ult")
                self.assertEqual(payload["today_usage"]["total"], 2)
                self.assertIn("generation_queue", payload)
            finally:
                await db.close()


class TestPR209AdminStatelessSession(unittest.TestCase):
    def setUp(self):
        admin.active_admin_tokens.clear()
        admin._revoked_admin_tokens.clear()

    def tearDown(self):
        admin.active_admin_tokens.clear()
        admin._revoked_admin_tokens.clear()

    def test_stateless_hmac_survives_memory_clear_and_honors_revocation(self):
        with patch.object(admin, "PASSWORDLESS_ADMIN", False):
            tok = admin._mint_signed_admin_token()
            admin.active_admin_tokens.clear()
            self.assertTrue(admin.is_admin_session_token_valid(tok))

            admin._revoked_admin_tokens.add(tok)
            admin.active_admin_tokens.add(tok)
            self.assertFalse(admin.is_admin_session_token_valid(tok))

            # Expired token rejected
            admin._revoked_admin_tokens.clear()
            admin.active_admin_tokens.clear()
            with patch.object(
                admin.time,
                "time",
                return_value=int(time.time()) + admin.ADMIN_SESSION_TTL_SECONDS + 10,
            ):
                self.assertFalse(admin.is_admin_session_token_valid(tok))


class TestMcpCapabilitiesGlobalRefAndUploadsEviction(unittest.IsolatedAsyncioTestCase):
    async def test_global_ref_resolution_across_uri_loaders(self):
        png = _make_minimal_png(10, 10)
        sha = hashlib.sha256(png).hexdigest()
        ref = f"ref://{sha}"
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"FLOW2API_MEDIA_UPLOADS_DIR": tmp}):
                (Path(tmp) / f"{sha}.bin").write_bytes(png)
                self.assertEqual(await routes._load_image_bytes_from_uri(ref), png)
                self.assertEqual(await routes.retrieve_image_data(ref), png)
                with self.assertRaises(HTTPException) as ctx404:
                    await routes._load_image_bytes_from_uri(f"ref://{'0' * 64}")
                self.assertEqual(ctx404.exception.status_code, 404)
                with self.assertRaises(HTTPException) as ctx413:
                    await routes.retrieve_image_data(ref, max_bytes=4)
                self.assertEqual(ctx413.exception.status_code, 413)

    async def test_media_uploads_cleanup_evicts_expired_and_over_cap_skipping_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            udir = Path(tmp)
            p_expired = udir / "expired.bin"
            p_old = udir / "old.bin"
            p_new = udir / "new.bin"
            p_hidden = udir / ".inflight.tmp"
            p_expired.write_bytes(b"e" * 500)
            p_old.write_bytes(b"o" * 1000)
            p_new.write_bytes(b"n" * 1000)
            p_hidden.write_bytes(b"h" * 5000)
            now = time.time()
            os.utime(p_expired, (now - 7200, now - 7200))
            os.utime(p_old, (now - 300, now - 300))
            os.utime(p_new, (now - 60, now - 60))
            os.utime(p_hidden, (now - 7200, now - 7200))

            expired, evicted = FileCache._cleanup_media_uploads_dir_sync(
                udir, ttl_seconds=3600, max_bytes=1500
            )
            self.assertEqual((expired, evicted), (1, 1))
            self.assertFalse(p_expired.exists())
            self.assertFalse(p_old.exists())
            self.assertTrue(p_new.exists())
            self.assertTrue(p_hidden.exists())

    async def test_mcp_dispatches_new_flow_tools_and_capabilities_lists_endpoints(self):
        app = FastAPI()
        app.include_router(routes.router)
        app.dependency_overrides[routes.verify_api_key_flexible] = lambda: "k"
        client = TestClient(app)

        caps = client.get("/v1/flow/capabilities").json()
        for ep_key in (
            "flow_image_segments",
            "flow_image_crop",
            "flow_image_decompose_layers",
            "flow_image_svg",
            "media_upload",
            "usage",
        ):
            self.assertIn(ep_key, caps["endpoints"])
        for tool in ("segment_image", "crop_image", "decompose_layers", "generate_svg", "get_usage"):
            self.assertIn(tool, caps["mcp"]["tools"])

        with (
            patch.object(routes, "flow_segment_image", AsyncMock(return_value={"segments": []})),
            patch.object(routes, "flow_crop_image", AsyncMock(return_value={"mediaId": "c1"})),
            patch.object(routes, "flow_decompose_image_layers", AsyncMock(return_value={"layers": []})),
            patch.object(routes, "flow_generate_svg", AsyncMock(return_value={"svg": "<svg/>"})),
            patch.object(routes, "get_usage_summary", AsyncMock(return_value={"accounts": [], "today_usage": {"total": 0}})),
        ):
            for idx, (tool_name, args) in enumerate(
                [
                    ("segment_image", {"media_id": "m1"}),
                    ("crop_image", {"media_id": "m1", "top": 0.1, "left": 0.1, "bottom": 0.9, "right": 0.9}),
                    ("decompose_layers", {"media_id": "m1", "download_local": True}),
                    ("generate_svg", {"prompt": "red star", "embed": True}),
                    ("get_usage", {"refresh": False}),
                ],
                start=10,
            ):
                r = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": idx,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": args},
                    },
                )
                self.assertEqual(r.status_code, 200)
                res = r.json()["result"]
                self.assertFalse(res.get("isError", False))
                self.assertIn("structuredContent", res)
                self.assertEqual(
                    res["structuredContent"],
                    json.loads(res["content"][0]["text"]),
                )


class TestMcpToolSchemaDesignConformance(unittest.TestCase):
    def test_mcp_catalog_conforms_to_tool_schema_design(self):
        import re
        from src.api import homelab_mcp_routes as mcp_mod

        name_re = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
        boundary_re = re.compile(r"do not use for .+ use .+ instead", re.IGNORECASE)

        tools = mcp_mod._MCP_TOOLS
        self.assertEqual(len(tools), 15)
        seen = set()
        for tool in tools:
            name = tool["name"]
            self.assertRegex(name, name_re)
            self.assertNotIn(name, seen)
            seen.add(name)

            desc = tool["description"]
            self.assertLessEqual(len(desc), 700, f"{name} description too long")
            self.assertRegex(desc, boundary_re, f"{name} missing routing boundary hint")

            inp = tool["inputSchema"]
            self.assertEqual(inp.get("type"), "object")
            self.assertIsInstance(inp.get("properties"), dict)
            self.assertIs(inp.get("additionalProperties"), False)
            for req in inp.get("required", []):
                self.assertIn(req, inp["properties"])
            inp_bytes = len(
                json.dumps(inp, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            )
            self.assertLessEqual(inp_bytes, 5000, f"{name} exceeds C34 5000B budget")

            out = tool.get("outputSchema")
            self.assertIsInstance(out, dict, f"{name} missing outputSchema")
            self.assertEqual(out.get("type"), "object")

        catalog_bytes = len(
            json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
        self.assertLessEqual(catalog_bytes, 65536)

    def test_mcp_canonical_tools_list_and_strict_runtime_validation(self):
        from fastapi import FastAPI, HTTPException
        from fastapi.testclient import TestClient
        from src.api import routes

        app = FastAPI()
        app.include_router(routes.router)
        app.dependency_overrides[routes.verify_api_key_flexible] = lambda: "k"
        client = TestClient(app)

        # Canonical byte-identical tools/list (C35)
        r1 = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        r2 = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.content, r2.content)

        # Unknown extra argument rejected with actionable VALIDATION_ERROR (C06/C27)
        r_extra = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "get_usage", "arguments": {"bogus": 1}},
            },
        )
        self.assertEqual(r_extra.status_code, 200)
        res_extra = r_extra.json()["result"]
        self.assertTrue(res_extra["isError"])
        err_extra = json.loads(res_extra["content"][0]["text"])
        self.assertEqual(err_extra["error"]["code"], "VALIDATION_ERROR")
        self.assertFalse(err_extra["error"]["retryable"])
        self.assertTrue(err_extra["error"]["fixable"])
        self.assertIn("refresh", err_extra["error"]["retry_hint"])

        # Invalid enum rejected + long untrusted value truncated & stripped
        long_bad = "x" * 200 + "\x1b[31m\u202e"
        r_enum = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "list_models", "arguments": {"type": long_bad}},
            },
        )
        err_enum = json.loads(r_enum.json()["result"]["content"][0]["text"])
        self.assertTrue(r_enum.json()["result"]["isError"])
        self.assertEqual(err_enum["error"]["code"], "VALIDATION_ERROR")
        self.assertLess(len(err_enum["error"]["message"]), 120)
        self.assertNotIn("\x1b", err_enum["error"]["message"])
        self.assertNotIn("\u202e", err_enum["error"]["message"])

        # Out-of-bounds integer rejected
        r_bounds = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "generate_image", "arguments": {"prompt": "cat", "n": 99}},
            },
        )
        err_bounds = json.loads(r_bounds.json()["result"]["content"][0]["text"])
        self.assertTrue(r_bounds.json()["result"]["isError"])
        self.assertEqual(err_bounds["error"]["code"], "VALIDATION_ERROR")

        # Missing or whitespace-only media_id/image rejected on crop_image
        for bad_crop_args in ({"top": 0.1, "bottom": 0.9}, {"media_id": "   "}):
            r_crop = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "crop_image", "arguments": bad_crop_args},
                },
            )
            err_crop = json.loads(r_crop.json()["result"]["content"][0]["text"])
            self.assertTrue(r_crop.json()["result"]["isError"])
            self.assertEqual(err_crop["error"]["code"], "VALIDATION_ERROR")
            self.assertIn("media_id", err_crop["error"]["message"])

        # Explicit null on non-nullable optional field rejected cleanly (no TypeError/INTERNAL_ERROR)
        r_null = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 50,
                "method": "tools/call",
                "params": {"name": "crop_image", "arguments": {"media_id": "m1", "top": None}},
            },
        )
        err_null = json.loads(r_null.json()["result"]["content"][0]["text"])
        self.assertTrue(r_null.json()["result"]["isError"])
        self.assertEqual(err_null["error"]["code"], "VALIDATION_ERROR")

        # Array item type validation (no pydantic ValidationError -> INTERNAL_ERROR)
        r_arr_item = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 51,
                "method": "tools/call",
                "params": {
                    "name": "generate_svg",
                    "arguments": {"prompt": "logo", "reference_media_ids": [123]},
                },
            },
        )
        err_arr_item = json.loads(r_arr_item.json()["result"]["content"][0]["text"])
        self.assertTrue(r_arr_item.json()["result"]["isError"])
        self.assertEqual(err_arr_item["error"]["code"], "VALIDATION_ERROR")

        # Non-standard NaN rejected at JSON parse boundary AND in validator directly
        r_nan = client.post(
            "/mcp",
            content=b'{"jsonrpc":"2.0","id":52,"method":"tools/call","params":{"name":"crop_image","arguments":{"media_id":"m1","top":NaN}}}',
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(r_nan.status_code, 400)
        self.assertEqual(r_nan.json()["error"]["code"], -32700)
        nan_err = routes._validate_mcp_tool_arguments(
            "crop_image", {"media_id": "m1", "top": float("nan")}
        )
        self.assertIsNotNone(nan_err)
        self.assertTrue(nan_err["isError"])

        # Non-object arguments rejected cleanly
        r_non_obj = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "list_models", "arguments": ["bad"]},
            },
        )
        err_non_obj = json.loads(r_non_obj.json()["result"]["content"][0]["text"])
        self.assertTrue(r_non_obj.json()["result"]["isError"])
        self.assertEqual(err_non_obj["error"]["code"], "VALIDATION_ERROR")

        # HTTPException status code mapping -> structured error codes
        for status_code, expected_code, expected_retryable in (
            (408, "UPSTREAM_TIMEOUT", True),
            (409, "CONFLICT", False),
            (410, "VALIDATION_ERROR", False),
            (413, "VALIDATION_ERROR", False),
            (429, "RATE_LIMITED", True),
            (502, "UPSTREAM_UNAVAILABLE", True),
            (504, "UPSTREAM_TIMEOUT", True),
        ):
            with patch.object(
                routes,
                "get_usage_summary",
                new=AsyncMock(side_effect=HTTPException(status_code=status_code, detail="test err")),
            ):
                r_err = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {"name": "get_usage", "arguments": {}},
                    },
                )
                err_body = json.loads(r_err.json()["result"]["content"][0]["text"])
                self.assertTrue(r_err.json()["result"]["isError"])
                self.assertEqual(err_body["error"]["code"], expected_code)
                self.assertEqual(err_body["error"]["retryable"], expected_retryable)

        # Internal KeyError inside a tool handler must NOT become -32602 Unknown tool
        with patch.object(
            routes,
            "get_usage_summary",
            new=AsyncMock(side_effect=KeyError("missing_internal_key")),
        ):
            r_keyerr = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 53,
                    "method": "tools/call",
                    "params": {"name": "get_usage", "arguments": {}},
                },
            )
            self.assertIn("result", r_keyerr.json())
            self.assertNotIn("error", r_keyerr.json())
            keyerr_body = json.loads(r_keyerr.json()["result"]["content"][0]["text"])
            self.assertEqual(keyerr_body["error"]["code"], "INTERNAL_ERROR")
            self.assertNotIn("missing_internal_key", keyerr_body["error"]["message"])

        # generate_image non-200 JSONResponse normalized into _mcp_tool_error envelope
        fake_503 = routes.JSONResponse(
            status_code=503,
            content={"error": {"message": "Draining", "code": "server_draining", "retry_after_seconds": 5}},
        )
        with patch.object(
            routes,
            "_execute_openai_images_request",
            new=AsyncMock(return_value=fake_503),
        ):
            r_img_503 = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 54,
                    "method": "tools/call",
                    "params": {"name": "generate_image", "arguments": {"prompt": "red cube"}},
                },
            )
            img_err = json.loads(r_img_503.json()["result"]["content"][0]["text"])
            self.assertTrue(r_img_503.json()["result"]["isError"])
            self.assertEqual(img_err["error"]["code"], "UPSTREAM_UNAVAILABLE")
            self.assertTrue(img_err["error"]["retryable"])
            self.assertEqual(img_err["error"]["details"]["retry_after_seconds"], 5)

        # Realistic nullable outputs (crop url=None, svg mediaId=None) satisfy outputSchema
        with patch.object(
            routes,
            "flow_crop_image",
            new=AsyncMock(return_value={"mediaId": "c1", "url": None}),
        ), patch.object(
            routes,
            "flow_generate_svg",
            new=AsyncMock(return_value={"mediaId": None, "svg": "<svg/>", "layers": [], "embedded": False, "zip_url": None}),
        ), patch.object(
            routes,
            "flow_decompose_image_layers",
            new=AsyncMock(return_value={"mediaId": "d1", "layers": [{"name": "bg", "url": "https://x/bg.png", "raw": [1, 2, 3]}], "zip_url": None}),
        ):
            r_c = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 55, "method": "tools/call", "params": {"name": "crop_image", "arguments": {"media_id": "m1"}}},
            ).json()["result"]
            self.assertEqual(r_c["structuredContent"], {"mediaId": "c1", "url": None})

            r_s = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 56, "method": "tools/call", "params": {"name": "generate_svg", "arguments": {"prompt": "icon"}}},
            ).json()["result"]
            self.assertEqual(r_s["structuredContent"]["mediaId"], None)

            r_d = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 57, "method": "tools/call", "params": {"name": "decompose_layers", "arguments": {"media_id": "m1"}}},
            ).json()["result"]
            self.assertNotIn("raw", r_d["structuredContent"]["layers"][0])

        # Protocol version negotiation + legacy 2025-03-26 omits outputSchema/structuredContent
        r_init_legacy = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 58, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        )
        self.assertEqual(r_init_legacy.json()["result"]["protocolVersion"], "2025-03-26")

        r_list_legacy = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 59, "method": "tools/list"},
            headers={"MCP-Protocol-Version": "2025-03-26"},
        )
        self.assertTrue(all("outputSchema" not in t for t in r_list_legacy.json()["result"]["tools"]))

        r_call_legacy = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 60, "method": "tools/call", "params": {"name": "list_models", "arguments": {"type": "image"}}},
            headers={"MCP-Protocol-Version": "2025-03-26"},
        )
        self.assertNotIn("structuredContent", r_call_legacy.json()["result"])

        # Other notifications return 202 Accepted (not -32601)
        r_cancel = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}},
        )
        self.assertEqual(r_cancel.status_code, 202)

        # idempotency_key deduplicates generate_image retries
        mock_img = AsyncMock(
            return_value=routes.JSONResponse(
                status_code=200,
                content={"created": 123, "data": [{"url": "https://img/1.png"}]},
            )
        )
        idem_k = f"mcp-test-{int(time.time() * 1000)}"
        with patch.object(routes, "_execute_openai_images_request", new=mock_img):
            for rid in (61, 62):
                r_id = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": rid,
                        "method": "tools/call",
                        "params": {
                            "name": "generate_image",
                            "arguments": {"prompt": "blue crane", "idempotency_key": idem_k},
                        },
                    },
                )
                self.assertEqual(r_id.status_code, 200)
                self.assertFalse(r_id.json()["result"].get("isError", False))
            self.assertEqual(mock_img.await_count, 1)

        # Valid call emits both text and structuredContent
        r_ok = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "list_models", "arguments": {"type": "image"}},
            },
        )
        res_ok = r_ok.json()["result"]
        self.assertFalse(res_ok.get("isError", False))
        self.assertIn("structuredContent", res_ok)
        self.assertEqual(res_ok["structuredContent"], json.loads(res_ok["content"][0]["text"]))

        # New parity tools: upload_media, upsample_image, upsample_video, edit_video
        tiny_png = _make_minimal_png(2, 2)
        png_b64 = "data:image/png;base64," + base64.b64encode(tiny_png).decode("ascii")
        with tempfile.TemporaryDirectory() as td:
            with patch.object(
                routes, "_get_media_uploads_dir", return_value=Path(td)
            ), patch.object(
                routes,
                "flow_upsample_image",
                new=AsyncMock(
                    return_value={
                        "mediaId": "m-img-1",
                        "resolution": "UPSAMPLE_IMAGE_RESOLUTION_2K",
                        "result": "https://img/2k.png",
                    }
                ),
            ) as mock_up_img, patch.object(
                routes,
                "flow_upsample_video",
                new=AsyncMock(
                    return_value={
                        "mediaId": "m-vid-2",
                        "sourceMediaId": "m-vid-1",
                        "resolution": "VIDEO_RESOLUTION_1080P",
                        "modelKey": "veo_3_1_upsampler_1080p",
                        "aspectRatio": "16:9",
                        "url": "https://vid/1080p.mp4",
                    }
                ),
            ) as mock_up_vid, patch.object(
                routes,
                "flow_edit_video",
                new=AsyncMock(
                    return_value={
                        "mediaId": "m-vid-3",
                        "sourceMediaId": "m-vid-1",
                        "modelKey": "macaron_cookie_edit",
                        "aspectRatio": "16:9",
                        "resolution": "VIDEO_RESOLUTION_720P",
                        "url": "https://vid/edited.mp4",
                    }
                ),
            ) as mock_edit_vid:
                r_up = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 70,
                        "method": "tools/call",
                        "params": {"name": "upload_media", "arguments": {"image": png_b64}},
                    },
                ).json()["result"]
                self.assertFalse(r_up.get("isError", False))
                self.assertTrue(r_up["structuredContent"]["id"].startswith("ref://"))
                self.assertEqual(r_up["structuredContent"]["mime_type"], "image/png")

                r_ui = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 71,
                        "method": "tools/call",
                        "params": {
                            "name": "upsample_image",
                            "arguments": {"media_id": "m-img-1", "resolution": "2k"},
                        },
                    },
                ).json()["result"]
                self.assertFalse(r_ui.get("isError", False))
                self.assertEqual(r_ui["structuredContent"]["mediaId"], "m-img-1")
                mock_up_img.assert_awaited_once()

                r_uv = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 72,
                        "method": "tools/call",
                        "params": {
                            "name": "upsample_video",
                            "arguments": {"media_id": "m-vid-1", "resolution": "1080p"},
                        },
                    },
                ).json()["result"]
                self.assertFalse(r_uv.get("isError", False))
                self.assertEqual(r_uv["structuredContent"]["url"], "https://vid/1080p.mp4")
                mock_up_vid.assert_awaited_once()

                r_ev = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 73,
                        "method": "tools/call",
                        "params": {
                            "name": "edit_video",
                            "arguments": {
                                "prompt": "add snow",
                                "media_id": "m-vid-1",
                                "resolution": "720p",
                            },
                        },
                    },
                ).json()["result"]
                self.assertFalse(r_ev.get("isError", False))
                self.assertEqual(r_ev["structuredContent"]["mediaId"], "m-vid-3")
                mock_edit_vid.assert_awaited_once()

        # generate_image propagates media_id into OpenAI data[] for zero-reupload chaining
        fake_payload = {
            "urls": ["https://img/gen1.png"],
            "media_ids": ["media-gen-uuid-1"],
        }
        with patch.object(
            routes,
            "_collect_non_stream_result",
            new=AsyncMock(return_value=json.dumps(fake_payload)),
        ):
            r_chain = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 74,
                    "method": "tools/call",
                    "params": {"name": "generate_image", "arguments": {"prompt": "red cube"}},
                },
            ).json()["result"]
            self.assertFalse(r_chain.get("isError", False))
            self.assertEqual(
                r_chain["structuredContent"]["data"][0]["media_id"],
                "media-gen-uuid-1",
            )


if __name__ == "__main__":
    unittest.main()
