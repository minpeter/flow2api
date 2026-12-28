"""Unit tests for PR #1 blind-spot hardening: SSRF/CGNAT/DNS pinning, media streaming, base64 caps, redaction, socks5h."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from src.api import homelab_media_routes, routes
from src.core.config import config
from src.core.logger import DebugLogger
from src.services.browser_captcha_personal import _create_proxy_auth_extension
from src.services.file_cache import FileCache


class TestSSRFAndDNSPinning(unittest.IsolatedAsyncioTestCase):
    def test_is_disallowed_remote_ip_blocks_cgnat_tailscale_and_mapped_ipv6(self):
        for blocked in (
            "100.64.0.1",
            "100.127.255.254",
            "::ffff:100.64.0.1",
            "::ffff:127.0.0.1",
            "10.10.10.46",
            "169.254.169.254",
            "127.0.0.1",
            "::1",
            "224.0.0.1",
            "0.0.0.0",
        ):
            self.assertTrue(
                routes._is_disallowed_remote_ip(blocked),
                f"Expected {blocked} to be blocked",
            )
        for allowed in ("93.184.216.34", "1.1.1.1", "2606:4700:4700::1111"):
            self.assertFalse(
                routes._is_disallowed_remote_ip(allowed),
                f"Expected {allowed} to be allowed",
            )

    async def test_validate_remote_media_url_returns_pinned_ips_and_blocks_cgnat(self):
        with self.assertRaises(HTTPException) as ctx:
            await routes._validate_remote_media_url("http://100.64.12.34/secret")
        self.assertEqual(ctx.exception.status_code, 400)

        with patch.object(
            routes.socket,
            "getaddrinfo",
            return_value=[
                (2, 1, 6, "", ("93.184.216.34", 443)),
                (2, 1, 6, "", ("100.64.0.5", 443)),
            ],
        ):
            with self.assertRaises(HTTPException) as ctx2:
                await routes._validate_remote_media_url("https://dual.example.com/a.png")
            self.assertEqual(ctx2.exception.status_code, 400)

        with patch.object(
            routes.socket,
            "getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
        ):
            ips = await routes._validate_remote_media_url("https://cdn.example.com/a.png")
            self.assertEqual(ips, ["93.184.216.34"])
            entries = routes._build_curl_resolve_entries(
                "https://cdn.example.com/a.png", ips
            )
            self.assertEqual(entries, ["cdn.example.com:443:93.184.216.34"])

    async def test_file_cache_download_blocks_cgnat_ssrf_before_network(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = FileCache(cache_dir=tmpdir)
            mock_session = MagicMock()
            mock_session.get = AsyncMock()
            cache._http_session = mock_session
            with self.assertRaises(HTTPException) as ctx:
                await cache.download_and_cache("http://100.64.0.10/admin", "image")
            self.assertEqual(ctx.exception.status_code, 400)
            mock_session.get.assert_not_awaited()


class TestBase64CapsAndAtomicTempFiles(unittest.IsolatedAsyncioTestCase):
    def test_gemini_source_video_enforces_max_video_upload_bytes(self):
        part = SimpleNamespace(
            inlineData=SimpleNamespace(
                mimeType="video/mp4",
                data="A" * (((routes.MAX_VIDEO_UPLOAD_BYTES * 4) // 3) + 64),
            )
        )
        contents = [SimpleNamespace(role="user", parts=[part])]
        with self.assertRaises(HTTPException) as ctx:
            routes._extract_source_videos_from_gemini_contents(contents)
        self.assertEqual(ctx.exception.status_code, 413)

    async def test_file_cache_streaming_base64_strict_and_capped(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = FileCache(cache_dir=tmpdir)
            raw = b"\x89PNG\r\n\x1a\n" + os.urandom(90000)
            encoded = base64.b64encode(raw).decode("ascii")
            # Insert linebreaks to verify whitespace handling across 64 KiB chunk boundaries
            wrapped = "\n".join(
                encoded[i : i + 76] for i in range(0, len(encoded), 76)
            )
            filename = await cache.cache_base64_image(wrapped)
            self.assertEqual((Path(tmpdir) / filename).read_bytes(), raw)

            # Strict mode rejects non-base64 garbage bytes
            with self.assertRaises(Exception):
                await cache.cache_base64_image("@@@@not-valid-base64!!!!")

            # Enforce byte cap
            with patch("src.services.file_cache._MAX_BASE64_IMAGE_BYTES", 1024):
                oversize_b64 = base64.b64encode(b"x" * 2048).decode("ascii")
                with self.assertRaises(Exception) as ctx:
                    await cache.cache_base64_image(oversize_b64)
                self.assertIn("exceeds maximum allowed size", str(ctx.exception))

    async def test_write_cached_content_concurrent_unique_temp_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = FileCache(cache_dir=tmpdir)
            target = Path(tmpdir) / "shared.mp4"
            payloads = [bytes([i % 256]) * 4096 for i in range(16)]
            await asyncio.gather(
                *[
                    asyncio.to_thread(cache._write_cached_content, target, p)
                    for p in payloads
                ]
            )
            final = target.read_bytes()
            self.assertIn(final, payloads)
            leftovers = [p for p in Path(tmpdir).iterdir() if ".part." in p.name]
            self.assertEqual(leftovers, [])


class TestVideoContentHeadAndStreamingRange(unittest.IsolatedAsyncioTestCase):
    async def test_local_tmp_head_does_not_read_file_and_range_streams_slice(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = FileCache(cache_dir=tmpdir)
            payload = bytes(range(100))
            (Path(tmpdir) / "clip.mp4").write_bytes(payload)

            fake_task = SimpleNamespace(
                task_id="vid_local_1",
                status="completed",
                result_urls=["http://localhost:8000/tmp/clip.mp4"],
            )
            fake_db = SimpleNamespace(get_task=AsyncMock(return_value=fake_task))
            fake_handler = SimpleNamespace(
                db=fake_db,
                token_manager=SimpleNamespace(db=fake_db),
                file_cache=cache,
            )
            orig_handler = routes.generation_handler
            routes.set_generation_handler(fake_handler)
            try:
                with patch.object(
                    routes,
                    "_read_local_tmp_cache_bytes",
                    new=AsyncMock(side_effect=AssertionError("must not read full file")),
                ):
                    head_resp = await routes.get_openai_video_content(
                        "vid_local_1",
                        raw_request=SimpleNamespace(method="HEAD", headers={}),
                        api_key="k",
                    )
                    self.assertEqual(head_resp.status_code, 200)
                    self.assertEqual(head_resp.headers.get("content-length"), "100")
                    self.assertEqual(head_resp.body, b"")

                    range_resp = await routes.get_openai_video_content(
                        "vid_local_1",
                        raw_request=SimpleNamespace(
                            method="GET", headers={"Range": "bytes=10-19"}
                        ),
                        api_key="k",
                    )
                    self.assertIsInstance(range_resp, StreamingResponse)
                    self.assertEqual(range_resp.status_code, 206)
                    self.assertEqual(
                        range_resp.headers.get("content-range"), "bytes 10-19/100"
                    )
                    body = b"".join([chunk async for chunk in range_resp.body_iterator])
                    self.assertEqual(body, payload[10:20])
            finally:
                routes.set_generation_handler(orig_handler)

    async def test_remote_get_forwards_range_and_streams_206(self):
        fake_task = SimpleNamespace(
            task_id="vid_remote_stream",
            status="completed",
            result_urls=["https://cdn.example.com/movie.mp4"],
        )
        fake_db = SimpleNamespace(get_task=AsyncMock(return_value=fake_task))
        fake_handler = SimpleNamespace(
            db=fake_db,
            token_manager=SimpleNamespace(db=fake_db),
            file_cache=None,
        )
        seen_kwargs = []
        closed = AsyncMock()

        async def _chunks():
            yield b"01234"
            yield b"56789"

        fake_resp = SimpleNamespace(
            status_code=206,
            headers={"Content-Range": "bytes 0-9/100", "Content-Length": "10"},
            aiter_content=lambda: _chunks(),
            aclose=closed,
        )

        async def _fake_get(url, **kwargs):
            seen_kwargs.append(kwargs)
            return fake_resp

        fake_session = SimpleNamespace(get=_fake_get)
        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            with (
                patch.object(routes, "_validate_remote_media_url", new=AsyncMock()),
                patch.object(
                    routes, "_get_shared_media_session", return_value=fake_session
                ),
            ):
                resp = await routes.get_openai_video_content(
                    "vid_remote_stream",
                    raw_request=SimpleNamespace(
                        method="GET", headers={"Range": "bytes=0-9"}
                    ),
                    api_key="k",
                )
                self.assertIsInstance(resp, StreamingResponse)
                self.assertEqual(resp.status_code, 206)
                self.assertEqual(resp.headers.get("content-range"), "bytes 0-9/100")
                self.assertEqual(seen_kwargs[0]["headers"]["Range"], "bytes=0-9")
                self.assertTrue(seen_kwargs[0]["stream"])
                body = b"".join([chunk async for chunk in resp.body_iterator])
                self.assertEqual(body, b"0123456789")
                closed.assert_awaited_once()
        finally:
            routes.set_generation_handler(orig_handler)


class TestLoggerRedactionAndSocks5h(unittest.TestCase):
    def test_debug_logger_redacts_set_cookie_json_secrets_and_error_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dl = DebugLogger.__new__(DebugLogger)
            dl.log_file = Path(tmpdir) / "debug.log"
            dl._setup_logger()
            try:
                with patch.object(
                    config,
                    "_config",
                    {
                        "debug": {
                            "enabled": True,
                            "log_requests": True,
                            "log_responses": True,
                            "mask_token": True,
                        }
                    },
                ):
                    dl.log_request(
                        method="POST",
                        url="https://flow.google.com/rpc",
                        headers={
                            "authorization": "Bearer ya29.SECRET_ACCESS_TOKEN_1234567890",
                            "Cookie": "SID=secret_sid_value_9999999; SAPISID=secret_sapisid_8888888",
                            "X-API-Key": "sk-secret-api-key-1234567890",
                        },
                        body={
                            "clientKey": "capsolver-secret-key-99999999",
                            "nested": {"access_token": "ya29.NESTED_SECRET_TOKEN_123456"},
                        },
                    )
                    dl.log_response(
                        status_code=200,
                        headers={
                            "Set-Cookie": "__Secure-next-auth.session-token=NEW_SUPER_SECRET_COOKIE_VALUE_1234; Path=/; HttpOnly",
                        },
                        body=json.dumps(
                            {
                                "access_token": "ya29.RESPONSE_SECRET_TOKEN_987654",
                                "ok": True,
                            }
                        ),
                    )
                    dl.log_error(
                        error_message="failed with Bearer ya29.ERR_TOKEN_1234567890123",
                        status_code=401,
                        response_text='{"refresh_token": "1//0g_SECRET_REFRESH_TOKEN_9999"}',
                    )
                text = dl.log_file.read_text(encoding="utf-8")
            finally:
                for h in list(dl.logger.handlers):
                    h.close()
                dl.logger.handlers.clear()

            for leaked in (
                "SECRET_ACCESS_TOKEN_1234567890",
                "secret_sid_value_9999999",
                "secret_sapisid_8888888",
                "sk-secret-api-key-1234567890",
                "capsolver-secret-key-99999999",
                "NESTED_SECRET_TOKEN_123456",
                "NEW_SUPER_SECRET_COOKIE_VALUE_1234",
                "RESPONSE_SECRET_TOKEN_987654",
                "ERR_TOKEN_1234567890123",
                "SECRET_REFRESH_TOKEN_9999",
            ):
                self.assertNotIn(leaked, text, f"Secret leaked into debug log: {leaked}")
            self.assertIn("Path=/", text)
            self.assertIn("HttpOnly", text)

    def test_socks5h_maps_to_socks5_in_browser_proxy_extension(self):
        ext_dir = _create_proxy_auth_extension(
            "socks5h", "127.0.0.1", "1080", "u", "p"
        )
        try:
            bg_js = (Path(ext_dir) / "background.js").read_text(encoding="utf-8")
            self.assertIn('scheme: "socks5"', bg_js)
        finally:
            import shutil

            shutil.rmtree(ext_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
