"""Unit tests for graceful drain mode across GenerationQueueManager, admin API, and routes."""

import asyncio
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api import admin as admin_api
from src.api import routes as api_routes
from src.core.models import (
    ChatCompletionRequest,
    ChatMessage,
    GeminiContent,
    GeminiGenerateContentRequest,
)
from src.services.generation_handler import GenerationHandler
from src.services.generation_queue import (
    GenerationDrainingError,
    GenerationQueueManager,
)


def _fake_request():
    return types.SimpleNamespace(
        headers={},
        url=types.SimpleNamespace(scheme="https", netloc="flow.minpeter.internal"),
    )


class DrainQueueManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_drain_allows_in_flight_and_queued_to_finish_while_rejecting_new(self):
        mgr = GenerationQueueManager(
            image_concurrency=1,
            video_concurrency=1,
            max_depth=4,
            wait_timeout_seconds=5.0,
        )
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        completed = []

        async def worker(tag: str):
            async with mgr.acquire("image", request_id=tag):
                if tag == "active":
                    first_started.set()
                    await release_first.wait()
                else:
                    await asyncio.sleep(0.01)
                completed.append(tag)

        t_active = asyncio.create_task(worker("active"))
        await first_started.wait()

        t_queued = asyncio.create_task(worker("queued"))
        await asyncio.sleep(0)

        # Enable drain while 1 active + 1 queued are in flight.
        state = mgr.set_draining(
            True,
            reason="deploy abc1234",
            retry_after_seconds=7,
            max_duration_seconds=120,
        )
        self.assertTrue(state["enabled"])
        self.assertEqual(state["reason"], "deploy abc1234")
        self.assertEqual(state["retry_after_seconds"], 7)
        self.assertEqual(state["in_flight_total"], 2)
        self.assertFalse(state["ready_for_restart"])

        # Backwards compatibility: get_status() must still only have image/video lanes.
        self.assertEqual(set(mgr.get_status().keys()), {"image", "video"})

        # New reserve, ensure_not_draining, and direct request are rejected immediately.
        with self.assertRaises(GenerationDrainingError) as ctx_res:
            mgr.reserve("image")
        self.assertEqual(ctx_res.exception.retry_after_seconds, 7)

        with self.assertRaises(GenerationDrainingError) as ctx_chk:
            mgr.ensure_not_draining()
        self.assertEqual(ctx_chk.exception.retry_after_seconds, 7)

        with self.assertRaises(GenerationDrainingError) as ctx_dir:
            async with mgr.track_direct_request("audio_speech"):
                pass
        self.assertEqual(ctx_dir.exception.retry_after_seconds, 7)

        mid = mgr.get_drain_status()
        self.assertEqual(mid["total_rejected"], 3)
        self.assertEqual(mid["direct_total_rejected"], 1)
        self.assertEqual(mid["in_flight_total"], 2)
        self.assertFalse(mid["ready_for_restart"])

        # Let active + already-queued finish cleanly.
        release_first.set()
        await asyncio.gather(t_active, t_queued)
        self.assertEqual(completed, ["active", "queued"])

        done = mgr.get_drain_status()
        self.assertEqual(done["in_flight_total"], 0)
        self.assertTrue(done["ready_for_restart"])

        # Disabling drain immediately restores admission.
        off = mgr.set_draining(False)
        self.assertFalse(off["enabled"])
        async with mgr.acquire("image"):
            self.assertEqual(mgr.in_flight_total(), 1)
        self.assertEqual(mgr.in_flight_total(), 0)

    async def test_drain_auto_expires_after_max_duration(self):
        mgr = GenerationQueueManager(image_concurrency=1, video_concurrency=1)
        mgr.set_draining(True, reason="ttl-test", retry_after_seconds=5, max_duration_seconds=10)
        self.assertTrue(mgr.is_draining())

        # Simulate elapsed monotonic time past max_duration_seconds.
        mgr._drain_started_mono -= 11.0
        self.assertFalse(mgr.is_draining())
        status = mgr.get_drain_status()
        self.assertFalse(status["enabled"])
        self.assertIsNone(status["remaining_seconds"])

        # Admission works again after auto-expiry.
        async with mgr.track_direct_request("tts"):
            self.assertEqual(mgr.get_drain_status()["direct_active"], 1)
        self.assertEqual(mgr.get_drain_status()["direct_active"], 0)


class DrainAdminAndRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_admin_drain_and_queue_status_endpoints(self):
        mgr = GenerationQueueManager(image_concurrency=2, video_concurrency=1)
        with patch.object(admin_api, "generation_queue_manager", mgr):
            initial = await admin_api.get_drain_status(token="admin-tok")
            self.assertFalse(initial["drain"]["enabled"])
            self.assertTrue(initial["drain"]["ready_for_restart"])
            self.assertEqual(set(initial["generation_queue"].keys()), {"image", "video"})

            toggled = await admin_api.set_drain_mode(
                admin_api.DrainModeRequest(
                    enabled=True,
                    reason="ct119 rollout",
                    retry_after_seconds=6,
                    max_duration_seconds=300,
                ),
                token="admin-tok",
            )
            self.assertTrue(toggled["success"])
            self.assertTrue(toggled["drain"]["enabled"])
            self.assertEqual(toggled["drain"]["retry_after_seconds"], 6)

            q_status = await admin_api.get_queue_status(token="admin-tok")
            self.assertIn("drain", q_status)
            self.assertTrue(q_status["drain"]["enabled"])
            self.assertEqual(set(q_status["generation_queue"].keys()), {"image", "video"})

    async def test_openai_and_gemini_routes_return_503_retry_after_when_draining(self):
        mgr = GenerationQueueManager(image_concurrency=2, video_concurrency=1)
        mgr.set_draining(True, reason="deploy", retry_after_seconds=9)

        handler = MagicMock()
        handler.generation_queue = mgr
        handler.handle_generation = MagicMock()

        with patch.object(api_routes, "generation_handler", handler):
            # 1. OpenAI non-stream
            resp_non_stream = await api_routes.create_chat_completion(
                ChatCompletionRequest(
                    model="gemini-3.1-flash-image-landscape",
                    messages=[ChatMessage(role="user", content="hello")],
                    stream=False,
                ),
                _fake_request(),
                api_key="test-key",
            )
            self.assertEqual(resp_non_stream.status_code, 503)
            self.assertEqual(resp_non_stream.headers.get("Retry-After"), "9")
            body = json.loads(resp_non_stream.body.decode("utf-8"))
            self.assertEqual(body["error"]["code"], "server_draining")

            # 2. OpenAI stream=True must ALSO return HTTP 503 (not HTTP 200 SSE)
            resp_stream = await api_routes.create_chat_completion(
                ChatCompletionRequest(
                    model="gemini-3.1-flash-image-landscape",
                    messages=[ChatMessage(role="user", content="hello")],
                    stream=True,
                ),
                _fake_request(),
                api_key="test-key",
            )
            self.assertEqual(resp_stream.status_code, 503)
            self.assertEqual(resp_stream.headers.get("Retry-After"), "9")

            # 3. Gemini generateContent
            gem_req = GeminiGenerateContentRequest(
                contents=[GeminiContent(role="user", parts=[{"text": "hello"}])]
            )
            resp_gem = await api_routes.generate_content(
                "gemini-3.1-flash-image-landscape",
                gem_req,
                _fake_request(),
                api_key="test-key",
            )
            self.assertEqual(resp_gem.status_code, 503)
            self.assertEqual(resp_gem.headers.get("Retry-After"), "9")
            gem_body = json.loads(resp_gem.body.decode("utf-8"))
            self.assertEqual(gem_body["error"]["status"], "UNAVAILABLE")

            # 4. Gemini streamGenerateContent must ALSO return HTTP 503
            resp_gem_stream = await api_routes.stream_generate_content(
                "gemini-3.1-flash-image-landscape",
                gem_req,
                _fake_request(),
                alt="sse",
                api_key="test-key",
            )
            self.assertEqual(resp_gem_stream.status_code, 503)
            self.assertEqual(resp_gem_stream.headers.get("Retry-After"), "9")

        handler.handle_generation.assert_not_called()
        self.assertEqual(mgr.get_drain_status()["total_rejected"], 4)

    async def test_direct_media_endpoints_reject_when_draining_and_track_in_flight(self):
        mgr = GenerationQueueManager(image_concurrency=2, video_concurrency=1)
        started = asyncio.Event()
        release = asyncio.Event()

        token = types.SimpleNamespace(
            id=1,
            at="at-1",
            google_cookies="OSID=dummy",
            user_paygate_tier="PAYGATE_TIER_TWO",
            video_concurrency=-1,
        )

        async def slow_generate_audio(*args, **kwargs):
            started.set()
            await release.wait()
            return {
                "audio_bytes": b"RIFF0000WAVEfmt ",
                "format": "wav",
                "content_type": "audio/wav",
                "media_id": "tts-1",
                "voice": "Kore",
            }

        handler = types.SimpleNamespace(
            generation_queue=mgr,
            load_balancer=types.SimpleNamespace(
                select_token=AsyncMock(return_value=token),
                get_unavailable_reason=AsyncMock(return_value=None),
            ),
            token_manager=types.SimpleNamespace(
                ensure_valid_token=AsyncMock(return_value=token),
                ensure_project_exists=AsyncMock(return_value="proj-1"),
                persist_rotated_cookies=AsyncMock(),
            ),
            flow_client=types.SimpleNamespace(
                clear_request_fingerprint=MagicMock(),
                generate_audio=AsyncMock(side_effect=slow_generate_audio),
            ),
        )

        with patch.object(api_routes, "generation_handler", handler):
            # Start an in-flight TTS call BEFORE drain is enabled.
            in_flight_task = asyncio.create_task(
                api_routes.create_audio_speech(
                    api_routes.AudioSpeechRequest(input="hello world"),
                    api_key="test-key",
                )
            )
            await started.wait()

            # Enable drain while TTS is mid-flight.
            dr = mgr.set_draining(True, reason="deploy", retry_after_seconds=6)
            self.assertEqual(dr["direct_active"], 1)
            self.assertEqual(dr["in_flight_total"], 1)
            self.assertFalse(dr["ready_for_restart"])

            # Every direct media endpoint must reject new calls with 503 + Retry-After: 6
            # without touching load_balancer again.
            direct_calls = [
                api_routes.create_audio_speech(
                    api_routes.AudioSpeechRequest(input="second"),
                    api_key="test-key",
                ),
                api_routes.flow_upsample_video(
                    api_routes.FlowVideoUpsampleRequest(mediaId="vid-1"),
                    api_key="test-key",
                ),
                api_routes.flow_edit_video(
                    api_routes.FlowVideoEditRequest(prompt="stylize", mediaId="vid-1"),
                    api_key="test-key",
                ),
                api_routes.flow_upsample_image(
                    api_routes.FlowUpsampleRequest(mediaId="img-1"),
                    api_key="test-key",
                ),
                api_routes.flow_segment_image(
                    api_routes.FlowMediaToolRequest(mediaId="img-1"),
                    api_key="test-key",
                ),
                api_routes.flow_decompose_image_layers(
                    api_routes.FlowMediaToolRequest(mediaId="img-1"),
                    api_key="test-key",
                ),
                api_routes.flow_generate_svg(
                    api_routes.FlowSvgGenerateRequest(prompt="icon"),
                    api_key="test-key",
                ),
            ]
            for coro in direct_calls:
                with self.assertRaises(HTTPException) as ctx:
                    await coro
                self.assertEqual(ctx.exception.status_code, 503)
                self.assertEqual((ctx.exception.headers or {}).get("Retry-After"), "6")

            # Load balancer was called ONLY once (for the pre-drain in-flight TTS).
            self.assertEqual(handler.load_balancer.select_token.await_count, 1)

            # Finish the in-flight TTS call cleanly.
            release.set()
            resp = await in_flight_task
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("X-Flow-Media-Id"), "tts-1")

            after = mgr.get_drain_status()
            self.assertEqual(after["direct_active"], 0)
            self.assertEqual(after["in_flight_total"], 0)
            self.assertTrue(after["ready_for_restart"])
            self.assertEqual(after["direct_total_rejected"], len(direct_calls))

    async def test_generation_handler_handles_drain_error_from_queue_reserve(self):
        mgr = GenerationQueueManager(image_concurrency=1, video_concurrency=1)
        mgr.set_draining(True, reason="race-window", retry_after_seconds=8)

        handler = GenerationHandler(
            flow_client=MagicMock(),
            token_manager=MagicMock(),
            load_balancer=MagicMock(),
            db=MagicMock(),
            concurrency_manager=MagicMock(),
            proxy_manager=MagicMock(),
            generation_queue=mgr,
        )
        handler.db.add_request_log = AsyncMock()
        chunks = []
        async for chunk in handler.handle_generation(
            model="gemini-3.1-flash-image-landscape",
            prompt="a cat",
            stream=False,
        ):
            chunks.append(chunk)

        self.assertEqual(len(chunks), 1)
        payload = json.loads(chunks[0])
        self.assertEqual(payload["error"]["status_code"], 503)
        self.assertEqual(payload["error"]["retry_after"], 8)
        self.assertIn("draining", payload["error"]["message"].lower())


if __name__ == "__main__":
    unittest.main()
