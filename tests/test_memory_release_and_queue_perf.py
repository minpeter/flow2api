"""Regression tests for large payload memory release, glibc heap trimming,
and clamped effective_queue_concurrency reporting."""

from __future__ import annotations

import base64
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.responses import JSONResponse

from src.api import routes
from src.core import memory_trim
from src.core.models import (
    ChatCompletionRequest,
    ChatMessage,
    GeminiContent,
    GeminiGenerateContentRequest,
    GeminiInlineData,
    GeminiPart,
)
from src.services.generation_handler import GenerationHandler
from src.services.generation_queue import GenerationQueueManager


class _FakeRawRequest:
    def __init__(self, *, headers=None, body: bytes = b""):
        self.headers = headers or {}
        self.url = SimpleNamespace(scheme="http", netloc="127.0.0.1:8000")
        self._body = body

    async def body(self) -> bytes:
        return self._body

    async def is_disconnected(self) -> bool:
        return False


class TestMemoryReleaseHelpers(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        routes._IDEMPOTENCY_CACHE.clear()
        routes._IDEMPOTENCY_INFLIGHT.clear()
        routes._GENERATION_RESULTS_CACHE.clear()

    def test_release_raw_request_body_respects_threshold(self):
        small = _FakeRawRequest(body=b"x" * 1024)
        self.assertEqual(routes._release_raw_request_body(small), 0)
        self.assertEqual(len(small._body), 1024)

        big = _FakeRawRequest(body=b"x" * 70000)
        self.assertEqual(routes._release_raw_request_body(big), 70000)
        self.assertEqual(big._body, b"")

    def test_release_large_gemini_and_openai_media_only_clears_oversized(self):
        small_b64 = base64.b64encode(b"tiny").decode("ascii")
        big_b64 = base64.b64encode(b"A" * 60000).decode("ascii")
        self.assertGreaterEqual(len(big_b64), routes._LARGE_PAYLOAD_RELEASE_THRESHOLD_BYTES)

        gem_req = GeminiGenerateContentRequest(
            contents=[
                GeminiContent(
                    role="user",
                    parts=[
                        GeminiPart(text="hello"),
                        GeminiPart(
                            inlineData=GeminiInlineData(mimeType="image/png", data=small_b64)
                        ),
                        GeminiPart(
                            inlineData=GeminiInlineData(mimeType="image/jpeg", data=big_b64)
                        ),
                    ],
                )
            ]
        )
        released = routes._release_large_gemini_request_media(gem_req)
        self.assertEqual(released, len(big_b64))
        self.assertEqual(gem_req.contents[0].parts[1].inlineData.data, small_b64)
        self.assertEqual(gem_req.contents[0].parts[2].inlineData.data, "")

        chat_req = ChatCompletionRequest(
            model="gemini-3.1-flash-image-landscape",
            messages=[
                ChatMessage(
                    role="user",
                    content=[
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{small_b64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{big_b64}"}},
                    ],
                )
            ],
        )
        released_chat = routes._release_large_openai_request_media(chat_req)
        self.assertGreaterEqual(released_chat, len(big_b64))
        self.assertIn(small_b64, chat_req.messages[0].content[0]["image_url"]["url"])
        self.assertEqual(chat_req.messages[0].content[1]["image_url"]["url"], "")

    async def test_run_with_idempotency_skips_factory_without_key_and_releases_before_exec(self):
        events = []

        def factory():
            events.append("factory")
            return {"big": "payload"}

        def on_hashed():
            events.append("released")

        async def executor():
            events.append("executor")
            return JSONResponse(content={"ok": True})

        resp = await routes._run_with_idempotency(
            "gemini_gen",
            _FakeRawRequest(),
            executor,
            request_payload_factory=factory,
            on_payload_hashed=on_hashed,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(events, ["released", "executor"])

    async def test_run_with_idempotency_hashes_before_release_and_detects_conflict(self):
        events = []
        state = {"data": "secret-payload-v1"}

        def factory():
            events.append("factory")
            return {"data": state["data"]}

        def on_hashed():
            events.append("released")
            state["data"] = ""

        async def executor():
            events.append(f"executor:{state['data']}")
            return JSONResponse(content={"ok": True})

        with patch.object(routes, "_get_idempotency_db", return_value=None):
            r1 = await routes._run_with_idempotency(
                "gemini_gen",
                _FakeRawRequest(headers={"Idempotency-Key": "k-mem-1"}),
                executor,
                request_payload_factory=factory,
                on_payload_hashed=on_hashed,
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(events, ["factory", "released", "executor:"])

            # Same key + different payload must still trigger 409 Conflict
            state["data"] = "different-payload-v2"
            r2 = await routes._run_with_idempotency(
                "gemini_gen",
                _FakeRawRequest(headers={"Idempotency-Key": "k-mem-1"}),
                executor,
                request_payload_factory=factory,
                on_payload_hashed=on_hashed,
            )
            self.assertEqual(r2.status_code, 409)

    async def test_generate_content_releases_large_inputs_before_generation_without_model_dump(self):
        raw_img = b"\xff\xd8\xff\xe0" + (b"\x11" * 60000)
        big_b64 = base64.b64encode(raw_img).decode("ascii")
        req = GeminiGenerateContentRequest(
            contents=[
                GeminiContent(
                    role="user",
                    parts=[
                        GeminiPart(text="draw a cat"),
                        GeminiPart(
                            inlineData=GeminiInlineData(mimeType="image/jpeg", data=big_b64)
                        ),
                    ],
                )
            ]
        )
        raw_req = _FakeRawRequest(body=b"{" + b"x" * 90000 + b"}")

        observed = {}

        async def fake_collect(model, prompt, images, **kwargs):
            observed["images_count"] = len(images or [])
            observed["img0_len"] = len(images[0]) if images else 0
            observed["req_inline_after_release"] = req.contents[0].parts[1].inlineData.data
            observed["raw_body_after_release"] = raw_req._body
            return json.dumps(
                {
                    "id": "chatcmpl-test",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            )

        with (
            patch.object(routes, "_check_generation_drain", return_value=None),
            patch.object(routes, "_collect_non_stream_result", side_effect=fake_collect),
            patch.object(
                GeminiGenerateContentRequest,
                "model_dump",
                side_effect=AssertionError("model_dump should not be called without Idempotency-Key"),
            ),
        ):
            resp = await routes.generate_content(
                "gemini-3.1-flash-image-landscape",
                req,
                raw_req,
                api_key="test-key",
            )

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(observed["images_count"], 1)
        self.assertEqual(observed["img0_len"], len(raw_img))
        self.assertEqual(observed["req_inline_after_release"], "")
        self.assertEqual(observed["raw_body_after_release"], b"")


class TestMemoryTrimHelper(unittest.TestCase):
    def test_maybe_trim_throttles_and_respects_force(self):
        calls = []

        def fake_trim(pad: int) -> int:
            calls.append(pad)
            return 1

        orig_last = memory_trim._LAST_TRIM_MONO
        try:
            memory_trim._LAST_TRIM_MONO = 0.0
            with patch.object(memory_trim, "_resolve_malloc_trim", return_value=fake_trim):
                self.assertTrue(
                    memory_trim.maybe_trim_process_memory(
                        min_interval_seconds=60.0, run_gc=False
                    )
                )
                # Throttled within window
                self.assertFalse(
                    memory_trim.maybe_trim_process_memory(
                        min_interval_seconds=60.0, run_gc=False
                    )
                )
                # Forced bypasses throttle and cancels pending trailing timer
                self.assertTrue(
                    memory_trim.maybe_trim_process_memory(
                        min_interval_seconds=60.0, run_gc=False, force=True
                    )
                )
            self.assertEqual(calls, [0, 0])
            self.assertIsNone(memory_trim._TRAILING_TIMER)
        finally:
            with memory_trim._TRIM_LOCK:
                memory_trim._cancel_trailing_timer_locked()
            memory_trim._LAST_TRIM_MONO = orig_last

    def test_maybe_trim_coalesces_single_trailing_trim_after_burst(self):
        import time as _time

        calls = []

        def fake_trim(pad: int) -> int:
            calls.append(pad)
            return 1

        orig_last = memory_trim._LAST_TRIM_MONO
        try:
            memory_trim._LAST_TRIM_MONO = 0.0
            with patch.object(memory_trim, "_resolve_malloc_trim", return_value=fake_trim):
                self.assertTrue(
                    memory_trim.maybe_trim_process_memory(
                        min_interval_seconds=0.12, run_gc=False
                    )
                )
                # Multiple throttled calls during concurrent burst coalesce into ONE trailing trim
                self.assertFalse(
                    memory_trim.maybe_trim_process_memory(
                        min_interval_seconds=0.12, run_gc=False
                    )
                )
                self.assertFalse(
                    memory_trim.maybe_trim_process_memory(
                        min_interval_seconds=0.12, run_gc=False
                    )
                )
                self.assertEqual(calls, [0])
                deadline = _time.monotonic() + 1.5
                while len(calls) < 2 and _time.monotonic() < deadline:
                    _time.sleep(0.02)
            self.assertEqual(calls, [0, 0])
        finally:
            with memory_trim._TRIM_LOCK:
                memory_trim._cancel_trailing_timer_locked()
            memory_trim._LAST_TRIM_MONO = orig_last


class TestEffectiveQueueConcurrencyTrace(unittest.IsolatedAsyncioTestCase):
    async def test_perf_trace_effective_queue_concurrency_clamped_to_lane_max(self):
        qm = GenerationQueueManager(image_concurrency=6, video_concurrency=4)
        captured_perf = {}

        class _DummyFlowClient:
            def clear_request_fingerprint(self):
                pass

        class _DummyLB:
            async def count_eligible_tokens(self, **kwargs):
                return 4  # 4 * 2 = 8 > lane max_concurrency=6

        class _DummyTM:
            db = None

        handler = GenerationHandler.__new__(GenerationHandler)
        handler.flow_client = _DummyFlowClient()
        handler.load_balancer = _DummyLB()
        handler.token_manager = _DummyTM()
        handler.db = None
        handler.generation_queue = qm
        handler.file_cache = None

        async def fake_attempts(**kwargs):
            captured_perf.update(kwargs["perf_trace"])
            yield json.dumps({"ok": True})

        handler._run_generation_attempts = fake_attempts
        handler._create_generation_result = lambda: {}
        handler._create_response_state = lambda: {}
        handler._log_request = lambda **kwargs: None

        async def _noop_async(*args, **kwargs):
            return None

        handler._log_request = _noop_async
        handler._update_request_log_progress = _noop_async

        chunks = []
        async for ch in handler.handle_generation(
            model="gemini-3.1-flash-image-landscape",
            prompt="test",
            images=None,
            stream=False,
        ):
            chunks.append(ch)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(captured_perf.get("eligible_tokens"), 4)
        self.assertEqual(captured_perf.get("effective_queue_concurrency"), 6)


if __name__ == "__main__":
    unittest.main()
