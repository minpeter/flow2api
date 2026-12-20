"""Unit tests for Track F1 latent bug audit fixes in routes.py, admin.py, and main.py."""

import ast
import asyncio
import contextvars
import gc
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response

from src.api import admin as admin_api
from src.api import routes
from src.core.config import config
from src.core.database import Database
from src.core.models import Task, Token
from src.services.generation_queue import GenerationQueueManager


class _FakeReq:
    def __init__(self, headers=None, method="POST", body_bytes=b""):
        self.headers = dict(headers or {})
        self.method = method
        self._body = body_bytes
        self.url = SimpleNamespace(scheme="http")

    async def body(self):
        return self._body


class TestAuditIdempotencyLifecycle(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._orig_handler = routes.generation_handler
        routes.set_generation_handler(None)
        routes._IDEMPOTENCY_CACHE.clear()
        routes._IDEMPOTENCY_INFLIGHT.clear()
        routes._GENERATION_RESULTS_CACHE.clear()

    def tearDown(self):
        routes.set_generation_handler(self._orig_handler)
        routes._IDEMPOTENCY_CACHE.clear()
        routes._IDEMPOTENCY_INFLIGHT.clear()
        routes._GENERATION_RESULTS_CACHE.clear()

    async def test_f_p0_4_leader_cancelled_wakes_coalesced_follower_and_cleans_inflight(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_executor():
            started.set()
            await release.wait()
            return JSONResponse(status_code=200, content={"ok": True})

        req1 = _FakeReq(headers={"Idempotency-Key": "cancel-key-1"})
        req2 = _FakeReq(headers={"Idempotency-Key": "cancel-key-1"})

        leader = asyncio.create_task(
            routes._run_with_idempotency(
                "test_scope", req1, slow_executor, request_payload={"p": 1}
            )
        )
        await started.wait()

        follower = asyncio.create_task(
            routes._run_with_idempotency(
                "test_scope", req2, slow_executor, request_payload={"p": 1}
            )
        )
        await asyncio.sleep(0.02)
        self.assertIn("test_scope:cancel-key-1", routes._IDEMPOTENCY_INFLIGHT)

        leader.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await leader

        # Follower must wake immediately with CancelledError instead of deadlocking forever
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(follower, timeout=1.0)

        self.assertNotIn("test_scope:cancel-key-1", routes._IDEMPOTENCY_INFLIGHT)

    async def test_f_p0_4_unretrieved_future_exception_not_logged_when_no_waiters(self):
        loop = asyncio.get_running_loop()
        unhandled = []
        orig_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, ctx: unhandled.append(ctx))
        try:
            async def failing_executor():
                raise RuntimeError("boom")

            req = _FakeReq(headers={"Idempotency-Key": "no-waiter-err"})
            with self.assertRaises(RuntimeError):
                await routes._run_with_idempotency(
                    "test_scope", req, failing_executor, request_payload={"x": 1}
                )
            gc.collect()
            await asyncio.sleep(0)
            self.assertEqual(unhandled, [])
        finally:
            loop.set_exception_handler(orig_handler)

    async def test_f_p1_1_l2_sqlite_toctou_coalesces_concurrent_requests(self):
        db_lookup_started = asyncio.Event()
        allow_db_return = asyncio.Event()
        db_calls = 0
        exec_calls = 0

        class SlowMissDB:
            async def get_idempotency_record(self, cache_key):
                nonlocal db_calls
                db_calls += 1
                db_lookup_started.set()
                await allow_db_return.wait()
                return None

            async def upsert_idempotency_record(self, **kwargs):
                return None

        async def executor():
            nonlocal exec_calls
            exec_calls += 1
            return JSONResponse(status_code=200, content={"id": "vid_1", "run": exec_calls})

        fake_handler = SimpleNamespace(db=SlowMissDB(), token_manager=None)
        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            req_a = _FakeReq(headers={"Idempotency-Key": "toctou-key"})
            req_b = _FakeReq(headers={"Idempotency-Key": "toctou-key"})

            task_a = asyncio.create_task(
                routes._run_with_idempotency(
                    "videos_create", req_a, executor, request_payload={"prompt": "cat"}
                )
            )
            await db_lookup_started.wait()

            # B arrives while A is suspended inside await db.get_idempotency_record(...)
            task_b = asyncio.create_task(
                routes._run_with_idempotency(
                    "videos_create", req_b, executor, request_payload={"prompt": "cat"}
                )
            )
            await asyncio.sleep(0.02)
            allow_db_return.set()

            resp_a, resp_b = await asyncio.gather(task_a, task_b)
            self.assertEqual(exec_calls, 1)
            self.assertEqual(db_calls, 1)
            self.assertEqual(resp_a.status_code, 200)
            self.assertEqual(resp_b.status_code, 200)
            self.assertEqual(resp_b.headers.get("X-Idempotent-Replay"), "true")
            self.assertEqual(json.loads(resp_a.body), json.loads(resp_b.body))
        finally:
            routes.set_generation_handler(orig_handler)

    async def test_f_p1_1_l2_promotion_preserves_remaining_ttl(self):
        remaining = 12.0
        req_payload = {"prompt": "ttl test"}
        req_hash = await routes._compute_idempotency_request_hash(
            "chat", req_payload, None
        )

        class HitDB:
            async def get_idempotency_record(self, cache_key):
                return {
                    "cache_key": cache_key,
                    "request_hash": req_hash,
                    "status_code": 200,
                    "response_body": {"id": "c1"},
                    "expires_at": time.time() + remaining,
                }

        fake_handler = SimpleNamespace(db=HitDB(), token_manager=None)
        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            req = _FakeReq(headers={"Idempotency-Key": "ttl-key"})
            before = time.monotonic()
            resp = await routes._run_with_idempotency(
                "chat", req, AsyncMock(), request_payload=req_payload
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("X-Idempotent-Replay"), "true")
            entry = routes._IDEMPOTENCY_CACHE["chat:ttl-key"]
            self.assertGreaterEqual(len(entry), 5)
            expires_at_mono = entry[4]
            self.assertLessEqual(expires_at_mono - before, remaining + 1.0)

            # Should NOT expire after 5s, MUST expire after 15s (not 3600s)
            routes._prune_idempotency_caches(before + 5.0)
            self.assertIn("chat:ttl-key", routes._IDEMPOTENCY_CACHE)
            routes._prune_idempotency_caches(before + 15.0)
            self.assertNotIn("chat:ttl-key", routes._IDEMPOTENCY_CACHE)
        finally:
            routes.set_generation_handler(orig_handler)

    async def test_f_p2_3_partial_image_batch_not_cached_and_headers_propagated(self):
        # 1) Partial image batch (n=6 -> batch 1 yields 4 images, batch 2 fails) must NOT cache
        batch_call = {"count": 0}

        async def fake_collect(model, prompt, images, **kwargs):
            batch_call["count"] += 1
            if batch_call["count"] == 1:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "\n".join(
                                        f"![img{i}](https://cdn.example.com/i{i}.png)"
                                        for i in range(4)
                                    )
                                }
                            }
                        ]
                    }
                )
            if batch_call["count"] == 2:
                return json.dumps({"error": {"message": "upstream 503", "type": "server_error"}})
            # Retry succeeds with full 4 + 2 images
            cnt = kwargs.get("count", 4)
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "\n".join(
                                    f"![img{i}](https://cdn.example.com/retry_{batch_call['count']}_{i}.png)"
                                    for i in range(cnt)
                                )
                            }
                        }
                    ]
                }
            )

        req = _FakeReq(headers={"Idempotency-Key": "partial-img-key"})
        with (
            patch.object(routes, "_check_generation_drain", return_value=None),
            patch.object(routes, "_collect_non_stream_result", new=fake_collect),
        ):
            async def run_images():
                return await routes._execute_openai_images_request(
                    raw_model="gemini-3.1-flash-image-landscape",
                    prompt="a lighthouse",
                    images=[],
                    n=6,
                    size=None,
                    quality=None,
                    response_format="url",
                    thinking_level=None,
                    aspect_ratio_explicit=None,
                    raw_request=req,
                )

            r1 = await routes._run_with_idempotency(
                "images_gen", req, run_images, request_payload={"n": 6, "prompt": "a lighthouse"}
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(len(json.loads(r1.body)["data"]), 4)
            self.assertNotIn("images_gen:partial-img-key", routes._IDEMPOTENCY_CACHE)

            # Retry with same Idempotency-Key re-executes and returns all 6 images
            r2 = await routes._run_with_idempotency(
                "images_gen", req, run_images, request_payload={"n": 6, "prompt": "a lighthouse"}
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(len(json.loads(r2.body)["data"]), 6)
            self.assertIn("images_gen:partial-img-key", routes._IDEMPOTENCY_CACHE)

        # 2) Coalesced waiter on non-2xx (429) receives Retry-After & NO X-Idempotent-Replay
        started = asyncio.Event()
        release = asyncio.Event()

        async def rate_limited_exec():
            started.set()
            await release.wait()
            return JSONResponse(
                status_code=429,
                content={"error": {"message": "rate limited"}},
                headers={
                    "Retry-After": "42",
                    "X-Flow-Next-Recovery-At": "2026-01-01T00:00:00Z",
                },
            )

        req_l = _FakeReq(headers={"Idempotency-Key": "rl-429-key"})
        req_f = _FakeReq(headers={"Idempotency-Key": "rl-429-key"})
        t1 = asyncio.create_task(
            routes._run_with_idempotency("chat", req_l, rate_limited_exec, request_payload={"a": 1})
        )
        await started.wait()
        t2 = asyncio.create_task(
            routes._run_with_idempotency("chat", req_f, rate_limited_exec, request_payload={"a": 1})
        )
        await asyncio.sleep(0.02)
        release.set()
        resp1, resp2 = await asyncio.gather(t1, t2)
        self.assertEqual(resp1.status_code, 429)
        self.assertEqual(resp2.status_code, 429)
        self.assertEqual(resp2.headers.get("retry-after"), "42")
        self.assertEqual(resp2.headers.get("x-flow-next-recovery-at"), "2026-01-01T00:00:00Z")
        self.assertIsNone(resp2.headers.get("x-idempotent-replay"))


class TestAuditDirectFlowAndProxyUrl(unittest.IsolatedAsyncioTestCase):
    async def test_f_p0_7_finalize_direct_flow_call_signatures_and_logging(self):
        record_success_calls = []
        risk_calls = []

        class StrictTokenManager:
            async def persist_rotated_cookies(self, token):
                return None

            async def record_usage(self, token_id: int, is_video: bool = False):
                return None

            async def record_success(self, token_id: int):
                record_success_calls.append(token_id)

        class StrictLoadBalancer:
            def record_generation_success(self, token_id: int, scope: str = "image", model=None):
                return None

            def mark_risk_cooldown(self, token_id: int, scope: str, seconds=None):
                risk_calls.append((token_id, scope))

        handler = SimpleNamespace(
            token_manager=StrictTokenManager(),
            load_balancer=StrictLoadBalancer(),
        )
        token = SimpleNamespace(id=77)

        # Success path: calls record_success(77) without is_video=
        await routes._finalize_direct_flow_call(handler, token, is_video=True, model="veo")
        self.assertEqual(record_success_calls, [77])

        # Risk error path: passes scope="video" or "image"
        risk_exc = RuntimeError("PUBLIC_ERROR_UNUSUAL_ACTIVITY")
        with patch.object(
            routes.GenerationHandler, "_is_quota_exhausted_error", return_value=False
        ), patch.object(
            routes.GenerationHandler, "_is_unusual_activity_error", return_value=True
        ):
            await routes._finalize_direct_flow_call(
                handler, token, is_video=True, model="veo", exc=risk_exc
            )
            await routes._finalize_direct_flow_call(
                handler, token, is_video=False, model="img", exc=risk_exc
            )
        self.assertEqual(risk_calls, [(77, "video"), (77, "image")])

        # Unexpected exception is logged instead of silently swallowed
        broken_tm = SimpleNamespace(
            persist_rotated_cookies=AsyncMock(side_effect=RuntimeError("cookie-write-boom")),
            record_usage=AsyncMock(return_value=None),
            record_success=AsyncMock(side_effect=RuntimeError("db-boom")),
        )
        broken_handler = SimpleNamespace(token_manager=broken_tm, load_balancer=None)
        with patch.object(routes.debug_logger, "log_warning") as mock_warn:
            await routes._finalize_direct_flow_call(broken_handler, token, is_video=False)
            self.assertGreaterEqual(mock_warn.call_count, 2)

    async def test_f_p2_6_upsample_and_edit_video_pass_proxy_url_on_success(self):
        egress_calls = []

        class FakeEgressMgr:
            def record_generation_success(self, token_id, *, proxy_url=None):
                egress_calls.append((token_id, proxy_url))

        fake_token = SimpleNamespace(
            id=5,
            at="at-tok",
            user_paygate_tier="PAYGATE_TIER_ONE",
            video_concurrency=1,
            google_cookies="SID=1",
            proxy_url="http://slot1:pass@proxy.local:8080",
        )
        fake_flow = SimpleNamespace(
            clear_request_fingerprint=MagicMock(),
            upsample_video=AsyncMock(return_value={"op": "1"}),
            generate_video_edit=AsyncMock(return_value={"op": "2"}),
        )
        fake_handler = SimpleNamespace(
            flow_client=fake_flow,
            token_manager=SimpleNamespace(persist_rotated_cookies=AsyncMock()),
            load_balancer=SimpleNamespace(mark_risk_cooldown=MagicMock()),
            egress_failover_manager=FakeEgressMgr(),
            poll_video_operation_result=AsyncMock(
                return_value={"media_id": "m-out", "video_url": "https://cdn.example.com/v.mp4"}
            ),
            generation_queue=None,
        )

        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            with patch.object(
                routes,
                "_select_flow_video_tool_context",
                new=AsyncMock(return_value=(fake_handler, fake_token, "proj-1")),
            ):
                up_req = routes.FlowVideoUpsampleRequest(
                    mediaId="m-src", resolution="1080p", aspectRatio="16:9"
                )
                await routes.flow_upsample_video(up_req, api_key="k")

                edit_req = routes.FlowVideoEditRequest(
                    prompt="add rain", mediaId="m-src", resolution="720p"
                )
                await routes.flow_edit_video(edit_req, api_key="k")

            self.assertEqual(
                egress_calls,
                [
                    (5, "http://slot1:pass@proxy.local:8080"),
                    (5, "http://slot1:pass@proxy.local:8080"),
                ],
            )
        finally:
            routes.set_generation_handler(orig_handler)


class TestAuditStreamingAclosing(unittest.IsolatedAsyncioTestCase):
    async def test_f_p1_2_gemini_stream_early_error_closes_underlying_generator_deterministically(self):
        closed = False
        cv = contextvars.ContextVar("test_gemini_aclosing_cv", default="unset")
        reset_ok = False

        async def fake_handle_generation(**kwargs):
            nonlocal closed, reset_ok
            tok = cv.set("inside")
            try:
                yield 'data: {"error": {"message": "upstream fail", "code": 502}}\n\n'
                yield 'data: {"choices": [{"delta": {"content": "unreachable"}}]}\n\n'
            finally:
                cv.reset(tok)
                reset_ok = True
                closed = True

        fake_handler = SimpleNamespace(handle_generation=fake_handle_generation)
        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        try:
            normalized = routes.NormalizedGenerationRequest(
                model="gemini-3.1-flash-image-landscape",
                prompt="hello",
                images=[],
            )
            chunks = []
            async for chunk in routes._iterate_gemini_stream(
                normalized, response_model="gemini-3.1-flash-image"
            ):
                chunks.append(chunk)

            # Closed deterministically BEFORE GC runs
            self.assertEqual(len(chunks), 1)
            self.assertIn("upstream fail", chunks[0])
            self.assertTrue(closed)
            self.assertTrue(reset_ok)
            self.assertEqual(cv.get(), "unset")
        finally:
            routes.set_generation_handler(orig_handler)


class TestAuditVideoLifecycleAndPagination(unittest.IsolatedAsyncioTestCase):
    async def test_f_p1_6_shutdown_active_video_jobs_cancels_and_clears(self):
        cancelled_flag = False

        async def hanging_job():
            nonlocal cancelled_flag
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled_flag = True
                raise

        t = asyncio.create_task(hanging_job())
        await asyncio.sleep(0)
        routes._ACTIVE_VIDEO_JOBS["video_shut_1"] = t
        routes._ACTIVE_VIDEO_JOB_META["video_shut_1"] = {"operation_ids": ["op_shut_1"]}
        try:
            count = await routes.shutdown_active_video_jobs(timeout=2.0)
            self.assertEqual(count, 1)
            self.assertTrue(t.cancelled())
            self.assertTrue(cancelled_flag)
            self.assertNotIn("video_shut_1", routes._ACTIVE_VIDEO_JOBS)
            self.assertNotIn("video_shut_1", routes._ACTIVE_VIDEO_JOB_META)
        finally:
            routes._ACTIVE_VIDEO_JOBS.pop("video_shut_1", None)
            routes._ACTIVE_VIDEO_JOB_META.pop("video_shut_1", None)

    def test_f_p1_6_main_lifespan_shuts_down_video_jobs_before_closing_sessions_and_db(self):
        src = Path("src/main.py").read_text(encoding="utf-8")
        idx_vid = src.index("routes.shutdown_active_video_jobs()")
        idx_http = src.index("routes.close_http_sessions()")
        idx_db = src.index("db.close()")
        self.assertLess(idx_vid, idx_http)
        self.assertLess(idx_vid, idx_db)

    async def test_f_p1_6_delete_video_cancels_and_awaits_bg_before_upstream_and_db_delete(self):
        events = []

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "vid_del.db"))
            await db.init_db()
            try:
                tok_id = await db.add_token(Token(st="st-1", email="u@example.com"))
                await db.create_task(
                    Task(
                        task_id="video_race_1",
                        token_id=tok_id,
                        model="omni-1.2-flash-landscape",
                        prompt="race",
                        status="in_progress",
                        progress=25,
                        scene_id="internal_op_999",
                    )
                )
                # Duplicate internal op row in tasks table
                await db.create_task(
                    Task(
                        task_id="internal_op_999",
                        token_id=tok_id,
                        model="omni-1.2-flash-landscape",
                        prompt="race",
                        status="processing",
                        progress=25,
                    )
                )

                async def racing_bg():
                    try:
                        await asyncio.sleep(60)
                    except asyncio.CancelledError:
                        events.append("bg_cancelled")
                        await db.update_task(
                            "video_race_1",
                            status="failed",
                            error_message="Video job cancelled",
                            completed_at=time.time(),
                        )
                        raise

                async def fake_cancel(op_id, **kwargs):
                    events.append(f"upstream_cancel:{op_id}")
                    return {"cancelled": True}

                fake_handler = SimpleNamespace(
                    db=db,
                    token_manager=SimpleNamespace(db=db),
                    flow_client=SimpleNamespace(cancel_media_generation=fake_cancel),
                )
                orig_handler = routes.generation_handler
                routes.set_generation_handler(fake_handler)
                bg = asyncio.create_task(racing_bg())
                await asyncio.sleep(0)
                routes._ACTIVE_VIDEO_JOBS["video_race_1"] = bg
                routes._ACTIVE_VIDEO_JOB_META["video_race_1"] = {
                    "operation_ids": ["internal_op_999"],
                    "token_id": tok_id,
                    "project_id": "proj-1",
                }
                try:
                    res = await routes.delete_openai_video("video_race_1", api_key="k")
                    self.assertTrue(res["deleted"])
                    self.assertTrue(res["upstream_cancelled"])
                    # bg MUST be cancelled & awaited BEFORE upstream cancel runs
                    self.assertEqual(events, ["bg_cancelled", "upstream_cancel:internal_op_999"])
                    self.assertTrue(bg.done())
                    # Both video_race_1 AND internal_op_999 must be gone from DB
                    self.assertIsNone(await db.get_task("video_race_1"))
                    self.assertIsNone(await db.get_task("internal_op_999"))
                finally:
                    routes.set_generation_handler(orig_handler)
                    routes._ACTIVE_VIDEO_JOBS.pop("video_race_1", None)
                    routes._ACTIVE_VIDEO_JOB_META.pop("video_race_1", None)
            finally:
                await db.close()

    async def test_f_p1_6_list_videos_filters_non_video_rows_and_limit_100_has_more(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "vid_list.db"))
            await db.init_db()
            try:
                tok_id = await db.add_token(Token(st="st-p", email="p@example.com"))
                # Insert 101 video_* rows interspersed with internal op_* rows
                for i in range(101):
                    await db.create_task(
                        Task(
                            task_id=f"video_{i:04d}",
                            token_id=tok_id,
                            model="omni-1.2-flash-landscape",
                            prompt=f"p{i}",
                            status="completed",
                            progress=100,
                        )
                    )
                    if i % 25 == 0:
                        await db.create_task(
                            Task(
                                task_id=f"operations/internal_{i}",
                                token_id=tok_id,
                                model="omni-1.2-flash-landscape",
                                prompt=f"op{i}",
                                status="processing",
                                progress=10,
                            )
                        )

                fake_handler = SimpleNamespace(db=db, token_manager=SimpleNamespace(db=db))
                orig_handler = routes.generation_handler
                routes.set_generation_handler(fake_handler)
                try:
                    page1 = await routes.list_openai_videos(
                        limit=100, after=None, order="desc", api_key="k"
                    )
                    self.assertEqual(len(page1["data"]), 100)
                    self.assertTrue(page1["has_more"])
                    self.assertTrue(
                        all(item["id"].startswith("video_") for item in page1["data"])
                    )

                    # Second page using last_id cursor has the remaining 1 video item
                    page2 = await routes.list_openai_videos(
                        limit=100, after=page1["last_id"], order="desc", api_key="k"
                    )
                    self.assertEqual(len(page2["data"]), 1)
                    self.assertFalse(page2["has_more"])
                    self.assertEqual(page2["data"][0]["id"], "video_0000")
                finally:
                    routes.set_generation_handler(orig_handler)
            finally:
                await db.close()


class TestAuditSSRFAndHeadVideoContent(unittest.IsolatedAsyncioTestCase):
    async def test_f_p1_7_retrieve_image_data_blocks_ssrf_redirect_and_caps_hops(self):
        called_urls = []

        async def fake_get(url, **kwargs):
            called_urls.append((url, kwargs.get("allow_redirects")))
            if url == "https://public.example.com/start.png":
                return SimpleNamespace(
                    status_code=302,
                    headers={"Location": "http://127.0.0.1:8080/internal-secret"},
                    content=b"",
                )
            if url == "https://public.example.com/hop1.png":
                return SimpleNamespace(
                    status_code=302,
                    headers={"Location": "https://cdn.example.com/final.png"},
                    content=b"",
                )
            if url == "https://cdn.example.com/final.png":
                return SimpleNamespace(status_code=200, headers={}, content=b"\x89PNGDATA")
            if url.startswith("https://public.example.com/loop"):
                return SimpleNamespace(
                    status_code=302,
                    headers={"Location": "https://public.example.com/loop-next"},
                    content=b"",
                )
            raise AssertionError(f"Unexpected URL fetched: {url}")

        fake_session = SimpleNamespace(get=fake_get)
        orig_handler = routes.generation_handler
        routes.set_generation_handler(SimpleNamespace(file_cache=None))
        try:
            async def fake_addrinfo(host, port, type=None):
                if host in {"public.example.com", "cdn.example.com"}:
                    return [(2, 1, 6, "", ("93.184.216.34", port))]
                raise OSError(f"unexpected DNS lookup for {host}")

            with (
                patch.object(routes, "_get_shared_media_session", return_value=fake_session),
                patch.object(routes.socket, "getaddrinfo", side_effect=lambda h, p, type=None: [(2, 1, 6, "", ("93.184.216.34", p))]),
            ):
                # 1) Redirect to 127.0.0.1 blocked with 400 and never fetched
                with self.assertRaises(HTTPException) as ctx:
                    await routes.retrieve_image_data("https://public.example.com/start.png")
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertEqual(
                    called_urls, [("https://public.example.com/start.png", False)]
                )

                # 2) Valid public -> public redirect succeeds
                called_urls.clear()
                data = await routes.retrieve_image_data("https://public.example.com/hop1.png")
                self.assertEqual(data, b"\x89PNGDATA")
                self.assertEqual(len(called_urls), 2)
                self.assertTrue(all(ar is False for _, ar in called_urls))

                # 3) Too many redirects -> 502
                with self.assertRaises(HTTPException) as ctx2:
                    await routes.retrieve_image_data("https://public.example.com/loop")
                self.assertEqual(ctx2.exception.status_code, 502)
        finally:
            routes.set_generation_handler(orig_handler)

    async def test_f_p1_7_video_content_head_uses_upstream_head_and_range_fallback(self):
        fake_task = SimpleNamespace(
            task_id="video_head_1",
            status="completed",
            result_urls=["https://cdn.example.com/movie.mp4"],
        )
        fake_db = SimpleNamespace(get_task=AsyncMock(return_value=fake_task))
        fake_handler = SimpleNamespace(db=fake_db, token_manager=SimpleNamespace(db=fake_db))
        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)

        try:
            # 1) Upstream HEAD returns 200 + Content-Length -> GET is NEVER called
            head_calls = []
            get_calls = []

            async def ok_head(url, **kwargs):
                head_calls.append((url, kwargs.get("allow_redirects")))
                return SimpleNamespace(
                    status_code=200, headers={"Content-Length": "104857600"}
                )

            async def fail_if_get(url, **kwargs):
                get_calls.append((url, kwargs))
                raise AssertionError("GET should not be called when upstream HEAD returns Content-Length")

            fake_session = SimpleNamespace(head=ok_head, get=fail_if_get)
            with (
                patch.object(routes, "_validate_remote_media_url", new=AsyncMock()),
                patch.object(routes, "_get_shared_media_session", return_value=fake_session),
            ):
                resp = await routes.get_openai_video_content(
                    "video_head_1",
                    raw_request=_FakeReq(method="HEAD"),
                    api_key="k",
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.body, b"")
                self.assertEqual(resp.headers.get("content-length"), "104857600")
                self.assertEqual(head_calls, [("https://cdn.example.com/movie.mp4", False)])
                self.assertEqual(get_calls, [])

                # HEAD with Range header computes 206 metadata without downloading body
                resp_range = await routes.get_openai_video_content(
                    "video_head_1",
                    raw_request=_FakeReq(method="HEAD", headers={"Range": "bytes=0-99"}),
                    api_key="k",
                )
                self.assertEqual(resp_range.status_code, 206)
                self.assertEqual(resp_range.body, b"")
                self.assertEqual(resp_range.headers.get("content-range"), "bytes 0-99/104857600")
                self.assertEqual(resp_range.headers.get("content-length"), "100")

            # 2) Upstream HEAD returns 405 -> falls back to GET with Range: bytes=0-0 + stream=True
            range_get_calls = []

            async def head_405(url, **kwargs):
                return SimpleNamespace(status_code=405, headers={})

            async def range_get(url, **kwargs):
                range_get_calls.append((url, kwargs))
                return SimpleNamespace(
                    status_code=206,
                    headers={"Content-Range": "bytes 0-0/55555"},
                    aclose=AsyncMock(),
                )

            fallback_session = SimpleNamespace(head=head_405, get=range_get)
            with (
                patch.object(routes, "_validate_remote_media_url", new=AsyncMock()),
                patch.object(routes, "_get_shared_media_session", return_value=fallback_session),
            ):
                resp_fb = await routes.get_openai_video_content(
                    "video_head_1",
                    raw_request=_FakeReq(method="HEAD"),
                    api_key="k",
                )
                self.assertEqual(resp_fb.status_code, 200)
                self.assertEqual(resp_fb.body, b"")
                self.assertEqual(resp_fb.headers.get("content-length"), "55555")
                self.assertEqual(len(range_get_calls), 1)
                self.assertEqual(range_get_calls[0][1]["headers"]["Range"], "bytes=0-0")
                self.assertTrue(range_get_calls[0][1]["stream"])
                self.assertFalse(range_get_calls[0][1]["allow_redirects"])

            # 3) GET redirect to private IP fails immediately with 400 (no retry loop swallow)
            redirect_session = SimpleNamespace(
                get=AsyncMock(
                    return_value=SimpleNamespace(
                        status_code=302,
                        headers={"Location": "http://169.254.169.254/latest/meta-data/"},
                    )
                )
            )
            with (
                patch.object(routes, "_get_shared_media_session", return_value=redirect_session),
                patch.object(
                    routes.socket,
                    "getaddrinfo",
                    side_effect=lambda h, p, type=None: [(2, 1, 6, "", ("93.184.216.34", p))],
                ),
            ):
                with self.assertRaises(HTTPException) as ctx:
                    await routes.get_openai_video_content(
                        "video_head_1",
                        raw_request=_FakeReq(method="GET"),
                        api_key="k",
                    )
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertEqual(redirect_session.get.await_count, 1)
        finally:
            routes.set_generation_handler(orig_handler)


class TestAuditCapabilitiesDrainMcpAndAlertWiring(unittest.IsolatedAsyncioTestCase):
    async def test_f_p2_1_capabilities_reads_generation_queue_without_mutating_drain_rejected(self):
        queue = GenerationQueueManager()
        queue.set_draining(True, reason="maintenance")
        fake_db = SimpleNamespace(get_active_tokens=AsyncMock(return_value=[]))
        fake_handler = SimpleNamespace(
            db=fake_db,
            token_manager=SimpleNamespace(db=fake_db),
            generation_queue=queue,
            concurrency_manager=SimpleNamespace(),  # intentionally has NO get_status()
            model_catalog_sync=None,
        )
        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        dummy_bg = asyncio.create_task(asyncio.sleep(60))
        routes._ACTIVE_VIDEO_JOBS["video_inflight_vis"] = dummy_bg
        try:
            snap1 = await routes._build_flow_capabilities_snapshot()
            snap2 = await routes._build_flow_capabilities_snapshot()
            self.assertTrue(snap1["queue"]["draining"])
            self.assertIn("image", snap1["queue"])
            self.assertIn("video", snap1["queue"])
            self.assertEqual(snap1["queue"]["active_video_jobs"], 1)
            self.assertEqual(snap1["queue"]["in_flight_total"], 1)
            self.assertFalse(snap1["queue"]["ready_for_restart"])
            # Read-only snapshot MUST NOT mutate _drain_total_rejected
            self.assertEqual(queue.get_drain_status()["total_rejected"], 0)
            self.assertEqual(snap2["queue"]["draining"], True)

            # Admin drain endpoint also reflects active_video_jobs in in_flight_total & ready_for_restart
            orig_gqm = admin_api.generation_queue_manager
            admin_api.set_generation_queue_manager(queue)
            try:
                drain_res = await admin_api.get_drain_status(token="ok")
                self.assertEqual(drain_res["drain"]["active_video_jobs"], 1)
                self.assertEqual(drain_res["drain"]["in_flight_total"], 1)
                self.assertFalse(drain_res["drain"]["ready_for_restart"])
            finally:
                admin_api.set_generation_queue_manager(orig_gqm)
        finally:
            dummy_bg.cancel()
            try:
                await dummy_bg
            except asyncio.CancelledError:
                pass
            routes._ACTIVE_VIDEO_JOBS.pop("video_inflight_vis", None)
            routes.set_generation_handler(orig_handler)

    async def test_f_p2_1_mcp_generate_video_enforces_drain_and_model_validation(self):
        queue = GenerationQueueManager()
        create_task_mock = AsyncMock()
        fake_db = SimpleNamespace(
            get_active_tokens=AsyncMock(return_value=[SimpleNamespace(id=1)]),
            create_task=create_task_mock,
        )
        fake_handler = SimpleNamespace(
            db=fake_db,
            token_manager=SimpleNamespace(db=fake_db),
            generation_queue=queue,
        )
        orig_handler = routes.generation_handler
        routes.set_generation_handler(fake_handler)
        req = _FakeReq(headers={"host": "localhost"})
        try:
            # 1) Rejected during drain
            queue.set_draining(True, reason="restart")
            res_drain = await routes._dispatch_mcp_tool(
                "generate_video", {"prompt": "a wave"}, req
            )
            self.assertTrue(res_drain.get("isError"))
            self.assertIn("server_draining", res_drain["content"][0]["text"])
            create_task_mock.assert_not_awaited()

            # 2) Non-video / invalid model rejected
            queue.set_draining(False)
            res_bad = await routes._dispatch_mcp_tool(
                "generate_video",
                {"prompt": "a wave", "model": "gemini-3.1-flash-image-landscape"},
                req,
            )
            self.assertTrue(res_bad.get("isError"))
            self.assertIn("Unsupported video model", res_bad["content"][0]["text"])
            create_task_mock.assert_not_awaited()

            # 3) Deprecated model rejected
            with patch.object(
                routes, "_get_deprecated_model_error", return_value="Model is deprecated"
            ):
                res_dep = await routes._dispatch_mcp_tool(
                    "generate_video",
                    {"prompt": "a wave", "model": "omni-1.2-flash"},
                    req,
                )
            self.assertTrue(res_dep.get("isError"))
            self.assertIn("model_deprecated", res_dep["content"][0]["text"])
            create_task_mock.assert_not_awaited()
        finally:
            routes.set_generation_handler(orig_handler)

    def test_f_p2_2_main_wires_generation_handler_alert_notifier(self):
        import src.main as main_mod

        self.assertIs(main_mod.generation_handler.alert_notifier, main_mod.alert_notifier)


class TestAuditAdminSessionSecurity(unittest.IsolatedAsyncioTestCase):
    async def test_f_p2_4_password_change_invalidates_hmac_even_with_session_secret(self):
        orig_tokens = set(admin_api.active_admin_tokens)
        orig_revoked = set(admin_api._revoked_admin_tokens)
        try:
            admin_api.active_admin_tokens.clear()
            admin_api._revoked_admin_tokens.clear()

            with (
                patch.dict(os.environ, {"FLOW2API_SESSION_SECRET": "fixed-env-secret"}),
                patch.object(admin_api, "PASSWORDLESS_ADMIN", False),
            ):
                with (
                    patch.object(type(config), "admin_username", new="admin"),
                    patch.object(type(config), "admin_password", new="old-pass-1"),
                ):
                    old_token = admin_api._mint_signed_admin_token(ttl_seconds=3600)
                    self.assertTrue(admin_api.is_admin_session_token_valid(old_token))

                # After password rotation, old HMAC token MUST be invalid even with same FLOW2API_SESSION_SECRET
                with (
                    patch.object(type(config), "admin_username", new="admin"),
                    patch.object(type(config), "admin_password", new="new-pass-2"),
                ):
                    self.assertFalse(admin_api.is_admin_session_token_valid(old_token))
                    new_token = admin_api._mint_signed_admin_token(ttl_seconds=3600)
                    self.assertTrue(admin_api.is_admin_session_token_valid(new_token))
        finally:
            admin_api.active_admin_tokens.clear()
            admin_api.active_admin_tokens.update(orig_tokens)
            admin_api._revoked_admin_tokens.clear()
            admin_api._revoked_admin_tokens.update(orig_revoked)

    async def test_f_p2_4_revoked_tokens_prunes_only_expired_entries_not_clear(self):
        orig_tokens = set(admin_api.active_admin_tokens)
        orig_revoked = set(admin_api._revoked_admin_tokens)
        try:
            admin_api.active_admin_tokens.clear()
            admin_api._revoked_admin_tokens.clear()

            with patch.object(admin_api, "PASSWORDLESS_ADMIN", False):
                # Populate 2050 expired tokens + 1 live unexpired revoked token
                for i in range(2050):
                    admin_api._revoked_admin_tokens.add(f"admin-hmac.1000.exp{i}.sig")

                unexpired_revoked = admin_api._mint_signed_admin_token(ttl_seconds=3600)
                admin_api._revoked_admin_tokens.add(unexpired_revoked)
                self.assertFalse(admin_api.is_admin_session_token_valid(unexpired_revoked))

                # Another logout triggers pruning
                second_token = admin_api._mint_signed_admin_token(ttl_seconds=3600)
                resp = Response()
                await admin_api.admin_logout(resp, token=second_token)

                # Expired tokens pruned, BOTH unexpired revoked tokens remain revoked
                self.assertEqual(len(admin_api._revoked_admin_tokens), 2)
                self.assertIn(unexpired_revoked, admin_api._revoked_admin_tokens)
                self.assertIn(second_token, admin_api._revoked_admin_tokens)
                self.assertFalse(admin_api.is_admin_session_token_valid(unexpired_revoked))
                self.assertFalse(admin_api.is_admin_session_token_valid(second_token))
        finally:
            admin_api.active_admin_tokens.clear()
            admin_api.active_admin_tokens.update(orig_tokens)
            admin_api._revoked_admin_tokens.clear()
            admin_api._revoked_admin_tokens.update(orig_revoked)


if __name__ == "__main__":
    unittest.main()
