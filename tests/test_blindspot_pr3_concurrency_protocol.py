"""Unit tests for PR #3 blind-spot hardening: singleflight shield, DB task drain, credit escrow, WAL busy check, MV3 disconnect fail-fast, HTrJv slot 25 pricing, SSE CRLF/BOM, MCP schema compiler."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.api import mcp_schema_compiler as compiler
from src.core.config import config
from src.core.database import Database
from src.core.models import Token
from src.services.browser_captcha_extension import ExtensionCaptchaService
from src.services.flow_client import FlowClient
from src.services.generation_queue import GenerationQueueManager
from src.services.load_balancer import LoadBalancer
from src.services.model_catalog_sync import (
    _extract_usage_tier_costs,
    _extract_usage_variable_tier_costs,
)
from src.services.token_manager import TokenManager


class TestSingleflightShield(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_caller_does_not_cancel_shared_at_refresh(self):
        tm = TokenManager(db=MagicMock(), flow_client=MagicMock())
        started = asyncio.Event()
        release = asyncio.Event()
        inner_calls = 0

        async def _fake_inner(token_id: int) -> bool:
            nonlocal inner_calls
            inner_calls += 1
            started.set()
            await release.wait()
            return True

        tm._refresh_at_inner = _fake_inner

        t1 = asyncio.create_task(tm._refresh_at(42))
        await started.wait()
        t2 = asyncio.create_task(tm._refresh_at(42))
        await asyncio.sleep(0)

        # Cancel leader caller t1; follower t2 must still succeed without CancelledError
        t1.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t1

        release.set()
        self.assertTrue(await t2)
        self.assertEqual(inner_calls, 1)
        self.assertNotIn(42, tm._refresh_futures)


class TestLoadBalancerDbTasksEscrowAndPolling(unittest.IsolatedAsyncioTestCase):
    async def test_schedule_db_task_tracks_strong_ref_handles_cancel_and_drains(self):
        tm = MagicMock()
        lb = LoadBalancer(tm, concurrency_manager=None)
        done_flag = False
        gate = asyncio.Event()

        async def _slow_write():
            nonlocal done_flag
            await gate.wait()
            done_flag = True

        lb._schedule_db_task(_slow_write())
        self.assertEqual(len(lb._pending_db_tasks), 1)
        gate.set()
        drained = await lb.drain_db_tasks(timeout=2.0)
        self.assertEqual(drained, 1)
        self.assertTrue(done_flag)
        self.assertEqual(len(lb._pending_db_tasks), 0)

        # Cancelled task must not trigger unhandled BaseException in done callback
        never = asyncio.Event()

        async def _cancellable():
            await never.wait()

        lb._schedule_db_task(_cancellable())
        task = next(iter(lb._pending_db_tasks))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        self.assertEqual(len(lb._pending_db_tasks), 0)

    async def test_credit_escrow_prevents_concurrent_overcommit_and_releases(self):
        token = Token(
            id=1,
            email="u@example.com",
            st="st",
            at="at",
            is_active=True,
            credits=50,
            user_paygate_tier="PAYGATE_TIER_TWO",
        )
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=[token])
        tm.needs_at_refresh = MagicMock(return_value=False)

        async def _slow_ensure(tok):
            await asyncio.sleep(0.01)
            return tok

        tm.ensure_valid_token = AsyncMock(side_effect=_slow_ensure)
        lb = LoadBalancer(tm, concurrency_manager=None)

        # Model costing 20 credits + reserve floor 0 -> at most 2 concurrent calls from 50 credits
        leases = [{} for _ in range(5)]
        with (
            patch.dict(os.environ, {"FLOW2API_CREDIT_RESERVE_FLOOR": "0"}),
            patch.object(lb, "_resolve_model_credit_cost", return_value=20),
        ):
            results = await asyncio.gather(
                *[
                    lb.select_token(
                        for_video_generation=True,
                        model="veo_3_1_t2v_fast",
                        credit_lease_out=lease,
                    )
                    for lease in leases
                ]
            )
        admitted = [r for r in results if r is not None]
        self.assertEqual(len(admitted), 2)
        self.assertEqual(lb.get_held_credits(1), 40)

        for lease in leases:
            lb.release_credit_reservation(lease.get("lease_id"))
        self.assertEqual(lb.get_held_credits(1), 0)

    async def test_polling_mode_preserves_tier_overkill_preference(self):
        pro_token = Token(
            id=1,
            email="pro@example.com",
            st="st1",
            at="at1",
            is_active=True,
            credits=1000,
            user_paygate_tier="PAYGATE_TIER_ONE",
        )
        ultra_token = Token(
            id=2,
            email="ultra@example.com",
            st="st2",
            at="at2",
            is_active=True,
            credits=25000,
            user_paygate_tier="PAYGATE_TIER_TWO",
        )
        tm = MagicMock()
        tm.get_active_tokens = AsyncMock(return_value=[ultra_token, pro_token])
        tm.needs_at_refresh = MagicMock(return_value=False)
        tm.ensure_valid_token = AsyncMock(side_effect=lambda t: t)
        lb = LoadBalancer(tm, concurrency_manager=None)

        with patch.object(
            config,
            "_config",
            {**config._config, "global": {**(config._config.get("global") or {}), "call_logic_mode": "polling"}},
        ):
            picked = await lb.select_token(
                for_image_generation=True,
                model="gemini-2.5-flash-image-landscape",
            )
        self.assertIsNotNone(picked)
        self.assertEqual(picked.id, 1)


class TestWalCheckpointAndShutdownDrain(unittest.IsolatedAsyncioTestCase):
    async def test_checkpoint_wal_returns_false_when_busy_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(db_path=os.path.join(tmpdir, "wal.db"))
            await db.init_db()
            try:
                # Normal uncontended checkpoint returns True
                self.assertTrue(await db.checkpoint_wal("TRUNCATE"))

                # Simulated busy=1 checkpoint row returns False
                fake_cursor = MagicMock()
                fake_cursor.fetchone = AsyncMock(return_value=(1, 10, 4))
                fake_cursor.close = AsyncMock()
                fake_conn = MagicMock()
                fake_conn.execute = AsyncMock(return_value=fake_cursor)

                class _Ctx:
                    async def __aenter__(self):
                        return fake_conn

                    async def __aexit__(self, *a):
                        return False

                with patch.object(db, "_connect", return_value=_Ctx()):
                    self.assertFalse(await db.checkpoint_wal("TRUNCATE"))
            finally:
                await db.close()

    def test_shutdown_drain_never_auto_expires(self):
        q = GenerationQueueManager()
        q.set_draining(
            True, reason="shutdown", retry_after_seconds=5, max_duration_seconds=1
        )
        q._drain_started_mono = q._drain_started_mono - 3600
        self.assertTrue(q.is_draining())


class TestExtensionWsAndProtocolParsers(unittest.IsolatedAsyncioTestCase):
    async def test_extension_disconnect_fails_pending_immediately_and_prefers_newest(self):
        svc = ExtensionCaptchaService()
        ws_old = SimpleNamespace(
            query_params={"route_key": "r1", "client_label": "c1"},
            accept=AsyncMock(),
            send_text=AsyncMock(),
        )
        await svc.connect(ws_old)

        pending_task = asyncio.create_task(
            svc.get_token("proj_1", timeout=20, token_id=None)
        )
        # Override route lookup to route_key="r1"
        svc._resolve_route_key = AsyncMock(return_value="r1")
        pending_task.cancel()
        try:
            await pending_task
        except asyncio.CancelledError:
            pass

        # Start a real pending request bound to ws_old, then disconnect ws_old
        req_task = asyncio.create_task(
            svc.get_token("proj_1", timeout=20, token_id=1)
        )
        await asyncio.sleep(0.02)
        self.assertEqual(len(svc.pending_requests), 1)
        svc.disconnect(ws_old)
        # Should resolve immediately as None (caught RuntimeError) without waiting 20s
        res = await asyncio.wait_for(req_task, timeout=1.0)
        self.assertIsNone(res)
        self.assertEqual(len(svc.pending_requests), 0)

        # Duplicate route_key+label evicts stale older socket
        ws_a = SimpleNamespace(
            query_params={"route_key": "r2", "client_label": "tabA"},
            accept=AsyncMock(),
            send_text=AsyncMock(),
        )
        ws_b = SimpleNamespace(
            query_params={"route_key": "r2", "client_label": "tabA"},
            accept=AsyncMock(),
            send_text=AsyncMock(),
        )
        await svc.connect(ws_a)
        await svc.connect(ws_b)
        self.assertIs(svc._select_connection("r2").websocket, ws_b)
        self.assertEqual(len(svc.active_connections), 1)

    def test_model_catalog_slot25_fail_closed_and_no_slot4_zero_poisoning(self):
        # Missing slot [23] with conflicting multi-resolution prices -> fail closed,
        # and slot [4] zero placeholder must NOT leak as 0 credits.
        usage_conflict = ["macaron_edit"] + [None] * 25
        usage_conflict[4] = [[2, [[None, 0]]]]
        usage_conflict[25] = [[[[2, 8, 1], [None, 40]], [[2, 8, 2], [None, 120]]]]
        self.assertEqual(_extract_usage_variable_tier_costs(usage_conflict), {})
        self.assertEqual(_extract_usage_tier_costs(usage_conflict), {})

        # Missing slot [4] altogether with valid slot [25] + slot [23] must still extract cost
        usage_no_slot4 = ["macaron_edit_v2"] + [None] * 25
        usage_no_slot4[23] = [[1]]
        usage_no_slot4[25] = [[[[2, 8, 1], [None, 50]], [[2, 8, 2], [None, 150]]]]
        self.assertEqual(_extract_usage_tier_costs(usage_no_slot4), {2: 50})

    def test_flow_client_sse_parser_handles_bom_crlf_and_bare_cr(self):
        client = FlowClient(proxy_manager=None, db=None)
        raw = (
            '\ufeffdata: {"step": 1}\r\n\r\n'
            'data:{"step": 2}\r\r'
            'data: [DONE]\r\n\r\n'
        )
        events = client._parse_sse_json_events(raw)
        self.assertEqual(events, [{"step": 1}, {"step": 2}])

    def test_mcp_schema_compiler_union_nullability_and_literal_star_key(self):
        schema = {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "seed": {
                    "anyOf": [{"type": "integer"}, {"type": "string"}],
                },
                "headers": {
                    "type": "object",
                    "properties": {
                        "*": {"type": "string"},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
                "items_list": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                        },
                        "required": [],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        }
        res = compiler.compile_input_schema_for_target(
            schema, "openai.responses.function.strict", tool_name="t_test"
        )
        self.assertEqual(res["fidelity"], "reversible")
        wire = res["wireSchema"]
        self.assertIn({"type": "null"}, wire["properties"]["seed"]["anyOf"])

        decoded = compiler.decode_wire_arguments(
            {
                "prompt": "hi",
                "seed": None,
                "headers": {"*": None},
                "items_list": [{"label": None}, {"label": "keep"}],
            },
            res["decoder"],
        )
        self.assertNotIn("seed", decoded)
        self.assertEqual(decoded["headers"], {})
        self.assertEqual(decoded["items_list"], [{}, {"label": "keep"}])


if __name__ == "__main__":
    unittest.main()
