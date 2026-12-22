"""Regression tests for Flow2API MCP catalog conformance, resources, and prompts."""

from __future__ import annotations

import asyncio
import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.api import homelab_mcp_routes as mcp_routes
from src.api import routes

NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
NON_USE_HINT_RE = re.compile(
    r"\b(?:do not use|don't use|not for|instead use|use .+ instead|never use)\b",
    re.IGNORECASE,
)
CONTROL_OR_BIDI_RE = re.compile(
    r"(?:\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b|[\u200b-\u200d\ufeff\u202a-\u202e\u2066-\u2069])"
)
EXTERNAL_URI_RE = re.compile(r"^(?:https?|file|urn):", re.IGNORECASE)


def _is_canonical_order(obj):
    if isinstance(obj, dict):
        keys = list(obj.keys())
        if keys != sorted(keys):
            return False
        return all(_is_canonical_order(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_is_canonical_order(item) for item in obj)
    return True


def _walk_schema_invariants(node, *, path: str, depth: int, is_output: bool, errors: list):
    if isinstance(node, bool):
        errors.append(f"{path}: bare boolean schema")
        return
    if not isinstance(node, dict):
        errors.append(f"{path}: non-dict schema node {type(node).__name__}")
        return
    if depth > 10:
        errors.append(f"{path}: nesting depth {depth} > 10")
        return

    for ref_key in ("$ref", "$id", "$dynamicRef", "ref"):
        val = node.get(ref_key)
        if isinstance(val, str) and (
            EXTERNAL_URI_RE.match(val.strip())
            or (ref_key in ("$ref", "$dynamicRef", "ref") and not val.strip().startswith("#"))
        ):
            errors.append(f"{path}/{ref_key}: external ref {val}")

    node_type = node.get("type")
    if "enum" in node:
        enum_vals = node["enum"]
        if not isinstance(enum_vals, list) or not enum_vals:
            errors.append(f"{path}: empty/non-list enum")
        else:
            type_allows_null = node_type == "null" or (
                isinstance(node_type, list) and "null" in node_type
            )
            enum_has_null = any(v is None for v in enum_vals)
            if node_type is not None and type_allows_null != enum_has_null:
                errors.append(f"{path}: C04 nullability/enum mismatch")

    is_object = (
        node_type == "object"
        or (isinstance(node_type, list) and "object" in node_type)
        or "properties" in node
        or "required" in node
        or "additionalProperties" in node
    )
    if is_object:
        props = node.get("properties")
        if props is None and path == "$" and not is_output:
            errors.append(f"{path}: root object missing explicit properties")
        props = props or {}
        req = node.get("required") or []
        if len(req) != len(set(req)):
            errors.append(f"{path}: duplicate required fields")
        for r in req:
            if r not in props:
                errors.append(f"{path}: required '{r}' missing from properties")
        ap = node.get("additionalProperties")
        if not is_output and ap is not False:
            errors.append(f"{path}: input object missing additionalProperties: false")
        if isinstance(ap, dict):
            _walk_schema_invariants(
                ap, path=f"{path}/additionalProperties", depth=depth + 1, is_output=is_output, errors=errors
            )
        for k, v in props.items():
            _walk_schema_invariants(
                v, path=f"{path}/properties/{k}", depth=depth + 1, is_output=is_output, errors=errors
            )

    if node_type == "array" or (isinstance(node_type, list) and "array" in node_type) or "items" in node:
        items = node.get("items")
        if not isinstance(items, dict):
            errors.append(f"{path}: array missing single object-valued items")
        else:
            _walk_schema_invariants(
                items, path=f"{path}/items", depth=depth + 1, is_output=is_output, errors=errors
            )

    for comp in ("anyOf", "oneOf", "allOf"):
        if comp in node:
            for idx, branch in enumerate(node[comp]):
                _walk_schema_invariants(
                    branch, path=f"{path}/{comp}/{idx}", depth=depth + 1, is_output=is_output, errors=errors
                )


class _FakeRequest:
    def __init__(
        self,
        body_obj: dict,
        headers: dict | None = None,
        *,
        method: str = "POST",
        disconnected: bool = False,
    ):
        self._raw = json.dumps(body_obj).encode("utf-8")
        self.headers = headers or {}
        self.method = method
        self._disconnected = disconnected

    async def body(self) -> bytes:
        return self._raw

    async def is_disconnected(self) -> bool:
        return self._disconnected


class TestMcpCatalogConformanceAndExtensions(unittest.IsolatedAsyncioTestCase):
    def test_mcp_tool_catalog_satisfies_tool_schema_design_invariants(self):
        tools = mcp_routes._MCP_TOOLS
        self.assertEqual(len(tools), 15)
        self.assertTrue(_is_canonical_order(tools), "Tool catalog keys must be canonically sorted (C35)")

        serialized = json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        self.assertFalse(CONTROL_OR_BIDI_RE.search(serialized), "Control/bidi chars found in catalog (C30)")
        self.assertLessEqual(len(serialized.encode("utf-8")), 65536, "Catalog exceeds 64KB C35 budget")

        seen = set()
        errors = []
        for tool in tools:
            name = tool.get("name")
            self.assertIsInstance(name, str)
            self.assertRegex(name, NAME_RE)
            self.assertNotIn(name, seen)
            seen.add(name)

            desc = tool.get("description", "")
            self.assertTrue(desc.strip())
            self.assertLessEqual(len(desc), 700, f"{name} description too long ({len(desc)} chars)")
            self.assertRegex(desc, NON_USE_HINT_RE, f"{name} missing routing non-use boundary")

            inp = tool.get("inputSchema")
            self.assertIsInstance(inp, dict)
            self.assertEqual(inp.get("type"), "object")
            inp_bytes = len(json.dumps(inp, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            self.assertLessEqual(inp_bytes, 5000, f"{name} inputSchema exceeds 5000B C34 budget")
            _walk_schema_invariants(inp, path="$", depth=0, is_output=False, errors=errors)

            out = tool.get("outputSchema")
            self.assertIsInstance(out, dict, f"{name} missing outputSchema")
            self.assertEqual(out.get("type"), "object")
            _walk_schema_invariants(out, path="$output", depth=0, is_output=True, errors=errors)

        self.assertEqual(errors, [])

    async def test_mcp_initialize_declares_resources_and_prompts_capabilities(self):
        req = _FakeRequest(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-11-25"},
            }
        )
        resp = await mcp_routes.mcp_streamable_http_endpoint(req, api_key="test")
        body = json.loads(resp.body.decode("utf-8"))
        caps = body["result"]["capabilities"]
        self.assertIn("tools", caps)
        self.assertIn("resources", caps)
        self.assertIn("prompts", caps)

    async def test_mcp_resources_list_and_read(self):
        list_resp = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest({"jsonrpc": "2.0", "id": 10, "method": "resources/list"}),
            api_key="test",
        )
        list_body = json.loads(list_resp.body.decode("utf-8"))
        uris = [r["uri"] for r in list_body["result"]["resources"]]
        self.assertEqual(
            uris,
            ["flow2api://models", "flow2api://capabilities", "flow2api://usage"],
        )

        # Read flow2api://models
        models_resp = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "resources/read",
                    "params": {"uri": "flow2api://models"},
                }
            ),
            api_key="test",
        )
        models_body = json.loads(models_resp.body.decode("utf-8"))
        contents = models_body["result"]["contents"]
        self.assertEqual(len(contents), 1)
        self.assertEqual(contents[0]["uri"], "flow2api://models")
        self.assertEqual(contents[0]["mimeType"], "application/json")
        parsed_models = json.loads(contents[0]["text"])
        self.assertGreater(parsed_models["count"], 0)

        # Read flow2api://usage (mocked)
        with patch.object(
            routes,
            "get_usage_summary",
            AsyncMock(return_value={"active_tokens": 4, "total_credits": 1200}),
        ):
            usage_resp = await mcp_routes.mcp_streamable_http_endpoint(
                _FakeRequest(
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "resources/read",
                        "params": {"uri": "flow2api://usage"},
                    }
                ),
                api_key="test",
            )
        usage_body = json.loads(usage_resp.body.decode("utf-8"))
        self.assertEqual(
            json.loads(usage_body["result"]["contents"][0]["text"]),
            {"active_tokens": 4, "total_credits": 1200},
        )

        # Unknown resource returns JSON-RPC -32002
        missing_resp = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest(
                {
                    "jsonrpc": "2.0",
                    "id": 13,
                    "method": "resources/read",
                    "params": {"uri": "flow2api://does-not-exist"},
                }
            ),
            api_key="test",
        )
        missing_body = json.loads(missing_resp.body.decode("utf-8"))
        self.assertEqual(missing_body["error"]["code"], -32002)

    async def test_mcp_prompts_list_and_get(self):
        list_resp = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest({"jsonrpc": "2.0", "id": 20, "method": "prompts/list"}),
            api_key="test",
        )
        list_body = json.loads(list_resp.body.decode("utf-8"))
        names = [p["name"] for p in list_body["result"]["prompts"]]
        self.assertEqual(names, ["image_to_video_pipeline", "image_refinement_chain"])

        get_resp = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest(
                {
                    "jsonrpc": "2.0",
                    "id": 21,
                    "method": "prompts/get",
                    "params": {
                        "name": "image_to_video_pipeline",
                        "arguments": {"subject": "neon cyberpunk alley in rain", "aspect_ratio": "9:16"},
                    },
                }
            ),
            api_key="test",
        )
        get_body = json.loads(get_resp.body.decode("utf-8"))
        msg_text = get_body["result"]["messages"][0]["content"]["text"]
        self.assertIn("neon cyberpunk alley in rain", msg_text)
        self.assertIn("9:16", msg_text)
        self.assertIn("generate_image", msg_text)
        self.assertIn("generate_video", msg_text)

        # Missing required arg -> -32602
        bad_resp = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest(
                {
                    "jsonrpc": "2.0",
                    "id": 22,
                    "method": "prompts/get",
                    "params": {"name": "image_to_video_pipeline", "arguments": {}},
                }
            ),
            api_key="test",
        )
        bad_body = json.loads(bad_resp.body.decode("utf-8"))
        self.assertEqual(bad_body["error"]["code"], -32602)

    async def test_native_llms_txt_and_agent_json_support_get_and_head(self):
        llms_get = await mcp_routes.flow_llms_txt(_FakeRequest({}, method="GET"))
        self.assertEqual(llms_get.status_code, 200)
        llms_text = llms_get.body.decode("utf-8")
        self.assertTrue(llms_text.startswith("# Flow2API"))
        self.assertIn("POST https://flow.minpeter.internal/mcp", llms_text)
        self.assertNotIn("curl -k", llms_text)
        self.assertNotIn("--insecure", llms_text)

        llms_head = await mcp_routes.flow_llms_txt(_FakeRequest({}, method="HEAD"))
        self.assertEqual(llms_head.status_code, 200)
        self.assertEqual(llms_head.body, b"")

        agent_get = await mcp_routes.flow_agent_json(_FakeRequest({}, method="GET"))
        self.assertEqual(agent_get.status_code, 200)
        agent_doc = json.loads(agent_get.body.decode("utf-8"))
        self.assertEqual(agent_doc["id"], "flow")
        self.assertEqual(agent_doc["base_url"], "https://flow.minpeter.internal")
        self.assertIn("mcp-streamable-http", agent_doc["protocols"])
        self.assertEqual(len(agent_doc["capabilities"]["mcp_tools"]), 15)
        self.assertTrue(agent_doc["capabilities"]["mcp_streaming_progress"])

        agent_head = await mcp_routes.flow_agent_json(_FakeRequest({}, method="HEAD"))
        self.assertEqual(agent_head.status_code, 200)
        self.assertEqual(agent_head.body, b"")

    async def test_mcp_tools_call_sse_progress_notifications_and_final_envelope(self):
        async def _slow_dispatch(name, args, req, *, protocol_version):
            await asyncio.sleep(0.06)
            return {
                "content": [{"type": "text", "text": json.dumps({"ok": True})}],
                "structuredContent": {"ok": True},
                "isError": False,
            }

        req = _FakeRequest(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "list_models",
                    "arguments": {},
                    "_meta": {"progressToken": "tok-42"},
                },
            },
            headers={"accept": "application/json, text/event-stream"},
        )
        with (
            patch.object(mcp_routes, "_MCP_PROGRESS_INTERVAL_SECONDS", 0.02),
            patch.object(mcp_routes, "_dispatch_mcp_tool", side_effect=_slow_dispatch),
        ):
            resp = await mcp_routes.mcp_streamable_http_endpoint(req, api_key="test")
            self.assertEqual(resp.media_type, "text/event-stream")
            self.assertEqual(resp.headers.get("x-accel-buffering"), "no")
            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk)

        raw_sse = "".join(chunks)
        frames = [
            json.loads(line[len("data: ") :])
            for line in raw_sse.splitlines()
            if line.startswith("data: ")
        ]
        self.assertGreaterEqual(len(frames), 3)
        self.assertEqual(frames[0]["method"], "notifications/progress")
        self.assertEqual(frames[0]["params"]["progressToken"], "tok-42")
        self.assertEqual(frames[0]["params"]["progress"], 0)
        # Final progress notification at 100%, followed by JSON-RPC result
        self.assertEqual(frames[-2]["method"], "notifications/progress")
        self.assertEqual(frames[-2]["params"]["progress"], 100)
        self.assertEqual(frames[-1]["id"], 99)
        self.assertEqual(frames[-1]["result"]["structuredContent"], {"ok": True})

    async def test_mcp_tools_call_sse_only_emits_keepalive_without_progress_token(self):
        async def _slow_dispatch(name, args, req, *, protocol_version):
            await asyncio.sleep(0.05)
            return {
                "content": [{"type": "text", "text": json.dumps({"kept": True})}],
                "structuredContent": {"kept": True},
                "isError": False,
            }

        req = _FakeRequest(
            {
                "jsonrpc": "2.0",
                "id": 100,
                "method": "tools/call",
                "params": {"name": "list_models", "arguments": {}},
            },
            headers={"accept": "text/event-stream"},
        )
        with (
            patch.object(mcp_routes, "_MCP_PROGRESS_INTERVAL_SECONDS", 0.02),
            patch.object(mcp_routes, "_dispatch_mcp_tool", side_effect=_slow_dispatch),
        ):
            resp = await mcp_routes.mcp_streamable_http_endpoint(req, api_key="test")
            self.assertEqual(resp.media_type, "text/event-stream")
            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk)

        raw_sse = "".join(chunks)
        self.assertIn(": keepalive\n\n", raw_sse)
        frames = [
            json.loads(line[len("data: ") :])
            for line in raw_sse.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["id"], 100)
        self.assertEqual(frames[0]["result"]["structuredContent"], {"kept": True})

    async def test_mcp_2026_07_28_stateless_discover_tools_list_call_and_errors(self):
        stateless_headers = {"mcp-protocol-version": "2026-07-28"}
        stateless_meta = {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
        }

        # 1. server/discover returns complete stateless envelope
        disc_resp = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest(
                {
                    "jsonrpc": "2.0",
                    "id": 201,
                    "method": "server/discover",
                    "params": {"_meta": stateless_meta},
                },
                headers=stateless_headers,
            ),
            api_key="test",
        )
        disc_body = json.loads(disc_resp.body.decode("utf-8"))
        self.assertEqual(disc_body["result"]["resultType"], "complete")
        self.assertEqual(disc_body["result"]["protocolVersion"], "2026-07-28")
        self.assertIn("2026-07-28", disc_body["result"]["supportedVersions"])
        self.assertIn("2025-11-25", disc_body["result"]["supportedVersions"])
        self.assertEqual(disc_body["result"]["cacheScope"], "public")

        # 2. initialize rejected in 2026-07-28 stateless mode (-32600)
        init_err = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest(
                {"jsonrpc": "2.0", "id": 202, "method": "initialize", "params": {}},
                headers=stateless_headers,
            ),
            api_key="test",
        )
        self.assertEqual(json.loads(init_err.body.decode("utf-8"))["error"]["code"], -32600)

        # 3. Missing _meta clientCapabilities rejected (-32602)
        missing_meta = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest(
                {"jsonrpc": "2.0", "id": 203, "method": "tools/list", "params": {}},
                headers=stateless_headers,
            ),
            api_key="test",
        )
        self.assertEqual(json.loads(missing_meta.body.decode("utf-8"))["error"]["code"], -32602)

        # 4. Unknown protocol version rejected (-32022)
        bad_ver = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest(
                {"jsonrpc": "2.0", "id": 204, "method": "ping", "params": {}},
                headers={"mcp-protocol-version": "2099-01-01"},
            ),
            api_key="test",
        )
        self.assertEqual(json.loads(bad_ver.body.decode("utf-8"))["error"]["code"], -32022)

        # 5. tools/list and tools/call include resultType: complete in 2026-07-28
        list_resp = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest(
                {
                    "jsonrpc": "2.0",
                    "id": 205,
                    "method": "tools/list",
                    "params": {"_meta": stateless_meta},
                },
                headers=stateless_headers,
            ),
            api_key="test",
        )
        list_body = json.loads(list_resp.body.decode("utf-8"))
        self.assertEqual(list_body["result"]["resultType"], "complete")
        self.assertEqual(len(list_body["result"]["tools"]), 15)

        call_resp = await mcp_routes.mcp_streamable_http_endpoint(
            _FakeRequest(
                {
                    "jsonrpc": "2.0",
                    "id": 206,
                    "method": "tools/call",
                    "params": {
                        "name": "list_models",
                        "arguments": {},
                        "_meta": stateless_meta,
                    },
                },
                headers=stateless_headers,
            ),
            api_key="test",
        )
        call_body = json.loads(call_resp.body.decode("utf-8"))
        self.assertEqual(call_body["result"]["resultType"], "complete")
        self.assertGreater(call_body["result"]["structuredContent"]["count"], 0)


if __name__ == "__main__":
    unittest.main()
