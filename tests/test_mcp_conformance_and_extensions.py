"""Regression tests for Flow2API MCP catalog conformance, resources, and prompts."""

from __future__ import annotations

import asyncio
import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.api import homelab_mcp_routes as mcp_routes
from src.api import mcp_schema_compiler as schema_compiler
from src.api import routes
from src.services.generation_handler import MODEL_CONFIG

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

        # 6. resources/list, resources/read, prompts/list, prompts/get, and bad arguments
        #    also return complete 2026-07-28 envelopes (C41).
        res_list = json.loads(
            (
                await mcp_routes.mcp_streamable_http_endpoint(
                    _FakeRequest(
                        {
                            "jsonrpc": "2.0",
                            "id": 207,
                            "method": "resources/list",
                            "params": {"_meta": stateless_meta},
                        },
                        headers=stateless_headers,
                    ),
                    api_key="test",
                )
            ).body.decode("utf-8")
        )["result"]
        self.assertEqual(res_list["resultType"], "complete")
        self.assertGreater(res_list["ttlMs"], 0)
        self.assertEqual(res_list["cacheScope"], "private")

        res_read = json.loads(
            (
                await mcp_routes.mcp_streamable_http_endpoint(
                    _FakeRequest(
                        {
                            "jsonrpc": "2.0",
                            "id": 208,
                            "method": "resources/read",
                            "params": {
                                "uri": "flow2api://models",
                                "_meta": stateless_meta,
                            },
                        },
                        headers=stateless_headers,
                    ),
                    api_key="test",
                )
            ).body.decode("utf-8")
        )["result"]
        self.assertEqual(res_read["resultType"], "complete")

        prm_list = json.loads(
            (
                await mcp_routes.mcp_streamable_http_endpoint(
                    _FakeRequest(
                        {
                            "jsonrpc": "2.0",
                            "id": 209,
                            "method": "prompts/list",
                            "params": {"_meta": stateless_meta},
                        },
                        headers=stateless_headers,
                    ),
                    api_key="test",
                )
            ).body.decode("utf-8")
        )["result"]
        self.assertEqual(prm_list["resultType"], "complete")
        self.assertGreater(prm_list["ttlMs"], 0)
        self.assertEqual(prm_list["cacheScope"], "private")

        prm_get = json.loads(
            (
                await mcp_routes.mcp_streamable_http_endpoint(
                    _FakeRequest(
                        {
                            "jsonrpc": "2.0",
                            "id": 210,
                            "method": "prompts/get",
                            "params": {
                                "name": "image_to_video_pipeline",
                                "arguments": {"subject": "mountain sunrise"},
                                "_meta": stateless_meta,
                            },
                        },
                        headers=stateless_headers,
                    ),
                    api_key="test",
                )
            ).body.decode("utf-8")
        )["result"]
        self.assertEqual(prm_get["resultType"], "complete")

        bad_args_2026 = json.loads(
            (
                await mcp_routes.mcp_streamable_http_endpoint(
                    _FakeRequest(
                        {
                            "jsonrpc": "2.0",
                            "id": 211,
                            "method": "tools/call",
                            "params": {
                                "name": "list_models",
                                "arguments": ["not-an-object"],
                                "_meta": stateless_meta,
                            },
                        },
                        headers=stateless_headers,
                    ),
                    api_key="test",
                )
            ).body.decode("utf-8")
        )["result"]
        self.assertEqual(bad_args_2026["resultType"], "complete")
        self.assertTrue(bad_args_2026["isError"])

        # 7. Conflicting header vs params._meta protocolVersion -> -32602
        mismatch = json.loads(
            (
                await mcp_routes.mcp_streamable_http_endpoint(
                    _FakeRequest(
                        {
                            "jsonrpc": "2.0",
                            "id": 212,
                            "method": "tools/list",
                            "params": {"_meta": stateless_meta},
                        },
                        headers={"mcp-protocol-version": "2025-03-26"},
                    ),
                    api_key="test",
                )
            ).body.decode("utf-8")
        )
        self.assertEqual(mismatch["error"]["code"], -32602)

        # 8. Non-object params -> -32602; missing method -> -32600
        bad_params = json.loads(
            (
                await mcp_routes.mcp_streamable_http_endpoint(
                    _FakeRequest({"jsonrpc": "2.0", "id": 213, "method": "ping", "params": ["bad"]}),
                    api_key="test",
                )
            ).body.decode("utf-8")
        )
        self.assertEqual(bad_params["error"]["code"], -32602)

        missing_method = json.loads(
            (
                await mcp_routes.mcp_streamable_http_endpoint(
                    _FakeRequest({"jsonrpc": "2.0", "id": 214}),
                    api_key="test",
                )
            ).body.decode("utf-8")
        )
        self.assertEqual(missing_method["error"]["code"], -32600)

    def test_cross_provider_schema_compiler_and_budgets(self):
        tools = mcp_routes._MCP_TOOLS

        # Zero unions across entire catalog (generate_video.seconds is integer, not union)
        mcp_audit = schema_compiler.audit_catalog_for_target(
            tools, "mcp.2026-07-28.inputSchema"
        )
        self.assertTrue(mcp_audit["budgetOk"])
        self.assertEqual(mcp_audit["totalUnionParams"], 0)
        self.assertLessEqual(mcp_audit["maxOptionalPerTool"], 12)
        self.assertLessEqual(mcp_audit["maxInputSchemaBytes"], 5000)
        self.assertLessEqual(mcp_audit["catalogBytes"], 65536)

        # OpenAI strict: every tool compiles with additionalProperties: false,
        # explicit required (including [] on no-arg tools), null in enum, and reversible decoder.
        oa_audit = schema_compiler.audit_catalog_for_target(
            tools, "openai.responses.function.strict"
        )
        self.assertTrue(oa_audit["budgetOk"])
        by_name = {r["toolName"]: r for r in oa_audit["tools"]}
        self.assertEqual(by_name["get_capabilities"]["wireSchema"]["required"], [])
        self.assertEqual(by_name["get_capabilities"]["fidelity"], "exact")

        gen_img_oa = by_name["generate_image"]
        self.assertEqual(gen_img_oa["fidelity"], "reversible")
        self.assertIn(None, gen_img_oa["wireSchema"]["properties"]["output_format"]["enum"])
        self.assertEqual(
            gen_img_oa["wireSchema"]["properties"]["output_format"]["type"],
            ["string", "null"],
        )
        decoded = schema_compiler.decode_wire_arguments(
            {
                "prompt": "sunset",
                "model": None,
                "n": 1,
                "size": None,
                "aspect_ratio": "16:9",
                "quality": None,
                "output_format": None,
                "seed": None,
                "project_id": None,
                "project_name": None,
                "idempotency_key": None,
            },
            gen_img_oa["decoder"],
        )
        self.assertEqual(decoded, {"prompt": "sunset", "n": 1, "aspect_ratio": "16:9"})

        # C04 mixed sibling object: decoder strips null ONLY on optional non-nullable path,
        # leaving required nullable sibling untouched.
        mixed_source = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "status": {"type": "string", "enum": ["open", "closed"]},
                "note": {"type": ["string", "null"]},
            },
            "required": ["note"],
        }
        mixed_res = schema_compiler.compile_input_schema_for_target(
            mixed_source, "openai.responses.function.strict", tool_name="mixed"
        )
        self.assertEqual(mixed_res["fidelity"], "reversible")
        self.assertIn(None, mixed_res["wireSchema"]["properties"]["status"]["enum"])
        decoded_mixed = schema_compiler.decode_wire_arguments(
            {"status": None, "note": None}, mixed_res["decoder"]
        )
        self.assertEqual(decoded_mixed, {"note": None})

        # C05 optional nullable collapses missing vs null -> rejected with distinction_lost=True
        lossy_source = {
            "type": "object",
            "additionalProperties": False,
            "properties": {"note": {"type": ["string", "null"]}},
            "required": [],
        }
        lossy_res = schema_compiler.compile_input_schema_for_target(
            lossy_source, "openai.responses.function.strict", tool_name="lossy"
        )
        self.assertEqual(lossy_res["fidelity"], "unsupported")
        self.assertIsNone(lossy_res["wireSchema"])
        self.assertTrue(
            any(
                d["code"] == "OPTIONAL_NULLABLE_STATE_COLLAPSE" and d["distinction_lost"]
                for d in lossy_res["diagnostics"]
            )
        )

        # Anthropic strict: full 15-tool catalog emits explicit 24-optional budget diagnostic (C24),
        # while the curated core strict subset fits cleanly within <= 24 optional params.
        anth_full = schema_compiler.audit_catalog_for_target(
            tools, "anthropic.messages.tool.strict.raw"
        )
        self.assertFalse(anth_full["budgetOk"])
        self.assertGreater(anth_full["totalOptionalParams"], 24)
        self.assertTrue(
            any(
                d["code"] == "CATALOG_OPTIONAL_BUDGET_EXCEEDED"
                for d in anth_full["catalogDiagnostics"]
            )
        )
        core_tools = [
            t for t in tools if t["name"] in set(schema_compiler.ANTHROPIC_STRICT_CORE_TOOLS)
        ]
        anth_core = schema_compiler.audit_catalog_for_target(
            core_tools, "anthropic.messages.tool.strict.raw"
        )
        self.assertTrue(anth_core["budgetOk"])
        self.assertLessEqual(anth_core["totalOptionalParams"], 24)
        self.assertEqual(anth_core["totalUnionParams"], 0)

        # Bedrock strict: every tool <= 12 optional params, 0 unions, closed objects
        bedrock_audit = schema_compiler.audit_catalog_for_target(
            tools, "bedrock.converse.tool.strict"
        )
        self.assertTrue(bedrock_audit["budgetOk"])
        self.assertLessEqual(bedrock_audit["maxOptionalPerTool"], 12)

        # DeepSeek strict: strips unsupported length/item-count keywords with diagnostics
        ds_audit = schema_compiler.audit_catalog_for_target(
            tools, "deepseek.beta.chat.function.strict"
        )
        self.assertTrue(ds_audit["budgetOk"])
        edit_img_ds = {r["toolName"]: r for r in ds_audit["tools"]}["edit_image"]
        self.assertNotIn("minItems", edit_img_ds["wireSchema"]["properties"]["images"])
        self.assertNotIn("maxLength", edit_img_ds["wireSchema"]["properties"]["prompt"])
        self.assertTrue(
            any(d["code"] == "KEYWORD_DROPPED_TO_RUNTIME" for d in edit_img_ds["diagnostics"])
        )

        # Cohere V2 strict: total fields <= 200; zero-required tools flagged unsupported (no dummy fields)
        cohere_audit = schema_compiler.audit_catalog_for_target(
            tools, "cohere.v2.chat.strict_tools"
        )
        self.assertLessEqual(cohere_audit["totalFields"], 200)
        self.assertIn("get_capabilities", cohere_audit["unsupportedTools"])

        # Gemini Interactions: 0 unions, all tools supported
        gem_audit = schema_compiler.audit_catalog_for_target(
            tools, "gemini.interactions.function.parameters"
        )
        self.assertTrue(gem_audit["budgetOk"])
        self.assertEqual(gem_audit["totalUnionParams"], 0)

    def test_mcp_schema_default_and_example_models_are_active_non_deprecated(self):
        gen_img = mcp_routes._MCP_TOOLS_BY_NAME["generate_image"]
        gen_vid = mcp_routes._MCP_TOOLS_BY_NAME["generate_video"]
        for model_id in (
            gen_img["inputSchema"]["properties"]["model"]["default"],
            "nano-banana-3",
            gen_vid["inputSchema"]["properties"]["model"]["default"],
            "veo_3_1_t2v_lite_landscape",
            "veo_3_1_i2v_lite_landscape",
        ):
            self.assertIn(model_id, MODEL_CONFIG)
            self.assertFalse(MODEL_CONFIG[model_id].get("deprecated", False))
        self.assertNotIn("imagen-4", gen_img["inputSchema"]["properties"]["model"]["description"])
        self.assertNotIn(
            "veo_3_1_t2v_fast_landscape",
            gen_vid["inputSchema"]["properties"]["model"]["description"],
        )

    async def test_mcp_layer4_security_bounds_did_you_mean_and_noarg_tolerance(self):
        # Blank string and null arguments accepted for zero-required tools (C01)
        for arg_val in (None, "", "   "):
            resp = await mcp_routes.mcp_streamable_http_endpoint(
                _FakeRequest(
                    {
                        "jsonrpc": "2.0",
                        "id": 301,
                        "method": "tools/call",
                        "params": {"name": "list_models", "arguments": arg_val},
                    }
                ),
                api_key="test",
            )
            body = json.loads(resp.body.decode("utf-8"))
            self.assertFalse(body["result"].get("isError", False))
            self.assertGreater(body["result"]["structuredContent"]["count"], 0)

        # Blank string rejected on required-arg tool
        req_blank = json.loads(
            (
                await mcp_routes.mcp_streamable_http_endpoint(
                    _FakeRequest(
                        {
                            "jsonrpc": "2.0",
                            "id": 302,
                            "method": "tools/call",
                            "params": {"name": "generate_image", "arguments": ""},
                        }
                    ),
                    api_key="test",
                )
            ).body.decode("utf-8")
        )
        self.assertTrue(req_blank["result"]["isError"])

        # did_you_mean on unknown tool name
        unk_tool = json.loads(
            (
                await mcp_routes.mcp_streamable_http_endpoint(
                    _FakeRequest(
                        {
                            "jsonrpc": "2.0",
                            "id": 303,
                            "method": "tools/call",
                            "params": {"name": "generate_images", "arguments": {}},
                        }
                    ),
                    api_key="test",
                )
            ).body.decode("utf-8")
        )
        self.assertEqual(unk_tool["error"]["code"], -32602)
        self.assertIn("generate_image", unk_tool["error"]["data"]["did_you_mean"])

        # did_you_mean on camelCase unknown parameter name
        camel_err = mcp_routes._validate_mcp_tool_arguments(
            "generate_image", {"prompt": "cat", "aspectRatio": "16:9"}
        )
        self.assertIsNotNone(camel_err)
        camel_payload = json.loads(camel_err["content"][0]["text"])
        self.assertIn("aspect_ratio", camel_payload["error"]["details"]["did_you_mean"])

        # Flag smuggling, path traversal, CRLF header injection, disallowed URI schemes, malformed ref:// (C30/C42)
        security_cases = [
            ("get_video_status", {"video_id": "--audit-tui"}),
            ("get_video_status", {"video_id": "../etc/passwd"}),
            ("generate_image", {"prompt": "ok", "idempotency_key": "k1\r\nX-Injected: 1"}),
            ("generate_image", {"prompt": "ok\x00evil"}),
            ("generate_image", {"prompt": "ok", "model": "-rf"}),
            ("upload_media", {"image": "file:///etc/passwd"}),
            ("upload_media", {"image": "gopher://127.0.0.1:6379/_INFO"}),
            ("upload_media", {"image": "javascript:alert(1)"}),
            ("upload_media", {"image": "ref://../../etc/passwd"}),
            ("upload_media", {"image": "/tmp/../secret.png"}),
            ("edit_image", {"prompt": "ok", "images": ["ftp://example.com/a.png"]}),
            ("crop_image", {"media_id": "m1", "top": 0.8, "bottom": 0.2}),
            ("crop_image", {"media_id": "m1", "left": 0.5, "right": 0.5}),
            ("edit_video", {"prompt": "ok", "media_id": "v1", "trim_start_seconds": 5.0, "trim_end_seconds": 2.0}),
            ("edit_video", {"prompt": "ok", "media_id": "v1", "mode": "invalid_mode"}),
            ("edit_video", {"prompt": "ok", "media_id": "v1", "images": ["https://a.example/1.png"] * 3, "reference_media_ids": ["m1", "m2", "m3"]}),
            ("generate_video", {"prompt": "ok", "seconds": "8"}),
            ("generate_video", {"prompt": "ok", "seconds": 0}),
            ("generate_video", {"prompt": "ok", "seconds": 999}),
            ("generate_image", {"prompt": "x" * 20000}),
            ("edit_image", {"prompt": "ok", "images": ["https://a.example/1.png"] * 11}),
        ]
        for tool_name, bad_args in security_cases:
            err = mcp_routes._validate_mcp_tool_arguments(tool_name, bad_args)
            self.assertIsNotNone(err, f"Expected VALIDATION_ERROR for {tool_name}({bad_args!r})")
            self.assertTrue(err["isError"])
            parsed = json.loads(err["content"][0]["text"])
            self.assertEqual(parsed["error"]["code"], "VALIDATION_ERROR")

        # Valid non-ASCII UTF-8 prompt passes Layer-4 cleanly (C43)
        self.assertIsNone(
            mcp_routes._validate_mcp_tool_arguments(
                "generate_image", {"prompt": "서울 남산타워 노을 풍경 🌇", "aspect_ratio": "16:9"}
            )
        )

    async def test_mcp_ambiguous_mutation_timeout_and_internal_field_stripping(self):
        from fastapi import HTTPException

        # C29: Non-idempotent mutation timeout WITHOUT idempotency_key -> retryable=False, outcome="ambiguous"
        with patch.object(
            routes,
            "flow_upsample_image",
            AsyncMock(side_effect=HTTPException(status_code=504, detail="Gateway timeout")),
        ):
            r_amb = json.loads(
                (
                    await mcp_routes.mcp_streamable_http_endpoint(
                        _FakeRequest(
                            {
                                "jsonrpc": "2.0",
                                "id": 401,
                                "method": "tools/call",
                                "params": {
                                    "name": "upsample_image",
                                    "arguments": {"media_id": "m1", "resolution": "2k"},
                                },
                            }
                        ),
                        api_key="test",
                    )
                ).body.decode("utf-8")
            )
            err_amb = json.loads(r_amb["result"]["content"][0]["text"])["error"]
            self.assertEqual(err_amb["code"], "UPSTREAM_TIMEOUT")
            self.assertFalse(err_amb["retryable"])
            self.assertEqual(err_amb["outcome"], "ambiguous")

            # Same mutation WITH idempotency_key -> retryable=True
            r_idem = json.loads(
                (
                    await mcp_routes.mcp_streamable_http_endpoint(
                        _FakeRequest(
                            {
                                "jsonrpc": "2.0",
                                "id": 402,
                                "method": "tools/call",
                                "params": {
                                    "name": "upsample_image",
                                    "arguments": {
                                        "media_id": "m1",
                                        "resolution": "2k",
                                        "idempotency_key": "idem-timeout-check-1",
                                    },
                                },
                            }
                        ),
                        api_key="test",
                    )
                ).body.decode("utf-8")
            )
            err_idem = json.loads(r_idem["result"]["content"][0]["text"])["error"]
            self.assertEqual(err_idem["code"], "UPSTREAM_TIMEOUT")
            self.assertTrue(err_idem["retryable"])
            self.assertNotIn("outcome", err_idem)

        # Internal frontendRpc noise stripped from upsample_video & edit_video MCP outputs
        with (
            patch.object(
                routes,
                "flow_upsample_video",
                AsyncMock(
                    return_value={
                        "mediaId": "v2",
                        "sourceMediaId": "v1",
                        "resolution": "VIDEO_RESOLUTION_1080P",
                        "modelKey": "veo_3_1_upsampler_1080p",
                        "aspectRatio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
                        "url": "https://cdn.example/v2.mp4",
                        "frontendRpc": "p0UkFb",
                    }
                ),
            ),
            patch.object(
                routes,
                "flow_edit_video",
                AsyncMock(
                    return_value={
                        "mediaId": "v3",
                        "sourceMediaId": "v1",
                        "modelKey": "macaron_cookie_edit",
                        "aspectRatio": "VIDEO_ASPECT_RATIO_LANDSCAPE",
                        "resolution": "VIDEO_RESOLUTION_720P",
                        "url": "https://cdn.example/v3.mp4",
                        "frontendRpc": "jIps6",
                    }
                ),
            ),
        ):
            r_uv = json.loads(
                (
                    await mcp_routes.mcp_streamable_http_endpoint(
                        _FakeRequest(
                            {
                                "jsonrpc": "2.0",
                                "id": 403,
                                "method": "tools/call",
                                "params": {
                                    "name": "upsample_video",
                                    "arguments": {"media_id": "v1", "resolution": "1080p"},
                                },
                            }
                        ),
                        api_key="test",
                    )
                ).body.decode("utf-8")
            )["result"]
            self.assertNotIn("frontendRpc", r_uv["structuredContent"])

            r_ev = json.loads(
                (
                    await mcp_routes.mcp_streamable_http_endpoint(
                        _FakeRequest(
                            {
                                "jsonrpc": "2.0",
                                "id": 404,
                                "method": "tools/call",
                                "params": {
                                    "name": "edit_video",
                                    "arguments": {"prompt": "add snow", "media_id": "v1", "mode": "standard"},
                                },
                            }
                        ),
                        api_key="test",
                    )
                ).body.decode("utf-8")
            )["result"]
            self.assertNotIn("frontendRpc", r_ev["structuredContent"])


if __name__ == "__main__":
    unittest.main()
