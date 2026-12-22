"""Regression tests for Flow2API MCP catalog conformance, resources, and prompts."""

from __future__ import annotations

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
    def __init__(self, body_obj: dict, headers: dict | None = None):
        self._raw = json.dumps(body_obj).encode("utf-8")
        self.headers = headers or {}

    async def body(self) -> bytes:
        return self._raw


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


if __name__ == "__main__":
    unittest.main()
