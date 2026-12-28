"""Four-layer cross-provider wire-schema compiler and budget auditor for Flow2API MCP tools.

Implements the semantic-source-contract -> target-profile -> wire-schema compiler
pattern so Flow2API's canonical MCP tool definitions can be compiled and audited
deterministically against strict provider profiles without leaking wire quirks
back into the MCP source contract.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional, Tuple

TARGET_PROFILES: Dict[str, Dict[str, Any]] = {
    "mcp.2026-07-28.inputSchema": {
        "verified_at": "2026-12-23",
        "all_properties_required": False,
        "require_closed_objects": True,
        "supports_no_arg_object": True,
        "max_tools": None,
        "max_optional_total": None,
        "max_optional_per_tool": None,
        "max_union_total": None,
        "max_union_per_tool": None,
        "max_total_fields": None,
        "unsupported_keywords": frozenset(),
    },
    "openai.responses.function.strict": {
        "verified_at": "2026-12-23",
        "all_properties_required": True,
        "require_closed_objects": True,
        "supports_no_arg_object": True,
        "require_explicit_empty_required": True,
        "max_tools": None,
        "max_optional_total": None,
        "max_optional_per_tool": None,
        "max_union_total": None,
        "max_union_per_tool": None,
        "max_total_fields": 5000,
        "unsupported_keywords": frozenset(),
    },
    "anthropic.messages.tool.strict.raw": {
        "verified_at": "2026-12-23",
        "all_properties_required": False,
        "require_closed_objects": True,
        "supports_no_arg_object": True,
        "max_tools": 20,
        "max_optional_total": 24,
        "max_optional_per_tool": 24,
        "max_union_total": 16,
        "max_union_per_tool": 16,
        "max_total_fields": None,
        "unsupported_keywords": frozenset(
            {"minimum", "maximum", "minLength", "maxLength", "maxItems"}
        ),
    },
    "bedrock.converse.tool.strict": {
        "verified_at": "2026-12-23",
        "all_properties_required": False,
        "require_closed_objects": True,
        "supports_no_arg_object": True,
        "max_tools": None,
        "max_optional_total": None,
        "max_optional_per_tool": 12,
        "max_union_total": None,
        "max_union_per_tool": 16,
        "max_total_fields": None,
        "unsupported_keywords": frozenset(
            {"minimum", "maximum", "minLength", "maxLength", "maxItems"}
        ),
    },
    "gemini.interactions.function.parameters": {
        "verified_at": "2026-12-23",
        "all_properties_required": False,
        "require_closed_objects": False,
        "supports_no_arg_object": True,
        "max_tools": 512,
        "max_optional_total": None,
        "max_optional_per_tool": None,
        "max_union_total": None,
        "max_union_per_tool": None,
        "max_total_fields": None,
        "unsupported_keywords": frozenset({"minLength", "maxLength"}),
    },
    "deepseek.beta.chat.function.strict": {
        "verified_at": "2026-12-23",
        "all_properties_required": True,
        "require_closed_objects": True,
        "supports_no_arg_object": True,
        "require_explicit_empty_required": True,
        "max_tools": None,
        "max_optional_total": None,
        "max_optional_per_tool": None,
        "max_union_total": None,
        "max_union_per_tool": None,
        "max_total_fields": None,
        "unsupported_keywords": frozenset(
            {"minLength", "maxLength", "minItems", "maxItems"}
        ),
    },
    "cohere.v2.chat.strict_tools": {
        "verified_at": "2026-12-23",
        "all_properties_required": False,
        "require_closed_objects": False,
        "supports_no_arg_object": False,
        "require_at_least_one_required_per_object": True,
        "max_tools": None,
        "max_optional_total": None,
        "max_optional_per_tool": None,
        "max_union_total": None,
        "max_union_per_tool": None,
        "max_total_fields": 200,
        "unsupported_keywords": frozenset(
            {"minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"}
        ),
    },
}

# Hot-path subset guaranteed to fit inside Anthropic strict's 24-optional-param budget.
ANTHROPIC_STRICT_CORE_TOOLS: Tuple[str, ...] = (
    "get_capabilities",
    "list_models",
    "get_usage",
    "get_video_status",
    "upload_media",
    "generate_image",
    "generate_video",
)


def _canonicalize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _canonicalize(obj[k]) for k in sorted(obj)}
    if isinstance(obj, list):
        return [_canonicalize(item) for item in obj]
    return obj


def _is_nullable_schema(schema: Dict[str, Any]) -> bool:
    t = schema.get("type")
    if t == "null" or (isinstance(t, list) and "null" in t):
        return True
    for comp in ("anyOf", "oneOf"):
        branches = schema.get(comp)
        if isinstance(branches, list) and any(
            isinstance(b, dict) and b.get("type") == "null" for b in branches
        ):
            return True
    return False


def _is_union_schema(schema: Dict[str, Any]) -> bool:
    t = schema.get("type")
    if isinstance(t, list) and len(t) > 1:
        return True
    for comp in ("anyOf", "oneOf"):
        branches = schema.get(comp)
        if isinstance(branches, list) and len(branches) > 1:
            return True
    return False


def _make_nullable_wire_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Encode an optional non-nullable schema as nullable wire schema (C04)."""
    out = copy.deepcopy(schema)
    t = out.get("type")
    if isinstance(t, str) and t != "null":
        out["type"] = [t, "null"]
    elif isinstance(t, list) and "null" not in t:
        out["type"] = [*t, "null"]
    elif t is None:
        for comp in ("anyOf", "oneOf"):
            branches = out.get(comp)
            if isinstance(branches, list):
                has_null = any(
                    isinstance(b, dict)
                    and (
                        b.get("type") == "null"
                        or (isinstance(b.get("type"), list) and "null" in b.get("type"))
                    )
                    for b in branches
                )
                if not has_null:
                    out[comp] = [*branches, {"type": "null"}]
                break
    if "enum" in out and isinstance(out["enum"], list) and None not in out["enum"]:
        out["enum"] = [*out["enum"], None]
    return out


def _escape_json_pointer(segment: str) -> str:
    return segment.replace("~", "~0").replace("/", "~1")


def _count_schema_metrics(schema: Dict[str, Any]) -> Dict[str, int]:
    """Count fields, optional parameters, union parameters, and max nesting depth."""
    stats = {"fields": 0, "optional": 0, "unions": 0, "max_depth": 0}

    def _walk(node: Any, depth: int) -> None:
        if not isinstance(node, dict):
            return
        if depth > stats["max_depth"]:
            stats["max_depth"] = depth
        props = node.get("properties")
        if isinstance(props, dict):
            req = set(node.get("required") or [])
            for name, prop_schema in props.items():
                stats["fields"] += 1
                if name not in req:
                    stats["optional"] += 1
                if isinstance(prop_schema, dict) and _is_union_schema(prop_schema):
                    stats["unions"] += 1
                _walk(prop_schema, depth + 1)
        items = node.get("items")
        if isinstance(items, dict):
            _walk(items, depth + 1)
        for comp in ("anyOf", "oneOf", "allOf"):
            branches = node.get(comp)
            if isinstance(branches, list):
                for b in branches:
                    _walk(b, depth + 1)

    _walk(schema, 0)
    return stats


def compile_input_schema_for_target(
    source_schema: Dict[str, Any],
    target_id: str,
    *,
    tool_name: str = "<tool>",
) -> Dict[str, Any]:
    """Compile a semantic source inputSchema for a pinned target profile.

    Returns a CompileResult dict:
      {targetId, wireSchema, decoder, fidelity, diagnostics, metrics}
    """
    if target_id not in TARGET_PROFILES:
        raise ValueError(f"Unknown target profile: {target_id}")
    profile = TARGET_PROFILES[target_id]
    diagnostics: List[Dict[str, Any]] = []
    decode_rules: List[Dict[str, Any]] = []
    unsupported = False
    lossy = False
    reversible = False

    def _compile_node(
        node: Dict[str, Any],
        pointer: str,
        path_steps: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        nonlocal unsupported, lossy, reversible
        out = copy.deepcopy(node)
        steps = list(path_steps or [])

        for kw in sorted(profile["unsupported_keywords"]):
            if kw in out:
                # Anthropic/Bedrock allow minItems 0 or 1; other unsupported keywords are dropped.
                out.pop(kw, None)
                diagnostics.append(
                    {
                        "path": pointer or "/",
                        "code": "KEYWORD_DROPPED_TO_RUNTIME",
                        "fidelity": "lossy",
                        "enforcement": "runtime",
                        "distinction_lost": False,
                        "message": f"Keyword '{kw}' is not grammar-enforced on {target_id} and was removed from wire schema.",
                        "action": "Enforce constraint in Layer-4 server runtime validator.",
                    }
                )
                lossy = True

        if target_id in (
            "anthropic.messages.tool.strict.raw",
            "bedrock.converse.tool.strict",
        ):
            min_items = out.get("minItems")
            if isinstance(min_items, int) and min_items > 1:
                out.pop("minItems", None)
                diagnostics.append(
                    {
                        "path": pointer or "/",
                        "code": "KEYWORD_DROPPED_TO_RUNTIME",
                        "fidelity": "lossy",
                        "enforcement": "runtime",
                        "distinction_lost": False,
                        "message": f"minItems={min_items} (>1) is unsupported on {target_id} and was removed from wire schema.",
                        "action": "Enforce minItems in Layer-4 server runtime validator.",
                    }
                )
                lossy = True

        node_type = out.get("type")
        is_object = node_type == "object" or "properties" in out
        if is_object:
            props = out.get("properties")
            if not isinstance(props, dict):
                props = {}
                out["properties"] = props

            if profile["require_closed_objects"]:
                if out.get("additionalProperties") is True or isinstance(
                    out.get("additionalProperties"), dict
                ):
                    unsupported = True
                    diagnostics.append(
                        {
                            "path": pointer or "/",
                            "code": "OPEN_OBJECT_UNSUPPORTED",
                            "fidelity": "unsupported",
                            "enforcement": "none",
                            "distinction_lost": True,
                            "message": f"Open object policy is unsupported on strict target {target_id}.",
                            "action": "Do not silently close open maps; model explicit key/value entries or disable strict mode.",
                        }
                    )
                else:
                    out["additionalProperties"] = False

            source_req = list(out.get("required") or [])
            req_set = set(source_req)

            if profile.get("require_at_least_one_required_per_object") and len(req_set) == 0:
                unsupported = True
                diagnostics.append(
                    {
                        "path": pointer or "/",
                        "code": "NO_REQUIRED_PROPERTY_UNSUPPORTED",
                        "fidelity": "unsupported",
                        "enforcement": "none",
                        "distinction_lost": False,
                        "message": f"Target {target_id} requires >=1 required property per object; tool '{tool_name}' has 0.",
                        "action": "Withhold this tool from strict mode on this target (never invent a dummy required field).",
                    }
                )

            compiled_props: Dict[str, Any] = {}
            for prop_name in sorted(props):
                prop_ptr = f"{pointer}/{_escape_json_pointer(prop_name)}"
                prop_steps = [*steps, {"kind": "key", "name": prop_name}]
                prop_schema = _compile_node(props[prop_name], prop_ptr, prop_steps)
                if profile["all_properties_required"] and prop_name not in req_set:
                    if _is_nullable_schema(prop_schema):
                        lossy = True
                        unsupported = True
                        diagnostics.append(
                            {
                                "path": prop_ptr,
                                "code": "OPTIONAL_NULLABLE_STATE_COLLAPSE",
                                "fidelity": "lossy",
                                "enforcement": "none",
                                "distinction_lost": True,
                                "message": f"Optional nullable field '{prop_name}' collapses missing vs explicit null on {target_id}.",
                                "action": "Reject by default or explicitly separate missing and null states in the source contract.",
                            }
                        )
                    else:
                        prop_schema = _make_nullable_wire_schema(prop_schema)
                        decode_rules.append(
                            {
                                "path": prop_ptr,
                                "steps": prop_steps,
                                "op": "null-sentinel-to-missing",
                            }
                        )
                        reversible = True
                        diagnostics.append(
                            {
                                "path": prop_ptr,
                                "code": "OPTIONAL_ENCODED_AS_NULL_SENTINEL",
                                "fidelity": "reversible",
                                "enforcement": "grammar",
                                "distinction_lost": False,
                                "message": f"Optional non-nullable field '{prop_name}' encoded as required nullable for {target_id}.",
                                "action": "Decode wire null back to missing via field-rules decoder before runtime validation.",
                            }
                        )
                compiled_props[prop_name] = prop_schema

            out["properties"] = compiled_props
            if profile["all_properties_required"]:
                out["required"] = sorted(compiled_props.keys())
            elif profile.get("require_explicit_empty_required") and "required" not in out:
                out["required"] = []

        if node_type == "array" or "items" in out:
            if isinstance(out.get("items"), dict):
                out["items"] = _compile_node(
                    out["items"],
                    f"{pointer}/*",
                    [*steps, {"kind": "array_item"}],
                )

        for comp in ("anyOf", "oneOf", "allOf"):
            branches = out.get(comp)
            if isinstance(branches, list):
                compiled_branches: List[Any] = []
                for idx, branch in enumerate(branches):
                    if isinstance(branch, dict):
                        compiled_branches.append(
                            _compile_node(branch, f"{pointer}/{comp}/{idx}", steps)
                        )
                    else:
                        compiled_branches.append(branch)
                out[comp] = compiled_branches

        return out

    metrics = _count_schema_metrics(source_schema)
    wire = _canonicalize(_compile_node(source_schema, ""))

    if (
        profile["max_optional_per_tool"] is not None
        and metrics["optional"] > profile["max_optional_per_tool"]
    ):
        unsupported = True
        diagnostics.append(
            {
                "path": "/",
                "code": "PER_TOOL_OPTIONAL_BUDGET_EXCEEDED",
                "fidelity": "unsupported",
                "enforcement": "none",
                "distinction_lost": False,
                "message": (
                    f"Tool '{tool_name}' has {metrics['optional']} optional params "
                    f"(limit {profile['max_optional_per_tool']} on {target_id})."
                ),
                "action": "Reduce optional parameters or disable strict mode for this tool on this target.",
            }
        )

    if (
        profile["max_union_per_tool"] is not None
        and metrics["unions"] > profile["max_union_per_tool"]
    ):
        unsupported = True
        diagnostics.append(
            {
                "path": "/",
                "code": "PER_TOOL_UNION_BUDGET_EXCEEDED",
                "fidelity": "unsupported",
                "enforcement": "none",
                "distinction_lost": False,
                "message": (
                    f"Tool '{tool_name}' has {metrics['unions']} union params "
                    f"(limit {profile['max_union_per_tool']} on {target_id})."
                ),
                "action": "Flatten union types or disable strict mode for this tool.",
            }
        )

    if unsupported:
        fidelity = "unsupported"
        wire_out = None
        decoder: Dict[str, Any] = {"kind": "none"}
    else:
        fidelity = "lossy" if lossy else ("reversible" if reversible else "exact")
        wire_out = wire
        decoder = (
            {"kind": "field-rules", "rules": decode_rules}
            if decode_rules
            else {"kind": "identity"}
        )

    return {
        "targetId": target_id,
        "verifiedAt": profile["verified_at"],
        "toolName": tool_name,
        "wireSchema": wire_out,
        "decoder": decoder,
        "fidelity": fidelity,
        "diagnostics": diagnostics,
        "metrics": metrics,
    }


def decode_wire_arguments(
    arguments: Dict[str, Any],
    decoder: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply per-path field-rules decoder (C04) without mutating required-nullable siblings."""
    if not isinstance(arguments, dict) or decoder.get("kind") != "field-rules":
        return copy.deepcopy(arguments)
    out = copy.deepcopy(arguments)
    for rule in decoder.get("rules") or []:
        if rule.get("op") != "null-sentinel-to-missing":
            continue
        steps = rule.get("steps")
        if isinstance(steps, list) and steps:
            _apply_null_sentinel_steps(out, steps)
            continue
        pointer = str(rule.get("path") or "")
        if not pointer.startswith("/"):
            continue
        segments = [
            seg.replace("~1", "/").replace("~0", "~")
            for seg in pointer[1:].split("/")
        ]
        _apply_null_sentinel_rule(out, segments)
    return out


def _apply_null_sentinel_steps(node: Any, steps: List[Dict[str, str]]) -> None:
    if not steps:
        return
    head, *tail = steps
    kind = head.get("kind")
    if kind == "array_item":
        if isinstance(node, list):
            for item in node:
                _apply_null_sentinel_steps(item, tail)
        return
    if kind != "key":
        return
    key_name = head.get("name", "")
    if not isinstance(node, dict) or key_name not in node:
        return
    if not tail:
        if node[key_name] is None:
            del node[key_name]
        return
    _apply_null_sentinel_steps(node[key_name], tail)


def _apply_null_sentinel_rule(node: Any, segments: List[str]) -> None:
    if not segments:
        return
    head, *tail = segments
    if head == "*":
        if isinstance(node, list):
            for item in node:
                _apply_null_sentinel_rule(item, tail)
        return
    if not isinstance(node, dict) or head not in node:
        return
    if not tail:
        if node[head] is None:
            del node[head]
        return
    _apply_null_sentinel_rule(node[head], tail)


def audit_catalog_for_target(
    tools: List[Dict[str, Any]],
    target_id: str,
) -> Dict[str, Any]:
    """Compile and audit an entire tool catalog against a target profile's aggregate budgets."""
    if target_id not in TARGET_PROFILES:
        raise ValueError(f"Unknown target profile: {target_id}")
    profile = TARGET_PROFILES[target_id]
    compiled_tools = [
        compile_input_schema_for_target(
            t["inputSchema"], target_id, tool_name=str(t.get("name") or "<tool>")
        )
        for t in tools
    ]
    total_fields = sum(r["metrics"]["fields"] for r in compiled_tools)
    total_optional = sum(r["metrics"]["optional"] for r in compiled_tools)
    total_unions = sum(r["metrics"]["unions"] for r in compiled_tools)
    max_optional_per_tool = max((r["metrics"]["optional"] for r in compiled_tools), default=0)
    max_input_bytes = max(
        (
            len(
                json.dumps(
                    t["inputSchema"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
                ).encode("utf-8")
            )
            for t in tools
        ),
        default=0,
    )
    catalog_bytes = len(
        json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )

    catalog_diagnostics: List[Dict[str, Any]] = []
    if profile["max_tools"] is not None and len(tools) > profile["max_tools"]:
        catalog_diagnostics.append(
            {
                "path": "$",
                "code": "CATALOG_TOOL_COUNT_EXCEEDED",
                "fidelity": "unsupported",
                "enforcement": "none",
                "distinction_lost": False,
                "message": f"Catalog has {len(tools)} tools (limit {profile['max_tools']} on {target_id}).",
                "action": "Use defer_loading / tool search or scope active strict tools.",
            }
        )
    if (
        profile["max_optional_total"] is not None
        and total_optional > profile["max_optional_total"]
    ):
        catalog_diagnostics.append(
            {
                "path": "$",
                "code": "CATALOG_OPTIONAL_BUDGET_EXCEEDED",
                "fidelity": "unsupported",
                "enforcement": "none",
                "distinction_lost": False,
                "message": (
                    f"Catalog has {total_optional} aggregate optional params across {len(tools)} tools "
                    f"(limit {profile['max_optional_total']} on {target_id})."
                ),
                "action": (
                    "Enable strict: true selectively on a core subset (<=24 optional params, e.g. "
                    f"{', '.join(ANTHROPIC_STRICT_CORE_TOOLS)}) or use non-strict / defer_loading for overflow tools; "
                    "never mark optional source fields required just to fit the wire budget."
                ),
            }
        )
    if (
        profile["max_union_total"] is not None
        and total_unions > profile["max_union_total"]
    ):
        catalog_diagnostics.append(
            {
                "path": "$",
                "code": "CATALOG_UNION_BUDGET_EXCEEDED",
                "fidelity": "unsupported",
                "enforcement": "none",
                "distinction_lost": False,
                "message": (
                    f"Catalog has {total_unions} aggregate union params "
                    f"(limit {profile['max_union_total']} on {target_id})."
                ),
                "action": "Eliminate unnecessary union types or reduce strict tools in one request.",
            }
        )
    if (
        profile["max_total_fields"] is not None
        and total_fields > profile["max_total_fields"]
    ):
        catalog_diagnostics.append(
            {
                "path": "$",
                "code": "CATALOG_FIELD_BUDGET_EXCEEDED",
                "fidelity": "unsupported",
                "enforcement": "none",
                "distinction_lost": False,
                "message": (
                    f"Catalog has {total_fields} total fields "
                    f"(limit {profile['max_total_fields']} on {target_id})."
                ),
                "action": "Scope the active tool subset to fit within the aggregate field budget.",
            }
        )

    unsupported_tools = [
        r["toolName"] for r in compiled_tools if r["fidelity"] == "unsupported"
    ]
    budget_ok = (len(catalog_diagnostics) == 0) and (len(unsupported_tools) == 0)

    return {
        "targetId": target_id,
        "verifiedAt": profile["verified_at"],
        "budgetOk": budget_ok,
        "toolCount": len(tools),
        "totalFields": total_fields,
        "totalOptionalParams": total_optional,
        "maxOptionalPerTool": max_optional_per_tool,
        "totalUnionParams": total_unions,
        "maxInputSchemaBytes": max_input_bytes,
        "catalogBytes": catalog_bytes,
        "unsupportedTools": unsupported_tools,
        "catalogDiagnostics": catalog_diagnostics,
        "tools": compiled_tools,
    }
