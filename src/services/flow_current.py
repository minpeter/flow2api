"""Current flow.google.com RPC implementation.

The public Flow web application exposes protobuf messages through Google
batchexecute.  This mixin overrides every runtime path that previously called
the retired Labs tRPC and AI Sandbox REST endpoints.
"""

import asyncio
import base64
from collections import OrderedDict
import json
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse

from curl_cffi import CurlInfo, CurlOpt
from curl_cffi.requests import AsyncSession

from ..core.config import config
from ..core.logger import debug_logger
from .browser_cookie_utils import (
    serialize_cookie_header_for_url,
    validate_flow_cookie_storage,
)
from .flow_cookies import FlowCookieJar
from . import flow_entities as _flow_entities

FLOW_VIDEO_UPLOAD_URL = "https://flow.google.com/upload/v1/flow/upload/video/{project_id}"
# Flow media status codes seen on as29s/jwpduf records: 1 = processing, 3 = ready.
FLOW_MEDIA_STATUS_READY = 3
FLOW_VIDEO_UPLOAD_READY_TIMEOUT_SECONDS = 180
FLOW_VIDEO_UPLOAD_POLL_INTERVAL_SECONDS = 2.0

# 视频提交被 PUBLIC_ERROR_UNUSUAL_ACTIVITY 拒绝时，同账号最多再重试的次数；
# 之后交给上层切换账号（同账号同 IP 立刻重试大概率仍被风控）。
UNUSUAL_ACTIVITY_SAME_TOKEN_RETRIES = 1

def _safe_updated_flow_cookies(owner, original) -> str:
    """读取 Cookie 最新快照，缺失实现时安全降级。

    旧版/自定义 flow_frontend 覆盖可能没有 get_updated_flow_cookies，
    直接调用会抛 AttributeError（历史报错：
    'FlowClient' object has no attribute 'get_updated_flow_cookies'）。
    """
    getter = getattr(owner, "get_updated_flow_cookies", None)
    if getter is None:
        return str(original or "").strip()
    try:
        return getter(original)
    except Exception:
        return str(original or "").strip()


def is_content_policy_error(error: Any) -> bool:
    """Content/safety policy refusal from Flow — client-side 400, not a token fault."""
    text = str(error or "").lower()
    return any(
        marker in text
        for marker in (
            "public_error_unsafe_generation",
            "public_error_prominent_people_filter_failed",
            "public_error_minor_detected",
            "public_error_child_safety",
            "public_error_sexual_content",
            "public_error_violence",
            "public_error_hate_speech",
            "content_policy_violation",
        )
    )


class ImageResultError(RuntimeError):
    """Post-acceptance result parse/resolve error: upstream already accepted submission."""

    outcome_unknown = True


FLOW_PAYGATE_TIER_BY_NUMBER: Dict[int, str] = {
    1: "PAYGATE_TIER_ONE",
    2: "PAYGATE_TIER_TWO",
    3: "PAYGATE_TIER_NOT_PAID",
    8: "PAYGATE_TIER_TIER1P5",
}


def _extract_nzlxg_paygate_tier(values: Any, credits: int) -> str:
    """Decode nzlxg PaygateTier enum from values[1] when present, falling back to credits."""
    if isinstance(values, list) and len(values) > 1:
        raw_tier = values[1]
        if isinstance(raw_tier, int) and not isinstance(raw_tier, bool):
            mapped = FLOW_PAYGATE_TIER_BY_NUMBER.get(raw_tier)
            if mapped:
                return mapped
        elif isinstance(raw_tier, str) and raw_tier.strip().upper().startswith("PAYGATE_TIER_"):
            return raw_tier.strip().upper()
    return "PAYGATE_TIER_ONE" if credits > 0 else "PAYGATE_TIER_NOT_PAID"


def _extract_nzlxg_next_refresh_at(values: Any) -> Optional[int]:
    """Extract next credit refresh Unix timestamp from nzlxg payload slot [6][0] when present."""
    if not isinstance(values, list) or len(values) <= 6:
        return None
    slot = values[6]
    if isinstance(slot, list) and slot and isinstance(slot[0], (int, float)) and not isinstance(slot[0], bool):
        ts = int(slot[0])
        if ts > 1_000_000_000:
            return ts
    if isinstance(slot, (int, float)) and not isinstance(slot, bool) and int(slot) > 1_000_000_000:
        return int(slot)
    return None


class CurrentFlowClientMixin:
    FRONTEND_ACCESS_TOKEN = "flow-frontend-cookie"
    CURRENT_IMAGE_MODELS = frozenset(
        {
            "BELUGA",
            "BELUGA_THINKING_MED",
            "BELUGA_VERTEX",
            "HARBOR_SEAL",
            "GEM_PIX_2",
            "GEM_PIX_VERTEX",
            "GEM_PIX_2_VERTEX",
            "GEM_PIX_PRO_VERTEX",
            "GEM_PIX_2_LITE_VERTEX",
            "PAPER_VOLCANO_VERTEX",
        }
    )

    def _get_runtime_config(self):
        raise NotImplementedError

    async def _frontend_cookie(
        self,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> str:
        return await self._resolve_flow_frontend_cookie_header(
            google_cookies=google_cookies,
            token_id=token_id,
        )

    @staticmethod
    def _normalize_media_name(media_name: str) -> str:
        normalized = str(media_name or "").strip().rstrip("/")
        if "/" in normalized:
            normalized = normalized.rsplit("/", 1)[-1]
        return normalized

    @classmethod
    def _find_uuid_value(
        cls,
        value: Any,
        excluded: Optional[set[str]] = None,
    ) -> str:
        excluded = excluded or set()
        if isinstance(value, str):
            for candidate in re.findall(
                r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
                value,
                re.IGNORECASE,
            ):
                if candidate.lower() not in {item.lower() for item in excluded}:
                    return candidate
            return ""
        if isinstance(value, list):
            for item in value:
                candidate = cls._find_uuid_value(item, excluded)
                if candidate:
                    return candidate
        elif isinstance(value, dict):
            for item in value.values():
                candidate = cls._find_uuid_value(item, excluded)
                if candidate:
                    return candidate
        return ""

    @classmethod
    def _find_media_url(cls, payload: Any) -> str:
        return cls._find_flow_content_url(
            payload, "video"
        ) or cls._find_flow_content_url(payload, "image")

    @classmethod
    def _find_encoded_media(cls, payload: Any) -> str:
        if isinstance(payload, str):
            if payload.startswith("https://"):
                return ""
            if len(payload) >= 512 and re.fullmatch(r"[A-Za-z0-9+/=_-]+", payload):
                return payload
            return ""
        if isinstance(payload, list):
            for item in payload:
                encoded = cls._find_encoded_media(item)
                if encoded:
                    return encoded
        elif isinstance(payload, dict):
            for item in payload.values():
                encoded = cls._find_encoded_media(item)
                if encoded:
                    return encoded
        return ""

    async def _current_rpc(
        self,
        *,
        rpc_id: str,
        argument: List[Any],
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
        project_id: Optional[str] = None,
        source_path: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Any:
        cookie_storage = await self._resolve_flow_frontend_cookie_storage(
            google_cookies=google_cookies,
            token_id=token_id,
        )
        return await self._call_flow_frontend_rpc(
            rpc_id=rpc_id,
            argument=argument,
            cookie_header="",
            timeout=timeout or self._get_control_plane_timeout(),
            project_id=project_id,
            source_path=source_path,
            cookie_storage=cookie_storage,
            token_id=token_id,
        )

    async def st_to_at(
        self,
        st: str = "",
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> dict:
        if str(google_cookies or "").strip():
            validate_flow_cookie_storage(google_cookies)
        google_cookies = await self._resolve_flow_frontend_cookie_storage(
            google_cookies=google_cookies, token_id=token_id
        )
        credits = await self.get_credits(
            self.FRONTEND_ACCESS_TOKEN,
            google_cookies=google_cookies,
            token_id=token_id,
        )
        expires = datetime.now(timezone.utc) + timedelta(minutes=55)
        return {
            "access_token": self.FRONTEND_ACCESS_TOKEN,
            "expires": expires.isoformat().replace("+00:00", "Z"),
            "user": {},
            "credits": credits.get("credits", 0),
            "userPaygateTier": credits.get("userPaygateTier"),
            "nextRefreshAt": credits.get("nextRefreshAt"),
            "google_cookies": _safe_updated_flow_cookies(self, google_cookies),
        }

    async def create_project(
        self,
        st: str,
        title: str,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> str:
        payload = await self._current_rpc(
            rpc_id="jHPbke",
            argument=["projects/*", [None, [title]], [None, 22]],
            google_cookies=google_cookies,
            token_id=token_id,
            timeout=max(self._get_control_plane_timeout(), 20),
        )
        project_id = self._extract_flow_project_id(payload)
        if not project_id:
            raise RuntimeError("Flow frontend createProject response missing projectId")
        return project_id

    async def delete_project(
        self,
        st: str,
        project_id: str,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> None:
        await self._current_rpc(
            rpc_id="QI2zvc",
            argument=[project_id],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
        )

    async def rename_project(
        self,
        st: str,
        project_id: str,
        title: str,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> dict:
        cleaned_project_id = str(project_id or "").strip()
        cleaned_title = str(title or "").strip()
        if not cleaned_project_id:
            raise ValueError("project_id cannot be empty")
        if not cleaned_title:
            raise ValueError("title cannot be empty")
        payload = await self._current_rpc(
            rpc_id="o8DA4",
            argument=[cleaned_project_id, cleaned_title],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=cleaned_project_id,
        )
        return {
            "projectId": cleaned_project_id,
            "title": cleaned_title,
            "raw": payload,
            "frontendRpc": "o8DA4",
        }

    async def list_project_media(
        self,
        st: str,
        project_id: str,
        *,
        page_size: int = 50,
        page_token: Optional[str] = None,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> dict:
        cleaned_project_id = str(project_id or "").strip()
        if cleaned_project_id.startswith("projects/"):
            cleaned_project_id = cleaned_project_id[len("projects/"):].strip()
        if not cleaned_project_id:
            raise ValueError("project_id cannot be empty")
        limit = max(1, min(int(page_size or 50), 200))
        try:
            offset = max(0, int(str(page_token).strip())) if page_token is not None and str(page_token).strip() else 0
        except Exception:
            offset = 0
        payload = await self._current_rpc(
            rpc_id="Zzl0ze",
            argument=[f"projects/{cleaned_project_id}"],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=cleaned_project_id,
        )
        items: List[dict] = []
        seen_ids: set[str] = set()

        # Parse real Flow _.Ky response:
        #   payload[1]: workflow summaries [workflow_id, ..., [title, [sec, nsec], ..., primary_media_id, ...], project_id]
        #   payload[2]: _.fy media entities [media_id, project_id, workflow_id, ..., meta, image_info?, video_info?, ...]
        workflow_titles: Dict[str, str] = {}
        if isinstance(payload, list) and len(payload) > 1 and isinstance(payload[1], list):
            for wf in payload[1]:
                if isinstance(wf, list) and len(wf) >= 4 and isinstance(wf[0], str):
                    wf_meta = wf[3] if isinstance(wf[3], list) else None
                    if wf_meta and isinstance(wf_meta[0], str) and wf_meta[0].strip():
                        workflow_titles[wf[0]] = wf_meta[0].strip()

        def _extract_model_key(meta: Any) -> Optional[str]:
            if not isinstance(meta, list) or len(meta) <= 6 or not isinstance(meta[6], list):
                return None
            gen_info = meta[6]
            if len(gen_info) > 1 and isinstance(gen_info[1], list) and gen_info[1]:
                first = gen_info[1][0]
                if isinstance(first, list) and first and isinstance(first[0], str):
                    return first[0].strip() or None
            return None

        if isinstance(payload, list) and len(payload) > 2 and isinstance(payload[2], list):
            for entry in payload[2]:
                if not isinstance(entry, list) or len(entry) < 6 or not isinstance(entry[0], str):
                    continue
                media_id = self._normalize_media_name(entry[0])
                if not media_id or media_id in seen_ids:
                    continue
                entry_project_id = str(entry[1] or cleaned_project_id) if len(entry) > 1 else cleaned_project_id
                workflow_id = str(entry[2] or "") if len(entry) > 2 and entry[2] else None
                meta = entry[5] if isinstance(entry[5], list) else []
                created_sec: Optional[int] = None
                if meta and isinstance(meta[0], list) and meta[0] and isinstance(meta[0][0], (int, float)):
                    created_sec = int(meta[0][0])
                prompt = str(meta[1]).strip() if len(meta) > 1 and isinstance(meta[1], str) and meta[1].strip() else None
                size_bytes = int(meta[13]) if len(meta) > 13 and isinstance(meta[13], (int, float)) else None
                model_key = _extract_model_key(meta)

                img_info = entry[6] if len(entry) > 6 and isinstance(entry[6], list) else None
                vid_info = entry[7] if len(entry) > 7 and isinstance(entry[7], list) else None
                aud_info = entry[10] if len(entry) > 10 and isinstance(entry[10], list) else None

                media_type = "unknown"
                mime_type = None
                width = None
                height = None
                if vid_info is not None:
                    media_type = "video"
                    mime_type = "video/mp4"
                elif img_info is not None:
                    media_type = "image"
                    if len(img_info) > 1 and isinstance(img_info[1], list) and len(img_info[1]) > 6 and isinstance(img_info[1][6], str):
                        mime_type = img_info[1][6]
                    if len(img_info) > 2 and isinstance(img_info[2], list) and len(img_info[2]) >= 2:
                        if isinstance(img_info[2][0], (int, float)) and isinstance(img_info[2][1], (int, float)):
                            width, height = int(img_info[2][0]), int(img_info[2][1])
                elif aud_info is not None:
                    media_type = "audio"

                video_url = self._find_flow_content_url(entry, "video")
                image_url = self._find_flow_content_url(entry, "image")
                audio_url = self._extract_frontend_audio_url(entry)
                any_url = video_url or image_url or audio_url or self._find_media_url(entry)

                seen_ids.add(media_id)
                item: Dict[str, Any] = {
                    "mediaId": media_id,
                    "projectId": entry_project_id,
                    "mediaType": media_type,
                }
                if workflow_id:
                    item["workflowId"] = workflow_id
                    if workflow_id in workflow_titles:
                        item["title"] = workflow_titles[workflow_id]
                if prompt:
                    item["prompt"] = prompt
                if model_key:
                    item["modelKey"] = model_key
                if mime_type:
                    item["mimeType"] = mime_type
                if width is not None and height is not None:
                    item["width"] = width
                    item["height"] = height
                if size_bytes is not None:
                    item["sizeBytes"] = size_bytes
                if created_sec is not None:
                    item["createdAt"] = created_sec
                if video_url:
                    item["videoUrl"] = video_url
                if image_url:
                    item["imageUrl"] = image_url
                if audio_url:
                    item["audioUrl"] = audio_url
                if any_url:
                    item["url"] = any_url
                items.append(item)

        if items:
            items.sort(key=lambda it: int(it.get("createdAt") or 0), reverse=True)
        else:
            def _collect_entries(node: Any) -> None:
                if isinstance(node, list):
                    if (
                        node
                        and isinstance(node[0], str)
                        and len(node[0]) >= 8
                        and not node[0].startswith("http")
                    ):
                        media_id = self._normalize_media_name(node[0])
                        video_url = self._find_flow_content_url(node, "video")
                        image_url = self._find_flow_content_url(node, "image")
                        audio_url = self._extract_frontend_audio_url(node)
                        any_url = video_url or image_url or audio_url or self._find_media_url(node)
                        if media_id and any_url and media_id not in seen_ids:
                            seen_ids.add(media_id)
                            items.append(
                                {
                                    "mediaId": media_id,
                                    "videoUrl": video_url,
                                    "imageUrl": image_url,
                                    "audioUrl": audio_url,
                                    "url": any_url,
                                }
                            )
                            return
                    for child in node:
                        _collect_entries(child)
                elif isinstance(node, dict):
                    for child in node.values():
                        _collect_entries(child)

            _collect_entries(payload)

        total_count = len(items)
        sliced_items = items[offset : offset + limit]
        next_page_token = str(offset + limit) if (offset + limit) < total_count else None
        return {
            "projectId": cleaned_project_id,
            "items": sliced_items,
            "count": len(sliced_items),
            "totalCount": total_count,
            "nextPageToken": next_page_token,
            "raw": payload,
            "frontendRpc": "Zzl0ze",
        }

    async def dismiss_upload_consent(
        self,
        st: str,
        project_id: Optional[str] = None,
        *,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> dict:
        cleaned_project_id = str(project_id or "").strip() or None
        last_exc: Optional[Exception] = None
        for rpc_id in ("JJH6Ub", "NfrxTb"):
            try:
                payload = await self._current_rpc(
                    rpc_id=rpc_id,
                    argument=[cleaned_project_id] if cleaned_project_id else [],
                    google_cookies=google_cookies,
                    token_id=token_id,
                    project_id=cleaned_project_id,
                )
                return {
                    "dismissed": True,
                    "projectId": cleaned_project_id or "",
                    "raw": payload,
                    "frontendRpc": rpc_id,
                }
            except Exception as exc:
                last_exc = exc
        if last_exc is not None:
            raise last_exc
        return {"dismissed": False, "projectId": cleaned_project_id or ""}

    async def get_credits(
        self,
        at: str = "",
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> dict:
        payload = await self._current_rpc(
            rpc_id="nzlxg",
            argument=[],
            google_cookies=google_cookies,
            token_id=token_id,
        )
        values = payload if isinstance(payload, list) else []
        credits = next(
            (
                int(value)
                for value in values
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            ),
            0,
        )
        next_refresh_at = _extract_nzlxg_next_refresh_at(values)
        return {
            "credits": credits,
            "userPaygateTier": _extract_nzlxg_paygate_tier(values, credits),
            "nextRefreshAt": next_refresh_at,
            "frontendRpc": "nzlxg",
        }

    async def get_media(
        self,
        at: str,
        media_name: str,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
        project_id: Optional[str] = None,
        operation_id: Optional[str] = None,
        *,
        max_attempts: int = 3,
        retry_delays: Tuple[float, ...] = (1.5, 3.0),
    ) -> dict:
        normalized_name = self._normalize_media_name(media_name)
        normalized_operation = self._normalize_media_name(operation_id or "")
        attempts = max(1, int(max_attempts))
        payload = None
        last_exc: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                payload = await self._current_rpc(
                    rpc_id="as29s",
                    argument=[normalized_operation or normalized_name],
                    google_cookies=google_cookies,
                    token_id=token_id,
                    project_id=project_id,
                    source_path=(
                        f"/project/{project_id}/edit/{normalized_name}"
                        if project_id
                        else None
                    ),
                )
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if self._is_frontend_auth_error(exc):
                    raise
                msg = str(exc).upper()
                is_transient_not_found = (
                    "NOT_FOUND" in msg or "CODE=[5]" in msg or "CODE=5" in msg
                )
                if not is_transient_not_found or attempt + 1 >= attempts:
                    raise
                delay = (
                    float(retry_delays[min(attempt, len(retry_delays) - 1)])
                    if retry_delays
                    else 1.0
                )
                await asyncio.sleep(max(0.0, delay))
        if last_exc is not None:
            raise last_exc
        media_url = self._find_media_url(payload)
        typed_video_url = self._find_flow_content_url(payload, "video")
        typed_image_url = self._find_flow_content_url(payload, "image")
        audio_url = self._extract_frontend_audio_url(payload)
        video_url = typed_video_url or (
            media_url
            if media_url and "/image/" not in media_url and not typed_image_url
            else ""
        )
        image_url = typed_image_url or (
            media_url
            if media_url and "/video/" not in media_url and not typed_video_url
            else ""
        )
        project_id = (
            str(payload[1] or "")
            if isinstance(payload, list) and len(payload) > 1
            else ""
        )
        return {
            "name": normalized_name,
            "projectId": project_id,
            "videoUrl": video_url,
            "imageUrl": image_url,
            "video": {
                "fifeUrl": video_url,
                "generatedVideo": {"fifeUrl": video_url},
            },
            "image": {"generatedImage": {"fifeUrl": image_url}},
            "audio": {
                "fifeUrl": audio_url,
                "generatedAudio": {"fifeUrl": audio_url},
            },
            "raw": payload,
            "frontendRpc": "as29s",
        }

    async def get_media_url_redirect(
        self,
        st: str,
        media_name: str,
        media_url_type: str = "MEDIA_URL_TYPE_FULL_MEDIA",
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
        project_id: Optional[str] = None,
    ) -> Optional[str]:
        media = await self.get_media(
            self.FRONTEND_ACCESS_TOKEN,
            media_name,
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
        )
        return str((media.get("video") or {}).get("fifeUrl") or "").strip() or None

    async def delete_media(
        self,
        st: str,
        media_names: List[str],
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
        project_id: Optional[str] = None,
    ) -> None:
        names = [self._normalize_media_name(name) for name in media_names if name]
        if not names:
            return
        await self._current_rpc(
            rpc_id="cz8Z4b",
            argument=[names, None, project_id],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
        )

    async def archive_media(
        self,
        st: str,
        media_names: List[str],
        *,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
        project_id: Optional[str] = None,
    ) -> dict:
        names = [self._normalize_media_name(name) for name in media_names if name]
        if not names:
            return {"archived": [], "projectId": project_id or "", "frontendRpc": "pGCYOe"}
        payload = await self._current_rpc(
            rpc_id="pGCYOe",
            argument=[names, True, project_id],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
        )
        return {
            "archived": names,
            "projectId": project_id or "",
            "raw": payload,
            "frontendRpc": "pGCYOe",
        }

    async def cancel_media_generation(
        self,
        media_id: str,
        *,
        at: Optional[str] = None,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
        project_id: Optional[str] = None,
        timeout: int = 30,
    ) -> dict:
        """Cancel an in-flight/scheduled Flow media generation via CK0Pk (FlowService.CancelMediaGeneration)."""
        normalized_id = self._normalize_media_name(media_id)
        if not normalized_id:
            raise ValueError("media_id cannot be empty")
        payload = await self._current_rpc(
            rpc_id="CK0Pk",
            argument=[normalized_id],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
            timeout=max(10, int(timeout or 30)),
        )
        return {
            "cancelled": True,
            "mediaId": normalized_id,
            "projectId": project_id or "",
            "raw": payload,
            "frontendRpc": "CK0Pk",
        }

    async def restore_media(
        self,
        st: str,
        media_names: List[str],
        *,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
        project_id: Optional[str] = None,
    ) -> dict:
        names = [self._normalize_media_name(name) for name in media_names if name]
        if not names:
            return {"restored": [], "projectId": project_id or "", "frontendRpc": "pGCYOe"}
        payload = await self._current_rpc(
            rpc_id="pGCYOe",
            argument=[names, False, project_id],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
        )
        return {
            "restored": names,
            "projectId": project_id or "",
            "raw": payload,
            "frontendRpc": "pGCYOe",
        }

    async def upload_image(
        self,
        at: str,
        image_bytes: bytes,
        aspect_ratio: str = "IMAGE_ASPECT_RATIO_LANDSCAPE",
        project_id: Optional[str] = None,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
    ) -> str:
        normalized_project_id = str(project_id or "").strip()
        if not normalized_project_id:
            raise ValueError("Flow frontend image upload requires project_id")
        mime_type = self._detect_image_mime_type(image_bytes)
        extension = "png" if "png" in mime_type else "jpg"
        filename = f"flow2api_{uuid.uuid4().hex[:12]}.{extension}"
        recaptcha_token, browser_id = await self._get_recaptcha_token(
            normalized_project_id,
            action="UPLOAD_IMAGE",
            token_id=token_id,
            website_url=self._build_flow_frontend_project_page_url(
                normalized_project_id
            ),
        )
        is_lease_ref = isinstance(browser_id, str) and ":lease-" in browser_id
        if not recaptcha_token:
            try:
                if is_lease_ref:
                    await self._notify_browser_captcha_request_finished(
                        browser_id, success=False
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)
            except Exception:
                pass
            raise RuntimeError("Failed to obtain reCAPTCHA token for image upload")
        # Release browser-slot exclusivity BEFORE the 10-15s curl_cffi HTTP upload
        # while keeping the full lease alive (for `:lease-` refs) so post-RPC WAF
        # reporting retains generation/token guards and `finally:` exits probe mode.
        upload_slot_id: Optional[int] = None
        orig_browser_id = browser_id
        upload_succeeded = False
        if is_lease_ref:
            release_for_http = getattr(
                self, "_release_browser_captcha_slot_for_http", None
            )
            if release_for_http is not None:
                await release_for_http(browser_id)
        elif browser_id is not None:
            try:
                from .browser_captcha import BrowserCaptchaService

                upload_slot_id, _ = BrowserCaptchaService._parse_browser_ref(browser_id)
            except Exception:
                upload_slot_id = None
            await self._notify_browser_captcha_request_finished(browser_id)
            browser_id = None
        try:
            context = self._frontend_project_context(
                normalized_project_id,
                recaptcha_token,
            )
            payload = await self._current_rpc(
                rpc_id="maseQ",
                argument=[
                    context,
                    base64.b64encode(image_bytes).decode("ascii"),
                    mime_type,
                    1,
                    None,
                    None,
                    None,
                    None,
                    filename,
                    None,
                    str(uuid.uuid4()).upper(),
                    str(uuid.uuid4()).upper(),
                ],
                google_cookies=google_cookies,
                token_id=token_id,
                project_id=normalized_project_id,
                timeout=max(self._get_control_plane_timeout(), 90),
            )
            upload_succeeded = True
            media_url = self._find_flow_content_url(payload, "image")
            media_id = ""
            if media_url:
                match = re.search(r"/image/([0-9a-f-]{36})", media_url, re.I)
                media_id = match.group(1) if match else ""
            media_id = media_id or self._find_uuid_value(
                payload,
                excluded={normalized_project_id},
            )
            if not media_id:
                raise RuntimeError("Flow frontend upload response missing mediaId")
            await self.record_media_origin(
                media_id, token_id, normalized_project_id, "upload"
            )
            return media_id
        except Exception as upload_err:
            report_target = orig_browser_id if is_lease_ref else upload_slot_id
            if report_target is not None and config.captcha_method == "browser":
                try:
                    from .browser_captcha import BrowserCaptchaService

                    if BrowserCaptchaService._is_recaptcha_rejection(str(upload_err)):
                        service = await BrowserCaptchaService.get_instance(self.db)
                        await service.report_error(
                            report_target, error_reason=str(upload_err)
                        )
                except Exception:
                    pass
            raise
        finally:
            if browser_id is not None:
                if is_lease_ref:
                    await self._notify_browser_captcha_request_finished(
                        browser_id, success=upload_succeeded
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)

    # ========== Video upload (Omni video edit source) ==========

    @staticmethod
    def _flow_video_upload_headers(command: str, extra: Dict[str, str]) -> Dict[str, str]:
        """Headers of flow.google.com's resumable video upload (cookie-authenticated)."""
        headers = {
            "Accept": "*/*",
            "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
            "Origin": "https://flow.google.com",
            "Referer": "https://flow.google.com/",
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
            "X-Goog-Upload-Command": command,
        }
        headers.update(extra)
        return headers

    @staticmethod
    def _parse_flow_duration_seconds(value: Any) -> Optional[float]:
        """Parse Flow durations given as "5s"/"5.01s" or [seconds, nanos]."""
        if isinstance(value, str):
            match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)s\s*", value)
            return float(match.group(1)) if match else None
        if isinstance(value, list) and value and isinstance(value[0], (int, float)):
            nanos = value[1] if len(value) > 1 and isinstance(value[1], (int, float)) else 0
            return float(value[0]) + float(nanos) / 1_000_000_000
        return None

    @classmethod
    def _parse_flow_video_upload_response(cls, text: str) -> Dict[str, Any]:
        """Parse the finalize response of a resumable video upload."""
        try:
            body = json.loads(text)
        except (TypeError, ValueError) as error:
            raise RuntimeError("Flow video upload returned a non-JSON response") from error
        media = body.get("media") if isinstance(body, dict) else None
        media = media if isinstance(media, dict) else {}
        media_id = str(body.get("mediaId") or media.get("name") or "").strip()
        if not media_id:
            raise RuntimeError("Flow video upload response missing mediaId")
        dimensions = ((media.get("video") or {}).get("dimensions") or {})
        return {
            "mediaId": media_id,
            "width": dimensions.get("width"),
            "height": dimensions.get("height"),
            "durationSeconds": cls._parse_flow_duration_seconds(dimensions.get("length")),
        }

    @classmethod
    def _parse_flow_media_status(cls, payload: Any) -> Tuple[Optional[int], Optional[float]]:
        """Status code and video duration from an as29s media record.

        Record layout: [mediaId, projectId, workflowId, _, _, metadata, _, video]
        with metadata[8] = [status] and video[1] = [width, height, [sec, nanos]].
        """
        record = payload
        if isinstance(record, list) and record and isinstance(record[0], list):
            record = record[0]
        if not isinstance(record, list):
            return None, None
        metadata = record[5] if len(record) > 5 and isinstance(record[5], list) else []
        status_box = metadata[8] if len(metadata) > 8 else None
        status = (
            status_box[0]
            if isinstance(status_box, list) and status_box and isinstance(status_box[0], int)
            else None
        )
        video = record[7] if len(record) > 7 and isinstance(record[7], list) else []
        dims = video[1] if len(video) > 1 and isinstance(video[1], list) else []
        duration = cls._parse_flow_duration_seconds(dims[2]) if len(dims) > 2 else None
        return status, duration

    async def _wait_for_uploaded_video(
        self,
        media_id: str,
        project_id: str,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
    ) -> Optional[float]:
        """Poll as29s until Flow finishes processing an upload; return its duration."""
        deadline = time.monotonic() + FLOW_VIDEO_UPLOAD_READY_TIMEOUT_SECONDS
        last_status: Optional[int] = None
        while time.monotonic() < deadline:
            payload = await self._current_rpc(
                rpc_id="as29s",
                argument=[media_id, None, [1]],
                google_cookies=google_cookies,
                token_id=token_id,
                project_id=project_id,
            )
            last_status, duration = self._parse_flow_media_status(payload)
            if last_status == FLOW_MEDIA_STATUS_READY:
                return duration
            await asyncio.sleep(FLOW_VIDEO_UPLOAD_POLL_INTERVAL_SECONDS)
        raise RuntimeError(
            f"Flow video upload {media_id} not ready after "
            f"{FLOW_VIDEO_UPLOAD_READY_TIMEOUT_SECONDS}s (status={last_status})"
        )

    async def upload_video(
        self,
        at: str,
        video_bytes: bytes,
        project_id: Optional[str] = None,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
        file_name: Optional[str] = None,
        *,
        filename: Optional[str] = None,
        mime_type: Optional[str] = None,
        trim_start_ms: Optional[int] = None,
        trim_end_ms: Optional[int] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Upload a video into a Flow project; return {mediaId, durationSeconds, ...}.

        Uses flow.google.com's resumable upload (start, then "upload, finalize")
        with the account's Google cookies, then waits until Flow has processed it.
        """
        normalized_project_id = str(project_id or "").strip()
        if not normalized_project_id:
            raise ValueError("Flow video upload requires project_id")
        if not video_bytes:
            raise ValueError("Flow video upload requires video bytes")
        cookie_storage = await self._resolve_flow_frontend_cookie_storage(
            google_cookies=google_cookies,
            token_id=token_id,
        )
        cookie_jar = FlowCookieJar(self.get_updated_flow_cookies(cookie_storage))
        start_url = FLOW_VIDEO_UPLOAD_URL.format(project_id=normalized_project_id)
        name = file_name or filename or f"flow2api_{uuid.uuid4().hex[:12]}.mp4"
        encoded_slug = quote(str(name), safe=".-_")
        req_timeout = max(self._get_control_plane_timeout(), int(timeout or 300))

        start_extra_headers: Dict[str, str] = {
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Header-Content-Length": str(len(video_bytes)),
            "slug": encoded_slug,
        }
        if mime_type:
            start_extra_headers["X-Goog-Upload-Header-Content-Type"] = mime_type
        if trim_start_ms is not None:
            start_extra_headers["x-trim-start"] = str(int(trim_start_ms))
        if trim_end_ms is not None:
            start_extra_headers["x-trim-end"] = str(int(trim_end_ms))

        start_headers: Dict[str, str] = {}
        await self._make_text_request(
            method="POST",
            url=start_url,
            headers=self._flow_video_upload_headers("start", start_extra_headers),
            raw_body=b"",
            timeout=req_timeout,
            apply_default_client_headers=False,
            redact_sensitive_logs=True,
            cookie_jar=cookie_jar,
            response_headers_out=start_headers,
        )
        upload_url = start_headers.get("x-goog-upload-url", "").strip()
        if not upload_url.startswith("https://flow.google.com/upload/"):
            raise RuntimeError("Flow video upload start returned no upload URL")

        finalize_text = await self._make_text_request(
            method="POST",
            url=upload_url,
            headers=self._flow_video_upload_headers(
                "upload, finalize",
                {"X-Goog-Upload-Offset": "0", "slug": encoded_slug},
            ),
            raw_body=video_bytes,
            timeout=req_timeout,
            apply_default_client_headers=False,
            redact_sensitive_logs=True,
            cookie_jar=cookie_jar,
        )
        self._remember_flow_cookies(cookie_storage, cookie_jar)
        uploaded = self._parse_flow_video_upload_response(finalize_text)
        ready_duration = await self._wait_for_uploaded_video(
            uploaded["mediaId"],
            normalized_project_id,
            token_id=token_id,
            google_cookies=google_cookies,
        )
        if ready_duration:
            uploaded["durationSeconds"] = ready_duration
        if not uploaded.get("durationSeconds"):
            raise RuntimeError("Flow video upload did not report the video duration")
        debug_logger.log_info(
            f"[VIDEO UPLOAD] {uploaded['mediaId']} ready, "
            f"{uploaded['durationSeconds']:.2f}s"
        )
        return uploaded

    def _resolve_image_request_timeout(
        self,
        *,
        model_name: str,
        thinking_level: Optional[Any] = None,
    ) -> int:
        configured = int(self._get_runtime_config().flow_image_request_timeout or 90)
        is_thinking = (
            thinking_level is not None
            or "THINKING" in str(model_name or "").upper()
        )
        return max(configured, 150 if is_thinking else 90)

    async def generate_image(
        self,
        at: str,
        project_id: str,
        prompt: str,
        model_name: str,
        aspect_ratio: str,
        image_inputs: Optional[List[Dict]] = None,
        token_id: Optional[int] = None,
        token_image_concurrency: Optional[int] = None,
        progress_callback: Optional[Callable[[str, int], Awaitable[None]]] = None,
        google_cookies: Optional[str] = None,
        thinking_level: Optional[Any] = None,
        segment_edits: Optional[List[Any]] = None,
        image_resolution: Optional[Any] = None,
        image_count: int = 1,
        seed: Optional[int] = None,
        character_ids: Optional[List[str]] = None,
        character_entity_id: Optional[str] = None,
        character_slot: int = 0,
    ) -> tuple[dict, str, Dict[str, Any]]:
        # Older internal callers may still use the retired Nano Banana 2 key.
        # Update it before submission; never retry an unavailable current model
        # with a retired upstream field.
        if model_name == "NARWHAL":
            model_name = "BELUGA"
        if model_name not in self.CURRENT_IMAGE_MODELS:
            raise ValueError(f"Unsupported Flow image model: {model_name}")
        await self._frontend_cookie(google_cookies, token_id)
        max_retries = max(1, int(self._get_runtime_config().flow_max_retries or 1))
        trace: Dict[str, Any] = {"max_retries": max_retries, "generation_attempts": []}
        last_error: Optional[Exception] = None
        cookie_storage = await self._resolve_flow_frontend_cookie_storage(
            google_cookies=google_cookies,
            token_id=token_id,
        )
        if not str(cookie_storage or "").strip():
            raise RuntimeError("Flow frontend generation requires Google session cookies")
        for retry_attempt in range(max_retries):
            started_at = time.time()
            browser_id = None
            submission_accepted = False
            attempt = {
                "attempt": retry_attempt + 1, "recaptcha_ok": False,
                "image_model_name": model_name,
            }
            try:
                if progress_callback:
                    await progress_callback("solving_image_captcha", 38)
                # The selected captcha provider supplies a token; the main
                # client always submits explicit model and generation parameters.
                captcha_started_at = time.time()
                token, browser_id = await self._get_recaptcha_token(
                    project_id,
                    action="IMAGE_GENERATION",
                    token_id=token_id,
                    website_url=self._build_flow_frontend_project_page_url(project_id),
                )
                captcha_elapsed = time.time() - captcha_started_at
                attempt["recaptcha_ms"] = int(captcha_elapsed * 1000)
                attempt["recaptcha_ok"] = bool(token)
                if not token:
                    raise RuntimeError("Failed to obtain reCAPTCHA token")
                # Release browser-slot exclusivity before the 25-50s curl_cffi ogiZ0b
                # HTTP RPC so concurrent requests for the same token can reuse its warm
                # tab without 12s affinity stalls or foreign-slot evictions.
                release_for_http = getattr(
                    self, "_release_browser_captcha_slot_for_http", None
                )
                if release_for_http is not None:
                    await release_for_http(browser_id)
                if progress_callback:
                    await progress_callback("submitting_image", 48)
                session_id = str(uuid.uuid4()).upper()
                image_arg = self._build_frontend_image_generation_argument(
                    project_id=project_id,
                    prompt=prompt,
                    model_name=model_name,
                    aspect_ratio=aspect_ratio,
                    recaptcha_token=token,
                    session_id=session_id,
                    image_inputs=image_inputs,
                    thinking_level=thinking_level,
                    segment_edits=segment_edits,
                    image_resolution=image_resolution,
                    image_count=image_count,
                    seed=seed,
                    character_ids=character_ids,
                    character_entity_id=character_entity_id,
                    character_slot=character_slot,
                )
                image_timeout = self._resolve_image_request_timeout(
                    model_name=model_name,
                    thinking_level=thinking_level,
                )
                used_async_rpc = False
                try:
                    payload = await self._current_rpc(
                        rpc_id="ogiZ0b",
                        argument=image_arg,
                        google_cookies=google_cookies,
                        token_id=token_id,
                        project_id=project_id,
                        timeout=image_timeout,
                    )
                except Exception as ogiz_err:
                    err_low = str(ogiz_err).lower()
                    if any(
                        marker in err_low
                        for marker in ("unimplemented", "code=12", "code=[12]", "http 404", "code=404")
                    ) and "ogi" in err_low:
                        debug_logger.log_warning(
                            f"[FLOW_CURRENT] ogiZ0b retired/unavailable ({ogiz_err}); falling back to async Z9cAtf + iFxMud"
                        )
                        payload = await self._current_rpc(
                            rpc_id="Z9cAtf",
                            argument=image_arg,
                            google_cookies=google_cookies,
                            token_id=token_id,
                            project_id=project_id,
                            timeout=image_timeout,
                        )
                        used_async_rpc = True
                    else:
                        raise
                submission_accepted = True
                try:
                    if used_async_rpc:
                        result = await self._resolve_async_image_operations(
                            payload,
                            project_id=project_id,
                            timeout=image_timeout,
                            token_id=token_id,
                            google_cookies=cookie_storage,
                        )
                    else:
                        try:
                            result = await self._resolve_frontend_image_generation_response(
                                payload,
                                google_cookies=cookie_storage,
                                token_id=token_id,
                                project_id=project_id,
                            )
                        except Exception as sync_resolve_err:
                            # If ogiZ0b returned async operation UUIDs without immediate URLs, poll via iFxMud.
                            op_ids = self._extract_async_operation_ids(
                                payload, excluded={project_id}
                            )
                            if op_ids and not self._is_frontend_auth_error(sync_resolve_err):
                                result = await self._resolve_async_image_operations(
                                    payload,
                                    project_id=project_id,
                                    timeout=image_timeout,
                                    token_id=token_id,
                                    google_cookies=cookie_storage,
                                )
                            else:
                                raise
                except Exception as resolve_err:
                    if isinstance(resolve_err, ImageResultError) or getattr(
                        resolve_err, "outcome_unknown", False
                    ):
                        raise
                    raise ImageResultError(str(resolve_err)) from resolve_err
                # Flow returns at most four images per generation.
                for item in result.get("media", []):
                    if isinstance(item, dict):
                        await self.record_media_origin(
                            item.get("name"), token_id, project_id, "generate"
                        )
                attempt["success"] = True
                attempt["duration_ms"] = int((time.time() - started_at) * 1000)
                trace["generation_attempts"].append(attempt)
                trace["final_success_attempt"] = retry_attempt + 1
                if retry_attempt > 0 and any(
                    "unusual_activity" in str(prev.get("error") or "").lower()
                    for prev in trace["generation_attempts"][:-1]
                ):
                    try:
                        from ..core.monitoring import record_waf_retry

                        record_waf_retry("image", recovered=True)
                    except Exception:
                        pass
                if token_id is not None and isinstance(result, dict):
                    for item in result.get("media") or []:
                        if not isinstance(item, dict):
                            continue
                        mid = (
                            item.get("name")
                            or ((item.get("image") or {}).get("generatedImage") or {}).get(
                                "mediaGenerationId"
                            )
                        )
                        if mid:
                            await self.record_media_origin(
                                str(mid), token_id, project_id, source="generate"
                            )
                return result, session_id, trace
            except Exception as error:
                last_error = error
                attempt["success"] = False
                attempt["error"] = str(error)[:240]
                attempt["duration_ms"] = int((time.time() - started_at) * 1000)
                trace["generation_attempts"].append(attempt)
                try:
                    setattr(error, "_upstream_trace", trace)
                except Exception:
                    pass
                if is_content_policy_error(error):
                    raise
                if submission_accepted:
                    if isinstance(error, ImageResultError):
                        raise
                    wrapped = ImageResultError(str(error))
                    try:
                        setattr(wrapped, "_upstream_trace", trace)
                    except Exception:
                        pass
                    raise wrapped from error
                if (
                    bool(getattr(error, "outcome_unknown", False))
                    or bool(getattr(error, "submission_uncertain", False))
                ):
                    raise
                retry_handler = getattr(
                    self, "_handle_retryable_generation_error", None
                )
                should_retry = True
                if retry_handler is not None:
                    should_retry = bool(
                        await retry_handler(
                            error,
                            retry_attempt,
                            max_retries,
                            browser_id,
                            project_id,
                            "Personal image generation",
                        )
                    )
                if not should_retry or retry_attempt >= max_retries - 1:
                    if any(
                        "unusual_activity" in str(prev.get("error") or "").lower()
                        for prev in trace["generation_attempts"]
                    ):
                        try:
                            from ..core.monitoring import record_waf_retry

                            record_waf_retry("image", recovered=False)
                        except Exception:
                            pass
                    raise
            finally:
                if isinstance(browser_id, str) and ":lease-" in browser_id:
                    await self._notify_browser_captcha_request_finished(
                        browser_id, success=submission_accepted,
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)
        raise last_error or RuntimeError("Flow frontend image generation failed")

    def _extract_async_operation_ids(
        self, payload: Any, *, excluded: Optional[set] = None
    ) -> List[str]:
        excluded_norm = {str(x).strip().lower() for x in (excluded or set()) if x}
        found: List[str] = []
        seen: set = set()

        def walk(node: Any) -> None:
            if isinstance(node, str):
                cleaned = node.strip()
                low = cleaned.lower()
                if (
                    self._is_uuid(cleaned)
                    and low not in excluded_norm
                    and low not in seen
                ):
                    seen.add(low)
                    found.append(cleaned)
            elif isinstance(node, list):
                for item in node:
                    walk(item)
            elif isinstance(node, dict):
                for item in node.values():
                    walk(item)

        walk(payload)
        return found

    async def _resolve_async_image_operations(
        self,
        payload: Any,
        *,
        project_id: str,
        timeout: int = 300,
        poll_interval: int = 3,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Poll async Z9cAtf / ogiZ0b image operations via iFxMud (with as29s fallback)."""
        direct_media = self._extract_frontend_image_entries(payload)
        immediate = [
            {
                "name": mid,
                "image": {"generatedImage": {"fifeUrl": url}},
            }
            for mid, url in direct_media
            if url
        ]
        if immediate:
            return {"media": immediate, "frontendRpc": "Z9cAtf"}

        op_ids = self._extract_async_operation_ids(payload, excluded={project_id})
        if not op_ids:
            raise ImageResultError(
                "Async image RPC returned neither image URLs nor operation IDs"
            )

        deadline = time.monotonic() + max(int(timeout or 90), 15)
        resolved: Dict[str, str] = {}
        while time.monotonic() < deadline and len(resolved) < len(op_ids):
            pending = [oid for oid in op_ids if oid not in resolved]
            try:
                status_payload = await self._current_rpc(
                    rpc_id="iFxMud",
                    argument=[project_id, pending],
                    google_cookies=google_cookies,
                    token_id=token_id,
                    project_id=project_id,
                    timeout=30,
                )
                for mid, url in self._extract_frontend_image_entries(status_payload):
                    if url:
                        target_key = mid if mid in pending else pending[0]
                        resolved[target_key] = url
                # Also check single direct image URL (or signed lh3 URL) when polling 1 op
                if len(pending) == 1 and pending[0] not in resolved:
                    single_url = (
                        self._find_flow_content_url(status_payload, "image")
                        or self._find_media_url(status_payload)
                        or self._find_signed_lh3_image_url(status_payload)
                    )
                    if single_url:
                        resolved[pending[0]] = single_url
            except Exception as poll_err:
                if self._is_frontend_auth_error(poll_err):
                    raise
                # Fallback to as29s get_media per operation ID
                for oid in pending:
                    try:
                        media_payload = await self.get_media(
                            self.FRONTEND_ACCESS_TOKEN,
                            oid,
                            google_cookies=google_cookies,
                            token_id=token_id,
                            project_id=project_id,
                        )
                        url = str(
                            ((media_payload.get("image") or {}).get("generatedImage") or {}).get("fifeUrl")
                            or ""
                        ).strip()
                        if url:
                            resolved[oid] = url
                    except Exception:
                        continue
            if len(resolved) >= len(op_ids):
                break
            await asyncio.sleep(poll_interval)

        media = [
            {
                "name": oid,
                "image": {"generatedImage": {"fifeUrl": resolved[oid]}},
            }
            for oid in op_ids
            if oid in resolved
        ]
        if not media:
            raise ImageResultError(
                f"Async image operations timed out without media URLs: {op_ids}"
            )
        result = {"media": media, "frontendRpc": "Z9cAtf+iFxMud"}
        return await self._inline_signed_frontend_images(
            result,
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
        )

    async def _poll_async_image_media(
        self,
        *,
        project_id: str,
        media_id: str,
        operation_id: Optional[str] = None,
        timeout: int = 300,
        poll_interval: int = 3,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
    ) -> str:
        deadline = time.monotonic() + max(int(timeout or 90), 10)
        lookup_id = self._normalize_media_name(operation_id or media_id)
        while time.monotonic() < deadline:
            media_payload = await self.get_media(
                self.FRONTEND_ACCESS_TOKEN,
                media_id,
                google_cookies=google_cookies,
                token_id=token_id,
                project_id=project_id,
                operation_id=lookup_id if lookup_id != self._normalize_media_name(media_id) else None,
            )
            media_url = str(
                ((media_payload.get("image") or {}).get("generatedImage") or {}).get("fifeUrl")
                or ((media_payload.get("video") or {}).get("fifeUrl"))
                or ""
            ).strip()
            if media_url:
                return media_url
            await asyncio.sleep(poll_interval)
        raise RuntimeError(f"Flow async image operation timed out: {lookup_id}")

    async def upsample_image(
        self,
        at: str,
        project_id: str,
        media_id: str,
        target_resolution: str = "UPSAMPLE_IMAGE_RESOLUTION_4K",
        user_paygate_tier: str = "PAYGATE_TIER_NOT_PAID",
        session_id: Optional[str] = None,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
    ) -> str:
        # Each protected RPC uses the selected provider and its own action token.
        token, browser_id = await self._get_recaptcha_token(
            project_id,
            action="IMAGE_GENERATION",
            token_id=token_id,
            website_url=self._build_flow_frontend_project_page_url(project_id),
        )
        is_lease_ref = isinstance(browser_id, str) and ":lease-" in browser_id
        if not token:
            try:
                if is_lease_ref:
                    await self._notify_browser_captcha_request_finished(
                        browser_id, success=False
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)
            except Exception:
                pass
            raise RuntimeError("Failed to obtain reCAPTCHA token for image upsample")

        # Release browser-slot exclusivity before the 10-60s upsample HTTP call/polling
        # while keeping the full lease registered for generation-safe WAF attribution.
        upsample_slot_id: Optional[int] = None
        orig_browser_id = browser_id
        upsample_succeeded = False
        if is_lease_ref:
            release_for_http = getattr(
                self, "_release_browser_captcha_slot_for_http", None
            )
            if release_for_http is not None:
                await release_for_http(browser_id)
        elif browser_id is not None:
            try:
                from .browser_captcha import BrowserCaptchaService

                upsample_slot_id, _ = BrowserCaptchaService._parse_browser_ref(browser_id)
            except Exception:
                upsample_slot_id = None
            await self._notify_browser_captcha_request_finished(browser_id)
            browser_id = None

        try:
            # Enum values from Flow frontend qVb:
            # 1 = 2K, 2 = 4K, 3 = 8K (UPSAMPLE_IMAGE_RESOLUTION_E).
            normalized_res = str(target_resolution or "").strip().upper()
            if "8K" in normalized_res or normalized_res.endswith("_E"):
                resolution = 3
            elif "4K" in normalized_res:
                resolution = 2
            else:
                resolution = 1

            timeout = max(
                int(self._get_runtime_config().upsample_timeout or 300), 90
            )
            normalized_media = self._normalize_media_name(media_id)
            argument = [
                normalized_media,
                resolution,
                self._frontend_project_context(project_id, token),
            ]

            payload = await self._current_rpc(
                rpc_id="LcEY2c" if resolution == 3 else "SPrCad",
                argument=argument,
                google_cookies=google_cookies,
                token_id=token_id,
                project_id=project_id,
                timeout=timeout,
            )
            upsample_succeeded = True
            result = self._find_media_url(payload) or self._find_encoded_media(payload)
            if resolution == 3 and not result:
                op_id = self._find_uuid_value(
                    payload, excluded={project_id, normalized_media}
                )
                result = await self._poll_async_image_media(
                    project_id=project_id,
                    media_id=normalized_media,
                    operation_id=op_id or normalized_media,
                    timeout=timeout,
                    token_id=token_id,
                    google_cookies=google_cookies,
                )
            if not result:
                rpc_name = "LcEY2c" if resolution == 3 else "SPrCad"
                raise RuntimeError(
                    f"Flow frontend image upsample ({rpc_name}) returned no image URL or encoded payload"
                )

            # LcEY2c may return only an operation UUID. It is not a media ID.
            new_id = self._upsampled_media_id(payload, result, resolution)
            if new_id and new_id not in (normalized_media, project_id):
                await self.record_media_origin(new_id, token_id, project_id, "upsample")
            return result
        except Exception as upsample_err:
            err_text = str(upsample_err)
            report_target = orig_browser_id if is_lease_ref else upsample_slot_id
            if report_target is not None and config.captcha_method == "browser":
                try:
                    from .browser_captcha import BrowserCaptchaService

                    if BrowserCaptchaService._is_recaptcha_rejection(err_text):
                        service = await BrowserCaptchaService.get_instance(self.db)
                        await service.report_error(
                            report_target, error_reason=err_text
                        )
                except Exception:
                    pass
            elif orig_browser_id is not None:
                notify_fn = getattr(self, "_notify_browser_captcha_error", None)
                if notify_fn is not None:
                    try:
                        await notify_fn(
                            browser_id=orig_browser_id,
                            project_id=project_id,
                            error_reason=err_text[:120] or type(upsample_err).__name__,
                            error_message=err_text,
                        )
                    except Exception:
                        pass
            raise
        finally:
            if browser_id is not None:
                if is_lease_ref:
                    await self._notify_browser_captcha_request_finished(
                        browser_id, success=upsample_succeeded
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)

    @classmethod
    def _upsampled_media_id(cls, payload: Any, result: str, resolution: int) -> str:
        match = re.search(r"/image/([0-9a-f-]{36})(?:[./?#=]|$)", result, re.I)
        if match and cls._is_uuid(match.group(1)):
            return match.group(1)
        if isinstance(payload, dict):
            return cls._normalize_media_name(payload.get("mediaId") or "")
        if resolution != 3 and isinstance(payload, list) and payload:
            first = payload[0]
            if isinstance(first, list) and first:
                first = first[0]
            if cls._is_uuid(first):
                return first
        return ""

    def _ensure_media_origin_cache(self) -> None:
        if not hasattr(self, "_media_origin_lru"):
            self._media_origin_lru: OrderedDict[str, dict] = OrderedDict()

    async def record_media_origin(
        self,
        media_id: Optional[str],
        token_id: Optional[int],
        project_id: Optional[str] = None,
        source: str = "unknown",
    ) -> None:
        """Record Flow media_id ownership in both an in-memory LRU and SQLite."""
        cleaned = self._normalize_media_name(media_id or "")
        if not cleaned or token_id is None:
            return
        self._ensure_media_origin_cache()
        entry = {
            "media_id": cleaned,
            "token_id": int(token_id),
            "project_id": str(project_id or "").strip() or None,
            "source": str(source or "unknown"),
            "created_at": int(time.time()),
        }
        self._media_origin_lru[cleaned] = entry
        self._media_origin_lru.move_to_end(cleaned)
        while len(self._media_origin_lru) > 2048:
            self._media_origin_lru.popitem(last=False)
        db = getattr(self, "db", None)
        if db is not None and hasattr(db, "save_media_origin"):
            try:
                await db.save_media_origin(
                    cleaned, int(token_id), entry["project_id"], source=source
                )
            except Exception as exc:
                debug_logger.log_warning(
                    f"[MEDIA_ORIGIN] {source} save failed: {type(exc).__name__}"
                )

    async def lookup_media_origin(self, media_id: Optional[str]) -> Optional[dict]:
        """Look up owning token_id and project_id for a Flow media_id."""
        cleaned = self._normalize_media_name(media_id or "")
        if not cleaned:
            return None
        self._ensure_media_origin_cache()
        cached = self._media_origin_lru.get(cleaned)
        if cached is not None:
            self._media_origin_lru.move_to_end(cleaned)
            return dict(cached)
        db = getattr(self, "db", None)
        if db is not None and hasattr(db, "get_media_origin"):
            row = await db.get_media_origin(cleaned)
            if row:
                self._media_origin_lru[cleaned] = dict(row)
                self._media_origin_lru.move_to_end(cleaned)
                while len(self._media_origin_lru) > 2048:
                    self._media_origin_lru.popitem(last=False)
                return dict(row)
        return None

    async def crop_image(
        self,
        at: str,
        project_id: str,
        media_id: str,
        top: float,
        left: float,
        bottom: float,
        right: float,
        *,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run Flow sAVZzc normalized image crop with bounds [top, left, bottom, right] in [0, 1]."""
        t, l_v, b, r_v = float(top), float(left), float(bottom), float(right)
        if not (0.0 <= t < b <= 1.0 and 0.0 <= l_v < r_v <= 1.0):
            raise ValueError(
                "Invalid crop bounds: require 0 <= top < bottom <= 1 and 0 <= left < right <= 1"
            )
        normalized_media = self._normalize_media_name(media_id)
        payload = await self._current_rpc(
            rpc_id="sAVZzc",
            argument=[
                1,
                normalized_media,
                None,
                [t, l_v, b, r_v],
                None,
                None,
                str(uuid.uuid4()),
            ],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
            timeout=max(
                int(self._get_runtime_config().flow_image_request_timeout or 90), 60
            ),
        )
        new_media_id = ""
        if isinstance(payload, list) and payload:
            first = payload[0]
            if isinstance(first, list) and first and isinstance(first[0], str):
                new_media_id = self._normalize_media_name(first[0])
        if not new_media_id:
            new_media_id = self._find_uuid_value(
                payload, excluded={normalized_media, str(project_id or "").strip()}
            )
        if not new_media_id:
            raise RuntimeError("Flow sAVZzc crop response missing new mediaId")

        resolved_url = ""
        try:
            media_info = await self.get_media(
                self.FRONTEND_ACCESS_TOKEN,
                new_media_id,
                google_cookies=google_cookies,
                token_id=token_id,
                project_id=project_id,
            )
            resolved_url = str(
                ((media_info.get("image") or {}).get("generatedImage") or {}).get(
                    "fifeUrl"
                )
                or ""
            ).strip()
        except Exception as exc:
            debug_logger.log_warning(
                f"[FLOW_CURRENT] sAVZzc as29s lookup failed: {type(exc).__name__}"
            )
        if token_id is not None:
            await self.record_media_origin(
                new_media_id, token_id, project_id, source="crop"
            )
        return {
            "mediaId": new_media_id,
            "sourceMediaId": normalized_media,
            "url": resolved_url or None,
            "bounds": {"top": t, "left": l_v, "bottom": b, "right": r_v},
            "frontendRpc": "sAVZzc+as29s" if resolved_url else "sAVZzc",
        }

    @staticmethod
    def _is_allowed_lh3_cookie_url(url: str) -> bool:
        """Restrict cookie-authenticated image fetches strictly to HTTPS Google hosts."""
        try:
            parsed = urlparse(url)
        except Exception:
            return False
        if parsed.scheme.lower() != "https":
            return False
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if not host:
            return False
        return (
            host == "lh3.googleusercontent.com"
            or host.endswith(".googleusercontent.com")
            or host == "google.com"
            or host.endswith(".google.com")
        )

    async def download_lh3_with_cookies(
        self,
        url: str,
        *,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Optional[bytes]:
        """Download a cookie-gated lh3.googleusercontent.com image at full resolution (=s0)."""
        cleaned_url = str(url or "").strip()
        if not cleaned_url:
            return None
        if not self._is_allowed_lh3_cookie_url(cleaned_url):
            raise ValueError(
                "download_lh3_with_cookies only permits HTTPS Google image URLs"
            )
        if "lh3.googleusercontent.com" in cleaned_url.lower():
            cleaned_url = re.sub(r"=[ws]\d+[^/?#]*$", "=s0", cleaned_url)
            if "=" not in cleaned_url.rsplit("/", 1)[-1]:
                cleaned_url = cleaned_url + "=s0"
        cookie_header = await self._resolve_flow_frontend_cookie_header(
            google_cookies=google_cookies,
            token_id=token_id,
        )
        proxy_url = None
        pm = getattr(self, "proxy_manager", None)
        if pm is not None and hasattr(pm, "get_proxy_url"):
            try:
                proxy_url = await pm.get_proxy_url()
            except Exception:
                proxy_url = None
        headers = {
            "Cookie": cookie_header,
            "Referer": "https://flow.google.com/",
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        }
        async with AsyncSession(impersonate="chrome120", verify=False) as session:
            resp = await session.get(
                cleaned_url,
                headers=headers,
                proxies={"http": proxy_url, "https": proxy_url} if proxy_url else None,
                timeout=60,
            )
            if resp.status_code == 200 and resp.content:
                return resp.content
        return None

    async def segment_image(
        self,
        at: str,
        project_id: str,
        media_id: str,
        *,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run CsdYNb object segmentation on a Flow media asset."""
        normalized_media = self._normalize_media_name(media_id)
        payload = await self._current_rpc(
            rpc_id="CsdYNb",
            argument=[normalized_media],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
            timeout=max(
                int(self._get_runtime_config().flow_image_request_timeout or 90), 60
            ),
        )
        return self._normalize_frontend_segments_response(payload)

    async def _release_slot_and_report_waf_if_needed(
        self,
        *,
        slot_id: Optional[int],
        orig_browser_id: Optional[Any],
        project_id: str,
        error: Exception,
    ) -> None:
        """Report WAF/reCAPTCHA rejection on a browser slot (preserving full lease ref when available)."""
        err_text = str(error)
        is_lease_ref = isinstance(orig_browser_id, str) and ":lease-" in orig_browser_id
        report_target = orig_browser_id if is_lease_ref else slot_id
        if report_target is not None and config.captcha_method == "browser":
            try:
                from .browser_captcha import BrowserCaptchaService

                if BrowserCaptchaService._is_recaptcha_rejection(err_text):
                    service = await BrowserCaptchaService.get_instance(self.db)
                    await service.report_error(report_target, error_reason=err_text)
            except Exception:
                pass
        elif orig_browser_id is not None:
            notify_fn = getattr(self, "_notify_browser_captcha_error", None)
            if notify_fn is not None:
                try:
                    await notify_fn(
                        browser_id=orig_browser_id,
                        project_id=project_id,
                        error_reason=err_text[:120] or type(error).__name__,
                        error_message=err_text,
                    )
                except Exception:
                    pass

    async def decompose_image_layers(
        self,
        at: str,
        project_id: str,
        media_id: str,
        prompt: Optional[str] = None,
        *,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run b7qELb decompose-image-layers on a Flow media asset."""
        token, browser_id = await self._get_recaptcha_token(
            project_id,
            action="IMAGE_GENERATION",
            token_id=token_id,
            website_url=self._build_flow_frontend_project_page_url(project_id),
        )
        is_lease_ref = isinstance(browser_id, str) and ":lease-" in browser_id
        if not token:
            try:
                if is_lease_ref:
                    await self._notify_browser_captcha_request_finished(
                        browser_id, success=False
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)
            except Exception:
                pass
            raise RuntimeError("Failed to obtain reCAPTCHA token for decompose layers")
        slot_id: Optional[int] = None
        orig_browser_id = browser_id
        succeeded = False
        if is_lease_ref:
            release_for_http = getattr(
                self, "_release_browser_captcha_slot_for_http", None
            )
            if release_for_http is not None:
                await release_for_http(browser_id)
        elif browser_id is not None:
            try:
                from .browser_captcha import BrowserCaptchaService

                slot_id, _ = BrowserCaptchaService._parse_browser_ref(browser_id)
            except Exception:
                slot_id = None
            await self._notify_browser_captcha_request_finished(browser_id)
            browser_id = None
        try:
            payload = await self._current_rpc(
                rpc_id="b7qELb",
                argument=[
                    self._normalize_media_name(media_id),
                    prompt or None,
                    self._frontend_project_context(project_id, token),
                ],
                google_cookies=google_cookies,
                token_id=token_id,
                project_id=project_id,
                timeout=max(
                    int(self._get_runtime_config().flow_image_request_timeout or 120),
                    90,
                ),
            )
            succeeded = True
            return await self._resolve_frontend_layers_response(
                payload,
                google_cookies=google_cookies,
                token_id=token_id,
                project_id=project_id,
            )
        except Exception as err:
            await self._release_slot_and_report_waf_if_needed(
                slot_id=slot_id,
                orig_browser_id=orig_browser_id,
                project_id=project_id,
                error=err,
            )
            raise
        finally:
            if browser_id is not None:
                if is_lease_ref:
                    await self._notify_browser_captcha_request_finished(
                        browser_id, success=succeeded
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)

    async def generate_svg_layers(
        self,
        at: str,
        project_id: str,
        prompt: str,
        *,
        aspect_ratio: Optional[str] = None,
        source_media_id: Optional[str] = None,
        reference_media_ids: Optional[List[str]] = None,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run NY6MHc layered SVG generation."""
        token, browser_id = await self._get_recaptcha_token(
            project_id,
            action="IMAGE_GENERATION",
            token_id=token_id,
            website_url=self._build_flow_frontend_project_page_url(project_id),
        )
        is_lease_ref = isinstance(browser_id, str) and ":lease-" in browser_id
        if not token:
            try:
                if is_lease_ref:
                    await self._notify_browser_captcha_request_finished(
                        browser_id, success=False
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)
            except Exception:
                pass
            raise RuntimeError("Failed to obtain reCAPTCHA token for SVG generation")
        slot_id: Optional[int] = None
        orig_browser_id = browser_id
        succeeded = False
        if is_lease_ref:
            release_for_http = getattr(
                self, "_release_browser_captcha_slot_for_http", None
            )
            if release_for_http is not None:
                await release_for_http(browser_id)
        elif browser_id is not None:
            try:
                from .browser_captcha import BrowserCaptchaService

                slot_id, _ = BrowserCaptchaService._parse_browser_ref(browser_id)
            except Exception:
                slot_id = None
            await self._notify_browser_captcha_request_finished(browser_id)
            browser_id = None
        try:
            payload = await self._current_rpc(
                rpc_id="NY6MHc",
                argument=self._build_frontend_svg_generation_argument(
                    project_id=project_id,
                    prompt=prompt,
                    recaptcha_token=token,
                    aspect_ratio=aspect_ratio,
                    source_media_id=source_media_id,
                    reference_media_ids=reference_media_ids,
                ),
                google_cookies=google_cookies,
                token_id=token_id,
                project_id=project_id,
                timeout=max(
                    int(self._get_runtime_config().flow_image_request_timeout or 120),
                    90,
                ),
            )
            succeeded = True
            return self._normalize_frontend_svg_response(payload, fetch_mode=False)
        except Exception as err:
            await self._release_slot_and_report_waf_if_needed(
                slot_id=slot_id,
                orig_browser_id=orig_browser_id,
                project_id=project_id,
                error=err,
            )
            raise
        finally:
            if browser_id is not None:
                if is_lease_ref:
                    await self._notify_browser_captcha_request_finished(
                        browser_id, success=succeeded
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)

    async def get_svg_layers(
        self,
        at: str,
        project_id: str,
        media_id: str,
        *,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run IeYTke to retrieve an existing layered SVG."""
        payload = await self._current_rpc(
            rpc_id="IeYTke",
            argument=[self._normalize_media_name(media_id)],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
            timeout=max(
                int(self._get_runtime_config().flow_image_request_timeout or 60), 60
            ),
        )
        return self._normalize_frontend_svg_response(payload, fetch_mode=True)

    async def _current_generate_video(
        self,
        *,
        project_id: str,
        prompt: str,
        model_key: str,
        aspect_ratio: str,
        mode: str,
        token_id: Optional[int],
        token_video_concurrency: Optional[int],
        google_cookies: Optional[str],
        reference_media_ids: Optional[List[str]] = None,
        start_media_id: Optional[str] = None,
        end_media_id: Optional[str] = None,
        video_media_id: Optional[str] = None,
        resolution: Optional[str] = None,
        video_duration_seconds: Optional[float] = None,
        source_duration_seconds: Optional[float] = None,
        count: int = 1,
        seed: Optional[int] = None,
        character_ids: Optional[List[str]] = None,
        reference_audio_ids: Optional[List[str]] = None,
    ) -> dict:
        await self._frontend_cookie(google_cookies, token_id)
        max_retries = max(1, int(self._get_runtime_config().flow_max_retries or 1))
        model_keys = [str(model_key or "").strip()]
        # Flow currently exposes both relaxed and standard short-duration keys.
        # Some Pro accounts return code=[5] for the relaxed key; retry the exact
        # same duration/mode without the suffix before repeating the same request.
        if "_relaxed" in model_keys[0]:
            model_keys.append(model_keys[0].replace("_relaxed", ""))
        elif "_low_priority" in model_keys[0]:
            model_keys.append(model_keys[0].replace("_low_priority", ""))
        attempt_budget = max(max_retries, len(model_keys))
        fallback_model_key: Optional[str] = None
        unusual_activity_hits = 0
        last_error: Optional[Exception] = None
        for retry_attempt in range(attempt_budget):
            browser_id = None
            submission_succeeded = False
            request_model_key = fallback_model_key or model_keys[0]
            try:
                token, browser_id = await self._get_recaptcha_token(
                    project_id,
                    action="VIDEO_GENERATION",
                    token_id=token_id,
                    website_url=self._build_flow_frontend_project_page_url(project_id),
                )
                if not token:
                    raise RuntimeError("Failed to obtain reCAPTCHA token")
                release_for_http = getattr(
                    self, "_release_browser_captcha_slot_for_http", None
                )
                if release_for_http is not None:
                    await release_for_http(browser_id)
                rpc_id, argument = self._build_frontend_video_generation_argument(
                    project_id=project_id,
                    prompt=prompt,
                    model_key=request_model_key,
                    aspect_ratio=aspect_ratio,
                    recaptcha_token=token,
                    # Protocol requests use an independent session id instead of
                    # a native StreamChat session.
                    session_id=str(uuid.uuid4()).upper(),
                    mode=mode,
                    reference_media_ids=reference_media_ids,
                    start_media_id=start_media_id,
                    end_media_id=end_media_id,
                    video_media_id=video_media_id,
                    resolution=resolution,
                    video_duration_seconds=(
                        video_duration_seconds
                        if video_duration_seconds is not None
                        else source_duration_seconds
                    ),
                    count=count,
                    seed=seed,
                    character_ids=character_ids,
                    reference_audio_ids=reference_audio_ids,
                )
                payload = await self._current_rpc(
                    rpc_id=rpc_id,
                    argument=argument,
                    google_cookies=google_cookies,
                    token_id=token_id,
                    project_id=project_id,
                    timeout=max(self._get_video_submit_timeout(), 90),
                )
                submission_succeeded = True
                if unusual_activity_hits > 0:
                    try:
                        from ..core.monitoring import record_waf_retry

                        record_waf_retry("video", recovered=True)
                    except Exception:
                        pass
                return self._normalize_frontend_video_submission(
                    payload,
                    project_id=project_id,
                    aspect_ratio=aspect_ratio,
                    model_key=request_model_key,
                    rpc_id=rpc_id,
                    exclude_video_media_id=video_media_id,
                )
            except Exception as error:
                last_error = error
                # MODEL_ACCESS_DENIED 为账号权限拒绝，重试不会改变结果
                if "MODEL_ACCESS_DENIED" in str(error):
                    raise
                error_text = str(error).lower()
                is_missing_model = bool(
                    re.search(r"code\s*=\s*\[?5\]?", error_text)
                    or "not_found" in error_text
                    or "not found" in error_text
                )
                if is_missing_model and request_model_key != model_keys[-1]:
                    fallback_model_key = model_keys[-1]
                    debug_logger.log_warning(
                        "[VIDEO] Flow 未找到 relaxed 模型 key，回退同一时长标准 key: "
                        f"{request_model_key} -> {model_keys[-1]}"
                    )
                    continue
                retry_handler = getattr(
                    self, "_handle_retryable_generation_error", None
                )
                if "public_error_unusual_activity" in error_text:
                    unusual_activity_hits += 1
                if retry_handler is None:
                    if retry_attempt >= max_retries - 1:
                        if unusual_activity_hits > 0:
                            try:
                                from ..core.monitoring import record_waf_retry

                                record_waf_retry("video", recovered=False)
                            except Exception:
                                pass
                        raise
                    continue
                if (
                    retry_attempt >= max_retries - 1
                    or unusual_activity_hits > UNUSUAL_ACTIVITY_SAME_TOKEN_RETRIES
                ):
                    # 不再同号重试，但仍需通知打码服务自愈（清缓存/重建浏览器）
                    await self._notify_browser_captcha_error(
                        browser_id=getattr(error, "browser_ref", None) or browser_id,
                        project_id=project_id,
                        error_reason=self._get_retry_reason(str(error))
                        or str(error)[:120],
                        error_message=str(error),
                    )
                    if unusual_activity_hits > 0:
                        try:
                            from ..core.monitoring import record_waf_retry

                            record_waf_retry("video", recovered=False)
                        except Exception:
                            pass
                    raise
                should_retry = await retry_handler(
                    error,
                    retry_attempt,
                    max_retries,
                    browser_id,
                    project_id,
                    "[VIDEO] ",
                )
                if not should_retry:
                    if unusual_activity_hits > 0:
                        try:
                            from ..core.monitoring import record_waf_retry

                            record_waf_retry("video", recovered=False)
                        except Exception:
                            pass
                    raise
            finally:
                if isinstance(browser_id, str) and ":lease-" in browser_id:
                    await self._notify_browser_captcha_request_finished(
                        browser_id, success=submission_succeeded,
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)
        raise last_error or RuntimeError("Flow frontend video generation failed")

    async def generate_video_text(
        self,
        at: str,
        project_id: str,
        prompt: str,
        model_key: str,
        aspect_ratio: str,
        use_v2_model_config: bool = False,
        user_paygate_tier: str = "PAYGATE_TIER_ONE",
        token_id: Optional[int] = None,
        token_video_concurrency: Optional[int] = None,
        google_cookies: Optional[str] = None,
        resolution: Optional[str] = None,
        count: int = 1,
        seed: Optional[int] = None,
        character_ids: Optional[List[str]] = None,
        reference_audio_ids: Optional[List[str]] = None,
    ) -> dict:
        return await self._current_generate_video(
            project_id=project_id,
            prompt=prompt,
            model_key=model_key,
            aspect_ratio=aspect_ratio,
            mode="text",
            resolution=resolution,
            token_id=token_id,
            token_video_concurrency=token_video_concurrency,
            google_cookies=google_cookies,
            count=count,
            seed=seed,
            character_ids=character_ids,
            reference_audio_ids=reference_audio_ids,
        )

    async def generate_video_reference_images(
        self,
        at: str,
        project_id: str,
        prompt: str,
        model_key: str,
        aspect_ratio: str,
        reference_images: List[Dict],
        user_paygate_tier: str = "PAYGATE_TIER_ONE",
        token_id: Optional[int] = None,
        token_video_concurrency: Optional[int] = None,
        google_cookies: Optional[str] = None,
        resolution: Optional[str] = None,
        count: int = 1,
        seed: Optional[int] = None,
        character_ids: Optional[List[str]] = None,
        reference_audio_ids: Optional[List[str]] = None,
    ) -> dict:
        media_ids = [
            str(item.get("mediaId") or item.get("name") or "").strip()
            for item in reference_images or []
            if isinstance(item, dict)
        ]
        return await self._current_generate_video(
            project_id=project_id,
            prompt=prompt,
            model_key=model_key,
            aspect_ratio=aspect_ratio,
            mode="references",
            reference_media_ids=media_ids,
            resolution=resolution,
            token_id=token_id,
            token_video_concurrency=token_video_concurrency,
            google_cookies=google_cookies,
            count=count,
            seed=seed,
            character_ids=character_ids,
            reference_audio_ids=reference_audio_ids,
        )

    async def generate_video_start_end(
        self,
        at: str,
        project_id: str,
        prompt: str,
        model_key: str,
        aspect_ratio: str,
        start_media_id: str,
        end_media_id: str,
        use_v2_model_config: bool = False,
        user_paygate_tier: str = "PAYGATE_TIER_ONE",
        token_id: Optional[int] = None,
        token_video_concurrency: Optional[int] = None,
        google_cookies: Optional[str] = None,
        resolution: Optional[str] = None,
        count: int = 1,
        seed: Optional[int] = None,
    ) -> dict:
        return await self._current_generate_video(
            project_id=project_id,
            prompt=prompt,
            model_key=model_key,
            aspect_ratio=aspect_ratio,
            mode="start_end",
            start_media_id=start_media_id,
            end_media_id=end_media_id,
            resolution=resolution,
            token_id=token_id,
            token_video_concurrency=token_video_concurrency,
            google_cookies=google_cookies,
            count=count,
            seed=seed,
        )

    async def generate_video_start_image(
        self,
        at: str,
        project_id: str,
        prompt: str,
        model_key: str,
        aspect_ratio: str,
        start_media_id: str,
        use_v2_model_config: bool = False,
        user_paygate_tier: str = "PAYGATE_TIER_ONE",
        token_id: Optional[int] = None,
        token_video_concurrency: Optional[int] = None,
        google_cookies: Optional[str] = None,
        resolution: Optional[str] = None,
        count: int = 1,
        seed: Optional[int] = None,
    ) -> dict:
        return await self._current_generate_video(
            project_id=project_id,
            prompt=prompt,
            model_key=model_key,
            aspect_ratio=aspect_ratio,
            mode="start",
            start_media_id=start_media_id,
            resolution=resolution,
            token_id=token_id,
            token_video_concurrency=token_video_concurrency,
            google_cookies=google_cookies,
            count=count,
            seed=seed,
        )

    async def _resolve_current_proxy_url(
        self, token_id: Optional[int] = None
    ) -> Optional[str]:
        if hasattr(self, "_resolve_token_proxy_url"):
            return await self._resolve_token_proxy_url(token_id)
        proxy_url = None
        if getattr(self, "proxy_manager", None):
            if hasattr(self.proxy_manager, "get_request_proxy_url"):
                proxy_url = await self.proxy_manager.get_request_proxy_url()
            else:
                proxy_url = await self.proxy_manager.get_proxy_url()
        fingerprint = (
            self.get_request_fingerprint()
            if hasattr(self, "get_request_fingerprint")
            else None
        ) or {}
        if isinstance(fingerprint, dict) and "proxy_url" in fingerprint:
            proxy_url = str(fingerprint.get("proxy_url") or "").strip() or None
        return proxy_url

    @staticmethod
    def _detect_audio_format(
        audio_bytes: bytes,
        header_content_type: str = "",
    ) -> tuple[str, str]:
        if (
            len(audio_bytes) >= 12
            and audio_bytes[:4] == b"RIFF"
            and audio_bytes[8:12] == b"WAVE"
        ):
            return "wav", "audio/wav"
        if audio_bytes.startswith(b"ID3") or (
            len(audio_bytes) >= 2
            and audio_bytes[0] == 0xFF
            and (audio_bytes[1] & 0xE0) == 0xE0
        ):
            return "mp3", "audio/mpeg"
        if audio_bytes.startswith(b"OggS"):
            return "ogg", "audio/ogg"
        if audio_bytes.startswith(b"fLaC"):
            return "flac", "audio/flac"
        if len(audio_bytes) >= 12 and audio_bytes[4:8] == b"ftyp":
            return "m4a", "audio/mp4"

        head_stripped = audio_bytes[:64].lstrip().lower()
        if any(
            head_stripped.startswith(sig)
            for sig in (
                b"<!doctype",
                b"<html",
                b"<?xml",
                b"{",
                b"[",
                b"\x89png\r\n\x1a\n",
                b"\xff\xd8\xff",
                b"gif87a",
                b"gif89a",
            )
        ):
            raise RuntimeError("Flow audio download returned non-audio payload")

        content_type = str(header_content_type or "").split(";")[0].strip().lower()
        if content_type.startswith("audio/"):
            fmt_map = {
                "audio/wav": "wav",
                "audio/x-wav": "wav",
                "audio/wave": "wav",
                "audio/mpeg": "mp3",
                "audio/mp3": "mp3",
                "audio/ogg": "ogg",
                "audio/opus": "opus",
                "audio/flac": "flac",
                "audio/aac": "aac",
                "audio/mp4": "m4a",
            }
            return fmt_map.get(content_type, "wav"), content_type
        if content_type == "application/octet-stream":
            return "wav", "audio/wav"
        raise RuntimeError(
            f"Flow audio download returned unrecognized format "
            f"(content-type={content_type or 'unknown'})"
        )

    async def _download_flow_media_bytes(
        self,
        url: str,
        *,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
        project_id: Optional[str] = None,
        timeout: int = 90,
    ) -> tuple[bytes, str]:
        if not self._is_trusted_google_media_host(url):
            raise RuntimeError(
                "Refusing to download Flow media from untrusted host"
            )
        proxy_url = await self._resolve_current_proxy_url(token_id=token_id)
        cookie_storage = await self._resolve_flow_frontend_cookie_storage(
            google_cookies=google_cookies,
            token_id=token_id,
        )
        effective_storage = _safe_updated_flow_cookies(self, cookie_storage)
        cookie_header = (
            serialize_cookie_header_for_url(effective_storage, url)
            if effective_storage
            else ""
        )
        headers: Dict[str, str] = {
            "Accept": "audio/*,*/*;q=0.8",
            "Referer": (
                self._build_flow_frontend_project_page_url(project_id)
                if project_id
                else "https://flow.google.com/"
            ),
            "User-Agent": self._get_effective_request_user_agent(),
        }
        if cookie_header:
            headers["Cookie"] = cookie_header

        impersonate = (
            self._resolve_runtime_impersonate()
            if hasattr(self, "_resolve_runtime_impersonate")
            else "chrome"
        )
        async with AsyncSession(trust_env=False) as session:
            response = await session.get(
                url,
                headers=headers,
                proxy=proxy_url,
                timeout=max(10, int(timeout or 90)),
                impersonate=impersonate,
            )
        if response.status_code >= 400:
            raise RuntimeError(
                f"Flow media download failed: HTTP {response.status_code}"
            )
        content_type = str(response.headers.get("content-type") or "").strip()
        mime_only = content_type.split(";")[0].strip().lower()
        if any(
            mime_only.startswith(prefix)
            for prefix in ("text/", "image/", "application/json", "application/xhtml")
        ):
            raise RuntimeError(
                f"Flow media download returned non-audio content-type: {content_type}"
            )
        return bytes(response.content or b""), content_type

    async def generate_audio(
        self,
        at: str,
        project_id: str,
        text: str,
        *,
        voice: str = "Kore",
        style_prompt: str = "",
        model_key: str = "gemini_v4s_tts_flow",
        speaker_name: Optional[str] = None,
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
        timeout: int = 90,
    ) -> Dict[str, Any]:
        """Generate speech audio via Flow no0P6 (gemini_v4s_tts_flow) + as29s."""
        normalized_text = str(text or "").strip()
        if not normalized_text:
            raise ValueError("Audio generation text cannot be empty")
        await self._frontend_cookie(google_cookies, token_id)
        max_retries = max(1, int(self._get_runtime_config().flow_max_retries or 1))
        resolved_voice = self._normalize_frontend_tts_voice(voice)
        resolved_model_key = str(model_key or "gemini_v4s_tts_flow").strip() or "gemini_v4s_tts_flow"
        last_error: Optional[Exception] = None
        trace: Dict[str, Any] = {
            "mode": "flow_current_audio",
            "model_key": resolved_model_key,
            "voice": resolved_voice,
            "generation_attempts": [],
        }

        for retry_attempt in range(max_retries):
            browser_id = None
            submission_accepted = False
            started_at = time.time()
            attempt: Dict[str, Any] = {"attempt": retry_attempt + 1}
            try:
                token, browser_id = await self._get_recaptcha_token(
                    project_id,
                    action="AUDIO_GENERATION",
                    token_id=token_id,
                    website_url=self._build_flow_frontend_project_page_url(project_id),
                )
                if not token:
                    raise RuntimeError(
                        "Failed to obtain reCAPTCHA token for audio generation"
                    )
                release_for_http = getattr(
                    self, "_release_browser_captcha_slot_for_http", None
                )
                if release_for_http is not None:
                    await release_for_http(browser_id)
                argument = self._build_frontend_audio_generation_argument(
                    project_id=project_id,
                    text=normalized_text,
                    recaptcha_token=token,
                    voice=resolved_voice,
                    model_key=resolved_model_key,
                    style_prompt=style_prompt,
                    speaker_name=speaker_name,
                )
                payload = await self._current_rpc(
                    rpc_id="no0P6",
                    argument=argument,
                    google_cookies=google_cookies,
                    token_id=token_id,
                    project_id=project_id,
                    timeout=max(int(timeout or 90), 30),
                )
                submission_accepted = True
                media_id = self._extract_frontend_audio_media_id(
                    payload, excluded={project_id}
                )
                audio_url = self._extract_frontend_audio_url(payload)
                used_as29s = False
                if not audio_url:
                    if not media_id:
                        raise RuntimeError(
                            "Flow frontend audio RPC returned no mediaId or audio URL"
                        )
                    media_payload = await self.get_media(
                        at or self.FRONTEND_ACCESS_TOKEN,
                        media_id,
                        google_cookies=google_cookies,
                        token_id=token_id,
                        project_id=project_id,
                    )
                    audio_url = self._extract_frontend_audio_url(media_payload)
                    used_as29s = True
                if not audio_url:
                    raise RuntimeError(
                        "Flow frontend audio RPC returned no downloadable audio URL"
                    )
                audio_bytes, header_ct = await self._download_flow_media_bytes(
                    audio_url,
                    google_cookies=google_cookies,
                    token_id=token_id,
                    project_id=project_id,
                    timeout=timeout,
                )
                if not audio_bytes:
                    raise RuntimeError("Flow audio download returned empty body")
                detected_fmt, content_type = self._detect_audio_format(
                    audio_bytes, header_ct
                )
                attempt["success"] = True
                attempt["duration_ms"] = int((time.time() - started_at) * 1000)
                trace["generation_attempts"].append(attempt)
                trace["final_success_attempt"] = retry_attempt + 1
                if retry_attempt > 0 and any(
                    "unusual_activity" in str(prev.get("error") or "").lower()
                    for prev in trace["generation_attempts"][:-1]
                ):
                    try:
                        from ..core.monitoring import record_waf_retry

                        record_waf_retry("audio", recovered=True)
                    except Exception:
                        pass
                return {
                    "audio_bytes": audio_bytes,
                    "content_type": content_type,
                    "format": detected_fmt,
                    "media_id": media_id or "",
                    "audio_url": audio_url,
                    "voice": resolved_voice,
                    "model_key": resolved_model_key,
                    "frontendRpc": "no0P6+as29s" if used_as29s else "no0P6",
                }
            except Exception as error:
                last_error = error
                attempt["success"] = False
                attempt["error"] = str(error)[:240]
                attempt["duration_ms"] = int((time.time() - started_at) * 1000)
                trace["generation_attempts"].append(attempt)
                try:
                    setattr(error, "_upstream_trace", trace)
                except Exception:
                    pass
                if (
                    submission_accepted
                    or bool(getattr(error, "outcome_unknown", False))
                    or bool(getattr(error, "submission_uncertain", False))
                ):
                    raise
                retry_handler = getattr(
                    self, "_handle_retryable_generation_error", None
                )
                should_retry = False
                if retry_handler is not None:
                    should_retry = bool(
                        await retry_handler(
                            error,
                            retry_attempt,
                            max_retries,
                            browser_id,
                            project_id,
                            "Flow audio generation",
                        )
                    )
                if not should_retry or retry_attempt >= max_retries - 1:
                    if any(
                        "unusual_activity" in str(prev.get("error") or "").lower()
                        for prev in trace["generation_attempts"]
                    ):
                        try:
                            from ..core.monitoring import record_waf_retry

                            record_waf_retry("audio", recovered=False)
                        except Exception:
                            pass
                    raise
            finally:
                if isinstance(browser_id, str) and ":lease-" in browser_id:
                    await self._notify_browser_captcha_request_finished(
                        browser_id,
                        success=submission_accepted,
                    )
                else:
                    await self._notify_browser_captcha_request_finished(browser_id)
        raise last_error or RuntimeError("Flow frontend audio generation failed")

    async def generate_video_extend(
        self,
        at: str,
        project_id: str,
        prompt: str,
        model_key: str,
        aspect_ratio: str,
        video_media_id: str,
        user_paygate_tier: str = "PAYGATE_TIER_ONE",
        token_id: Optional[int] = None,
        token_video_concurrency: Optional[int] = None,
        google_cookies: Optional[str] = None,
        resolution: Optional[str] = None,
        count: int = 1,
        seed: Optional[int] = None,
        reference_media_ids: Optional[List[str]] = None,
        character_ids: Optional[List[str]] = None,
        reference_audio_ids: Optional[List[str]] = None,
    ) -> dict:
        return await self._current_generate_video(
            project_id=project_id,
            prompt=prompt,
            model_key=model_key,
            aspect_ratio=aspect_ratio,
            mode="extend",
            video_media_id=video_media_id,
            reference_media_ids=reference_media_ids,
            resolution=resolution,
            token_id=token_id,
            token_video_concurrency=token_video_concurrency,
            google_cookies=google_cookies,
            count=count,
            seed=seed,
            character_ids=character_ids,
            reference_audio_ids=reference_audio_ids,
        )

    async def generate_video_edit(
        self,
        at: str,
        project_id: str,
        prompt: str,
        model_key: str,
        aspect_ratio: str,
        video_media_id: str,
        video_duration_seconds: Optional[float] = None,
        reference_media_ids: Optional[List[str]] = None,
        user_paygate_tier: str = "PAYGATE_TIER_ONE",
        *,
        resolution: Optional[str] = None,
        token_id: Optional[int] = None,
        token_video_concurrency: Optional[int] = None,
        google_cookies: Optional[str] = None,
        count: int = 1,
        seed: Optional[int] = None,
        character_ids: Optional[List[str]] = None,
        reference_audio_ids: Optional[List[str]] = None,
    ) -> dict:
        """Omni/V2V video edit: restyle an uploaded or existing clip, optionally with image/entity/audio references."""
        return await self._current_generate_video(
            project_id=project_id,
            prompt=prompt,
            model_key=model_key,
            aspect_ratio=aspect_ratio,
            mode="edit",
            video_media_id=video_media_id,
            reference_media_ids=reference_media_ids,
            resolution=resolution,
            video_duration_seconds=video_duration_seconds,
            token_id=token_id,
            token_video_concurrency=token_video_concurrency,
            google_cookies=google_cookies,
            count=count,
            seed=seed,
            character_ids=character_ids,
            reference_audio_ids=reference_audio_ids,
        )

    async def generate_omni_reference_video(
        self,
        at: str,
        st: str,
        project_id: str,
        prompt: str,
        aspect_ratio: str,
        reference_media_ids: List[str],
        model_usage_key: str = "macaron_cookie_r2v_10s",
        model_display_name: str = "Omni 1.2 Flash",
        duration: int = 10,
        user_paygate_tier: str = "PAYGATE_TIER_ONE",
        token_id: Optional[int] = None,
        token_video_concurrency: Optional[int] = None,
        google_cookies: Optional[str] = None,
        resolution: Optional[str] = None,
        count: int = 1,
        seed: Optional[int] = None,
        character_ids: Optional[List[str]] = None,
        reference_audio_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return await self._current_generate_video(
            project_id=project_id,
            prompt=prompt,
            model_key=model_usage_key,
            aspect_ratio=aspect_ratio,
            mode="references",
            reference_media_ids=reference_media_ids,
            resolution=resolution,
            token_id=token_id,
            token_video_concurrency=token_video_concurrency,
            google_cookies=google_cookies,
            count=count,
            seed=seed,
            character_ids=character_ids,
            reference_audio_ids=reference_audio_ids,
        )

    async def upsample_video(
        self,
        at: str,
        project_id: str,
        video_media_id: str,
        aspect_ratio: str,
        resolution: str,
        model_key: str,
        user_paygate_tier: str = "PAYGATE_TIER_ONE",
        token_id: Optional[int] = None,
        token_video_concurrency: Optional[int] = None,
        google_cookies: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> dict:
        return await self._current_generate_video(
            project_id=project_id,
            prompt="",
            model_key=model_key,
            aspect_ratio=aspect_ratio,
            mode="upsample",
            video_media_id=video_media_id,
            resolution=resolution,
            token_id=token_id,
            token_video_concurrency=token_video_concurrency,
            google_cookies=google_cookies,
            seed=seed,
        )

    async def check_video_status(
        self,
        at: str,
        operations: List[Dict],
        token_id: Optional[int] = None,
        google_cookies: Optional[str] = None,
    ) -> dict:
        operation_ids: List[str] = []
        for operation in operations or []:
            operation_id = str(
                (operation or {}).get("name")
                or ((operation or {}).get("operation") or {}).get("name")
                or ""
            ).strip()
            if operation_id and operation_id not in operation_ids:
                operation_ids.append(operation_id)
        if not operation_ids:
            raise ValueError("视频状态查询缺少 Flow frontend operation ID")
        first_operation = operations[0] if operations else {}
        project_id = str((first_operation or {}).get("projectId") or "").strip()
        payload = await self._current_rpc(
            rpc_id="jwpduf",
            argument=[None, None, [[operation_id] for operation_id in operation_ids]],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id or None,
            timeout=max(self._get_video_poll_timeout(), 30),
        )
        normalized = self._normalize_frontend_video_status(payload, operations)
        checked_operations = normalized.get("operations") or []
        for operation in checked_operations:
            status_str = str(operation.get("status") or "")
            if "FAILED" in status_str:
                continue
            operation_body = operation.get("operation") or {}
            metadata = operation_body.get("metadata") or {}
            video_info = (
                metadata.get("video") if isinstance(metadata.get("video"), dict) else {}
            )
            existing_url = str(video_info.get("fifeUrl") or "").strip()
            if "SUCCESSFUL" in status_str and existing_url:
                continue
            media_name = str(
                operation.get("mediaName")
                or video_info.get("mediaName")
                or operation.get("name")
                or operation_body.get("name")
                or ""
            ).strip()
            if not media_name:
                if "SUCCESSFUL" in status_str:
                    operation["status"] = "MEDIA_GENERATION_STATUS_ACTIVE"
                    operation["progress"] = 90
                continue
            try:
                operation_id = str(
                    operation.get("name") or operation_body.get("name") or ""
                ).strip()
                media = await self.get_media(
                    at,
                    media_name,
                    google_cookies=google_cookies,
                    token_id=token_id,
                    project_id=project_id or None,
                    operation_id=operation_id or None,
                )
            except Exception as media_error:
                debug_logger.log_warning(
                    f"[VIDEO POLL] media fallback failed for {media_name}: {media_error}"
                )
                if "SUCCESSFUL" in status_str:
                    operation["status"] = "MEDIA_GENERATION_STATUS_ACTIVE"
                    operation["progress"] = 90
                continue
            video_url = str((media.get("video") or {}).get("fifeUrl") or "").strip()
            if "/video/" not in video_url:
                if "SUCCESSFUL" in status_str:
                    operation["status"] = "MEDIA_GENERATION_STATUS_ACTIVE"
                    operation["progress"] = 90
                continue
            video_info = dict(video_info or {})
            video_info["fifeUrl"] = video_url
            video_info.setdefault("mediaName", media_name)
            metadata = dict(metadata)
            metadata["video"] = video_info
            operation_body = dict(operation_body)
            operation_body["metadata"] = metadata
            operation["operation"] = operation_body
            operation["status"] = "MEDIA_GENERATION_STATUS_SUCCESSFUL"
            operation["progress"] = 100
        return normalized

    async def run_concatenation(
        self,
        at: str,
        original_media_id: str,
        extend_media_id: str,
        **_: Any,
    ) -> dict:
        raise RuntimeError(
            "Current Flow frontend does not expose a media concatenation RPC"
        )

    async def poll_concatenation_status(
        self,
        at: str,
        operation_name: str,
        timeout: int = 300,
        poll_interval: int = 3,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> dict:
        raise RuntimeError(
            "Current Flow frontend does not expose a media concatenation RPC"
        )

    async def get_flow_creation_agent_session(
        self,
        at: str,
        project_id: str,
        *,
        account_id: Optional[str] = None,
        allow_global_fallback: bool = True,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Optional[str]:
        payload = await self._current_rpc(
            rpc_id="mrlkwd",
            argument=[project_id],
            google_cookies=google_cookies,
            token_id=token_id,
            project_id=project_id,
        )
        return self._find_uuid_value(payload, excluded={project_id}) or None

    async def get_flow_creation_agent_session_detail(
        self,
        at: str,
        agent_session_id: str,
        *,
        account_id: Optional[str] = None,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload = await self._current_rpc(
            rpc_id="GN0Bre",
            argument=[agent_session_id],
            google_cookies=google_cookies,
            token_id=token_id,
        )
        return {"session": payload, "frontendRpc": "GN0Bre"}

    async def list_project_voices(
        self,
        st: str,
        project_id: str,
        *,
        source: Optional[str] = None,
        include_builtin_fallback: bool = True,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return await _flow_entities.list_project_voices(
            self,
            st,
            project_id,
            source=source,
            include_builtin_fallback=include_builtin_fallback,
            google_cookies=google_cookies,
            token_id=token_id,
        )

    async def list_project_characters(
        self,
        st: str,
        project_id: str,
        *,
        include_archived: bool = False,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return await _flow_entities.list_project_characters(
            self,
            st,
            project_id,
            include_archived=include_archived,
            google_cookies=google_cookies,
            token_id=token_id,
        )

    async def list_flow_entities(
        self,
        st: str,
        project_id: str,
        *,
        include_archived: bool = False,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return await _flow_entities.list_flow_entities(
            self,
            st,
            project_id,
            include_archived=include_archived,
            google_cookies=google_cookies,
            token_id=token_id,
        )

    async def get_flow_entity(
        self,
        st: str,
        project_id: str,
        entity_id: str,
        *,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return await _flow_entities.get_flow_entity(
            self,
            st,
            project_id,
            entity_id,
            google_cookies=google_cookies,
            token_id=token_id,
        )

    async def create_flow_entity(
        self,
        at: str,
        project_id: str,
        display_name: str = "Untitled character",
        *,
        entity_type: int = _flow_entities.ENTITY_TYPE_CHARACTER,
        voice: Optional[str] = None,
        personality: Optional[str] = None,
        collection_id: Optional[str] = None,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> str:
        return await _flow_entities.create_flow_entity(
            self,
            at,
            project_id,
            display_name,
            entity_type=entity_type,
            voice=voice,
            personality=personality,
            collection_id=collection_id,
            google_cookies=google_cookies,
            token_id=token_id,
        )

    async def update_flow_entity(
        self,
        at: str,
        project_id: str,
        entity_id: str,
        *,
        display_name: Optional[str] = None,
        voice: Optional[str] = None,
        clear_voice: bool = False,
        personality: Optional[str] = None,
        is_favorited: Optional[bool] = None,
        is_archived: Optional[bool] = None,
        collection_id: Optional[str] = None,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return await _flow_entities.update_flow_entity(
            self,
            at,
            project_id,
            entity_id,
            display_name=display_name,
            voice=voice,
            clear_voice=clear_voice,
            personality=personality,
            is_favorited=is_favorited,
            is_archived=is_archived,
            collection_id=collection_id,
            google_cookies=google_cookies,
            token_id=token_id,
        )

    async def delete_flow_entity(
        self,
        st: str,
        project_id: str,
        entity_id: str,
        *,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return await _flow_entities.delete_flow_entity(
            self,
            st,
            project_id,
            entity_id,
            google_cookies=google_cookies,
            token_id=token_id,
        )

    async def copy_project_media_to_character_slot(
        self,
        at: str,
        project_id: str,
        entity_id: str,
        source_media_id: str,
        *,
        slot_index: int = 0,
        source_project_id: Optional[str] = None,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return await _flow_entities.copy_project_media_to_character_slot(
            self,
            at,
            project_id,
            entity_id,
            source_media_id,
            slot_index=slot_index,
            source_project_id=source_project_id,
            google_cookies=google_cookies,
            token_id=token_id,
        )

    async def upload_image_to_character_slot(
        self,
        at: str,
        project_id: str,
        entity_id: str,
        image_bytes: bytes,
        *,
        slot_index: int = 0,
        filename: Optional[str] = None,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return await _flow_entities.upload_image_to_character_slot(
            self,
            at,
            project_id,
            entity_id,
            image_bytes,
            slot_index=slot_index,
            filename=filename,
            google_cookies=google_cookies,
            token_id=token_id,
        )

    async def clear_character_reference_slot(
        self,
        at: str,
        project_id: str,
        entity_id: str,
        *,
        slot_index: int = 0,
        google_cookies: Optional[str] = None,
        token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return await _flow_entities.clear_character_reference_slot(
            self,
            at,
            project_id,
            entity_id,
            slot_index=slot_index,
            google_cookies=google_cookies,
            token_id=token_id,
        )

    async def stream_flow_creation_agent(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        raise RuntimeError(
            "Direct AI Sandbox agent streaming is retired; use current generation RPCs"
        )

    async def _warmup_flow_video_frontend_context(
        self, *args: Any, **kwargs: Any
    ) -> None:
        return None

    async def _labs_trpc_get_with_st(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise RuntimeError("The retired Labs tRPC transport is disabled")

    async def _labs_trpc_post_with_st(
        self, *args: Any, **kwargs: Any
    ) -> Dict[str, Any]:
        raise RuntimeError("The retired Labs tRPC transport is disabled")

    async def _aisandbox_request(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise RuntimeError("The retired AI Sandbox REST transport is disabled")
