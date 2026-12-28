"""FastAPI application initialization"""

import asyncio
import os
import sys
import warnings

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, FileResponse, Response, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pathlib import Path

from .core.config import config
from .core.database import Database
from .core.i18n import I18nMiddleware
from .core.monitoring import CONTENT_TYPE_LATEST, render_main_metrics
from .services.alert_notifier import alert_notifier
from .services.flow_client import FlowClient
from .services.proxy_manager import ProxyManager
from .services.egress_failover import EgressFailoverManager
from .services.model_catalog_sync import ModelCatalogSyncManager
from .services.token_manager import TokenManager
from .services.load_balancer import LoadBalancer
from .services.concurrency_manager import ConcurrencyManager
from .services.generation_queue import GenerationQueueManager
from .services.generation_handler import GenerationHandler
from .api import routes, admin, flow_entities_routes


_LOCAL_NO_PROXY_HOSTS = ("127.0.0.1", "localhost", "::1")


def _configure_stdio_utf8() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _configure_local_no_proxy() -> None:
    for env_name in ("NO_PROXY", "no_proxy"):
        raw_value = str(os.environ.get(env_name, "") or "")
        entries = [
            item.strip()
            for item in raw_value.replace(";", ",").split(",")
            if item.strip()
        ]
        normalized = {item.lower() for item in entries}
        changed = False
        for host in _LOCAL_NO_PROXY_HOSTS:
            if host.lower() not in normalized:
                entries.append(host)
                normalized.add(host.lower())
                changed = True
        if changed or not raw_value:
            os.environ[env_name] = ",".join(entries)


def _configure_asyncio_policy() -> None:
    if os.name != "nt":
        return
    policy_cls = getattr(asyncio, "WindowsProactorEventLoopPolicy", None)
    if policy_cls is None:
        return
    try:
        if not isinstance(asyncio.get_event_loop_policy(), policy_cls):
            asyncio.set_event_loop_policy(policy_cls())
    except Exception:
        pass


def _suppress_known_runtime_warnings() -> None:
    warnings.filterwarnings(
        "ignore",
        message=r".*Proactor event loop does not implement add_reader family of methods required.*",
        category=RuntimeWarning,
    )


def _configure_process_runtime() -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    _configure_stdio_utf8()
    _configure_local_no_proxy()
    _configure_asyncio_policy()
    _suppress_known_runtime_warnings()


_configure_process_runtime()

def _force_kill_child_browser_pids(parent_pid: int | None = None) -> list[int]:
    """Force-kill leftover Chromium/Playwright child processes under parent_pid on shutdown timeout."""
    import signal

    root_pid = os.getpid() if parent_pid is None else int(parent_pid)
    if not Path("/proc").is_dir():
        return []
    children_map: dict[int, list[int]] = {}
    cmd_map: dict[int, str] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen < 0:
                continue
            fields = stat_text[rparen + 2 :].split()
            if len(fields) < 2:
                continue
            ppid = int(fields[1])
            children_map.setdefault(ppid, []).append(pid)
            cmdline = (
                (entry / "cmdline")
                .read_bytes()
                .replace(b"\x00", b" ")
                .decode("utf-8", errors="ignore")
                .lower()
            )
            cmd_map[pid] = cmdline
        except Exception:
            continue

    descendants: list[int] = []
    stack = list(children_map.get(root_pid, []))
    seen = {root_pid}
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        descendants.append(cur)
        stack.extend(children_map.get(cur, []))

    browser_markers = ("chromium", "chrome", "headless_shell", "playwright")
    killed: list[int] = []
    for pid in reversed(descendants):
        cmd = cmd_map.get(pid, "")
        if not any(m in cmd for m in browser_markers):
            continue
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except ProcessLookupError:
            pass
        except Exception:
            pass
    return killed


async def _shutdown_step(label: str, coro, timeout: float = 15.0) -> bool:
    """Await a shutdown coroutine with a hard timeout so shutdown never hangs indefinitely."""
    try:
        await asyncio.wait_for(coro, timeout=timeout)
        return True
    except asyncio.TimeoutError:
        print(f"WARNING: Shutdown step '{label}' timed out after {timeout:.1f}s", flush=True)
        return False
    except Exception as exc:
        print(f"WARNING: Shutdown step '{label}' failed: {exc}", flush=True)
        return False



@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    print("=" * 60)
    print("Flow2API Starting...")
    print("=" * 60)

    # Get config from setting.toml
    config_dict = config.get_raw_config()

    # Check if database exists (determine if first startup)
    is_first_startup = not db.db_exists()

    # Initialize database tables structure
    await db.init_db()

    # Handle database initialization based on startup type
    if is_first_startup:
        print(
            "First startup detected. Initializing database and configuration from setting.toml..."
        )
        await db.init_config_from_toml(config_dict, is_first_startup=True)
        print("Database and configuration initialized successfully.")
    else:
        print("Existing database detected. Checking for missing tables and columns...")
        await db.check_and_migrate_db(config_dict)
        print("Database migration check completed.")

    # 启动时统一把数据库配置同步到内存，避免 personal/brower 相关运行时配置遗漏。
    await db.reload_config_to_memory()
    try:
        orphaned_tasks = await db.fail_orphaned_tasks()
        if orphaned_tasks:
            print(
                f"Marked {orphaned_tasks} orphaned video task(s) as failed after restart."
            )
    except Exception as exc:
        print(f"Warning: orphaned task startup sweep failed: {exc}")
    try:
        orphaned_logs = await db.fail_orphaned_request_logs()
        if orphaned_logs:
            print(
                f"Marked {orphaned_logs} orphaned processing request log(s) as failed after restart."
            )
    except Exception as exc:
        print(f"Warning: orphaned request log startup sweep failed: {exc}")
    try:
        await db.prune_expired_idempotency_records()
    except Exception as exc:
        print(f"Warning: idempotency cleanup failed: {exc}")
    try:
        backfilled = await db.backfill_quota_telemetry_from_request_logs()
        if backfilled:
            print(f"Backfilled {backfilled} historical usage events for quota telemetry.")
    except Exception as exc:
        print(f"Warning: quota telemetry backfill failed: {exc}")
    try:
        restored_cooldowns = await load_balancer.load_persisted_cooldowns()
        if restored_cooldowns:
            print(f"Restored {restored_cooldowns} persisted quota cooldown(s).")
    except Exception as exc:
        print(f"Warning: failed to restore persisted quota cooldowns: {exc}")
    generation_handler.file_cache.set_timeout(config.cache_timeout)
    cache_cleanup_enabled = await generation_handler.file_cache.refresh_cleanup_task()
    captcha_config = await db.get_captcha_config()

    # 尽量在浏览器服务启动前就拿到 token 快照，后续并发管理和预热共用。
    tokens = await token_manager.get_all_tokens()

    # Initialize browser captcha service if needed
    browser_service = None
    if captcha_config.captcha_method == "personal":
        from .services.browser_captcha_personal import (
            BrowserCaptchaService,
            PERSONAL_POOL_MAX_TOTAL_RESIDENT_TABS,
            resolve_effective_browser_count,
            resolve_effective_personal_max_resident_tabs,
        )

        browser_service = await BrowserCaptchaService.get_instance(db)
        print("Browser captcha service initialized (nodriver mode)")

        warmup_limit = max(
            1,
            min(
            PERSONAL_POOL_MAX_TOTAL_RESIDENT_TABS,
            resolve_effective_browser_count(config.browser_count)
                * resolve_effective_personal_max_resident_tabs(
                    config.personal_max_resident_tabs
                ),
            ),
        )
        warmup_project_ids = await token_manager.get_personal_warmup_project_ids(
            tokens=tokens,
            limit=warmup_limit,
        )

        warmed_slots = []
        warmup_error = None
        try:
            warmed_slots = await browser_service.warmup_resident_tabs(
                warmup_project_ids,
                limit=warmup_limit,
            )
        except Exception as e:
            warmup_error = e
            print(f"Browser captcha resident warmup failed: {type(e).__name__}: {e}")
        if warmed_slots:
            print(
                f"Browser captcha shared resident tabs warmed "
                f"({len(warmed_slots)} slot(s), limit={warmup_limit})"
            )
        elif warmup_error is not None:
            print("Browser captcha resident warmup skipped for this startup")
        elif tokens:
            print("Browser captcha resident warmup skipped: no tab warmed successfully")
        else:
            # 没有任何可用 token 时，打开登录窗口供用户手动操作
            await browser_service.open_login_window()
            print("No active token found, opened login window for manual setup")
    elif captcha_config.captcha_method == "browser":
        from .services.browser_captcha import BrowserCaptchaService

        browser_service = await BrowserCaptchaService.get_instance(db)
        await browser_service.warmup_browser_slots()
        browser_service.schedule_warm_tab_prewarm()
        print("Browser captcha service initialized (headed mode)")

    # Hydrate L1 upload cache from L2 SQLite so token/project upload affinity survives restarts
    try:
        preloaded_uploads = await generation_handler.preload_uploaded_image_cache()
        if preloaded_uploads > 0:
            print(
                f"Upload cache hydrated from SQLite ({preloaded_uploads} recent entries)"
            )
    except Exception as e:
        print(f"Upload cache hydration failed: {e}")

    # Initialize concurrency manager
    await concurrency_manager.initialize(tokens)

    if config.captcha_method == "remote_browser":
        try:
            warmed_projects = await flow_client.prefill_remote_browser_for_tokens(
                tokens, action="IMAGE_GENERATION"
            )
            print(
                f"Remote browser pool prefill started for {warmed_projects} project(s)"
            )
        except Exception as e:
            print(f"Remote browser pool prefill failed: {e}")

    # Start 429 auto-unban task
    import asyncio

    async def auto_unban_task():
        """定时任务：每小时检查并解禁429被禁用的token"""
        while True:
            try:
                await asyncio.sleep(3600)  # 每小时执行一次
                await token_manager.auto_unban_429_tokens()
            except Exception as e:
                print(f"Auto-unban task error: {e}")

    async def db_retention_prune_task():
        """Daily maintenance task: prune old request logs, quota events, and stale tasks."""
        try:
            retention_days = max(
                1, int(os.environ.get("FLOW2API_DB_RETENTION_DAYS", "30"))
            )
        except Exception:
            retention_days = 30
        while True:
            try:
                await asyncio.sleep(86400)
                await db.prune_old_records(retention_days=retention_days)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                print(f"DB retention prune task error: {e}")

    async def db_wal_checkpoint_task():
        """Hourly WAL TRUNCATE checkpoint so flow.db-wal does not grow unbounded."""
        try:
            interval = max(
                300,
                int(os.environ.get("FLOW2API_WAL_CHECKPOINT_INTERVAL_SECONDS", "3600")),
            )
        except Exception:
            interval = 3600
        while True:
            try:
                await asyncio.sleep(interval)
                await db.checkpoint_wal("TRUNCATE")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                print(f"DB WAL checkpoint task error: {e}")

    auto_unban_task_handle = asyncio.create_task(auto_unban_task())
    db_prune_task_handle = asyncio.create_task(db_retention_prune_task())
    db_wal_task_handle = asyncio.create_task(db_wal_checkpoint_task())
    token_manager.start_protocol_refresher()
    egress_failover_manager.start()
    model_catalog_sync_manager.start()

    print("Database initialized")
    print(f"Total tokens: {len(tokens)}")
    print(
        f"Cache: {'Enabled' if config.cache_enabled else 'Disabled'} (timeout: {config.cache_timeout}s)"
    )
    if cache_cleanup_enabled:
        print("File cache cleanup task started")
    else:
        print("File cache cleanup task disabled (timeout <= 0)")
    print("429 auto-unban task started (runs every hour)")
    print("Protocol token refresher started (runs every minute)")
    print("Egress slot failover monitor started")
    print("Model catalog HTrJv sync manager started")
    print(f"Server running on http://{config.server_host}:{config.server_port}")
    print("=" * 60)

    yield

    # Shutdown
    print("Flow2API Shutting down...", flush=True)
    # Immediately enter drain mode so /ready returns 503 and queued waiters fail fast.
    try:
        generation_queue.set_draining(
            True, reason="shutdown", retry_after_seconds=5, max_duration_seconds=120
        )
        cancelled_waiters = generation_queue.cancel_all_waiters(
            "Server shutting down for restart"
        )
        if cancelled_waiters:
            print(
                f"Cancelled {cancelled_waiters} queued generation waiter(s) on shutdown",
                flush=True,
            )
    except Exception:
        pass
    # Cancel and await active /v1/videos background jobs BEFORE closing HTTP/DB/browser clients.
    await _shutdown_step(
        "routes.shutdown_active_video_jobs",
        routes.shutdown_active_video_jobs(),
        timeout=15.0,
    )
    # Stop file cache cleanup task & close pooled sessions/connections (bounded timeouts)
    await _shutdown_step(
        "file_cache.stop_cleanup_task",
        generation_handler.file_cache.stop_cleanup_task(),
        timeout=15.0,
    )
    await _shutdown_step(
        "file_cache.close",
        generation_handler.file_cache.close(),
        timeout=15.0,
    )
    await _shutdown_step(
        "routes.close_http_sessions",
        routes.close_http_sessions(),
        timeout=15.0,
    )
    # Stop auto-unban, DB prune & WAL checkpoint tasks
    auto_unban_task_handle.cancel()
    db_prune_task_handle.cancel()
    db_wal_task_handle.cancel()
    for name, handle in (
        ("auto_unban_task", auto_unban_task_handle),
        ("db_prune_task", db_prune_task_handle),
        ("db_wal_task", db_wal_task_handle),
    ):
        try:
            await asyncio.wait_for(handle, timeout=5.0)
        except asyncio.CancelledError:
            pass
        except asyncio.TimeoutError:
            print(f"WARNING: Shutdown task '{name}' cancel timed out after 5.0s", flush=True)
    await _shutdown_step(
        "token_manager.stop_protocol_refresher",
        token_manager.stop_protocol_refresher(),
        timeout=15.0,
    )
    await _shutdown_step(
        "egress_failover_manager.stop",
        egress_failover_manager.stop(),
        timeout=15.0,
    )
    await _shutdown_step(
        "model_catalog_sync_manager.stop",
        model_catalog_sync_manager.stop(),
        timeout=15.0,
    )
    await _shutdown_step(
        "alert_notifier.flush",
        alert_notifier.flush(),
        timeout=15.0,
    )
    # Close browser if initialized (bounded timeout + force-kill leftover browser PIDs so shutdown never hangs)
    if browser_service:
        try:
            await asyncio.wait_for(browser_service.close(), timeout=15.0)
            print("Browser captcha service closed", flush=True)
        except asyncio.TimeoutError:
            killed = _force_kill_child_browser_pids()
            print(
                f"WARNING: Browser captcha service close timed out after 15.0s; "
                f"force-killed leftover browser PIDs={killed}",
                flush=True,
            )
        except Exception as exc:
            killed = _force_kill_child_browser_pids()
            print(
                f"WARNING: Browser captcha service close failed ({exc}); "
                f"force-killed leftover browser PIDs={killed}",
                flush=True,
            )
    await _shutdown_step(
        "load_balancer.drain_db_tasks",
        load_balancer.drain_db_tasks(timeout=5.0),
        timeout=6.0,
    )
    await _shutdown_step("db.close", db.close(), timeout=15.0)
    print("File cache cleanup task stopped", flush=True)
    print("429 auto-unban task stopped", flush=True)
    print("Protocol token refresher stopped", flush=True)


# Initialize components
db = Database(pool_connections=True)
proxy_manager = ProxyManager(db)
flow_client = FlowClient(proxy_manager, db)
token_manager = TokenManager(db, flow_client, alert_notifier=alert_notifier)
concurrency_manager = ConcurrencyManager()
load_balancer = LoadBalancer(token_manager, concurrency_manager)
token_manager.register_credits_recovered_callback(load_balancer.notify_credits_recovered)
generation_queue = GenerationQueueManager()
generation_handler = GenerationHandler(
    flow_client,
    token_manager,
    load_balancer,
    db,
    concurrency_manager,
    proxy_manager,  # 添加 proxy_manager 参数
    generation_queue=generation_queue,
)

# Set dependencies
routes.set_generation_handler(generation_handler)
egress_failover_manager = EgressFailoverManager(db, alert_notifier=alert_notifier)
model_catalog_sync_manager = ModelCatalogSyncManager(
    db,
    flow_client,
    token_manager,
    alert_notifier=alert_notifier,
)
generation_handler.egress_failover_manager = egress_failover_manager
generation_handler.model_catalog_sync = model_catalog_sync_manager
generation_handler.alert_notifier = alert_notifier
admin.set_dependencies(token_manager, proxy_manager, db, concurrency_manager)
admin.set_load_balancer(load_balancer)
admin.set_generation_handler(generation_handler)
admin.set_egress_failover_manager(egress_failover_manager)
admin.set_model_catalog_sync_manager(model_catalog_sync_manager)
admin.set_generation_queue_manager(generation_queue)
admin.set_alert_notifier(alert_notifier)

# Create FastAPI app
app = FastAPI(
    title="Flow2API",
    description="OpenAI-compatible API for Google VideoFX (Veo)",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware (allow_credentials must be False when allow_origins=["*"])
_raw_cors_origins = os.environ.get("FLOW2API_CORS_ORIGINS", "").strip()
_cors_origins = (
    [o.strip() for o in _raw_cors_origins.split(",") if o.strip()]
    if _raw_cors_origins
    else ["*"]
)
_cors_allow_credentials = "*" not in _cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)
class SecurityAndCacheHeadersMiddleware:
    """Pure ASGI middleware for security/cache headers.

    Avoids Starlette BaseHTTPMiddleware (@app.middleware("http")), which wraps
    the ASGI receive callable and prevents Request.is_disconnected() from
    observing http.disconnect while long-running generation requests are in-flight.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")

        async def send_with_headers(message):
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {name.lower() for name, _ in headers}
                if b"x-content-type-options" not in existing:
                    headers.append((b"x-content-type-options", b"nosniff"))
                if (
                    path.startswith("/tmp/")
                    and message.get("status") == 200
                    and b"cache-control" not in existing
                ):
                    headers.append(
                        (b"cache-control", b"public, max-age=31536000, immutable")
                    )
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(I18nMiddleware)
app.add_middleware(SecurityAndCacheHeadersMiddleware)

# Include routers
app.include_router(routes.router)
app.include_router(admin.router)
app.include_router(flow_entities_routes.router)

# Static files - serve tmp directory for cached files
tmp_dir = Path(__file__).parent.parent / "tmp"
tmp_dir.mkdir(exist_ok=True)
app.mount("/tmp", StaticFiles(directory=str(tmp_dir)), name="tmp")

# HTML routes for frontend
static_path = Path(__file__).parent.parent / "static"
app.mount(
    "/static/locales",
    StaticFiles(directory=str(static_path / "locales")),
    name="locales",
)
_STATIC_PAGE_NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
}


def _static_page_response(file_path: Path) -> FileResponse:
    return FileResponse(str(file_path), headers=_STATIC_PAGE_NO_CACHE_HEADERS)


@app.get("/static/i18n.js", include_in_schema=False)
async def i18n_script():
    return FileResponse(
        str(static_path / "i18n.js"),
        media_type="application/javascript",
        headers=_STATIC_PAGE_NO_CACHE_HEADERS,
    )


@app.get("/static/theme.js", include_in_schema=False)
async def theme_script():
    return FileResponse(
        str(static_path / "theme.js"),
        media_type="application/javascript",
        headers=_STATIC_PAGE_NO_CACHE_HEADERS,
    )


@app.get("/", response_class=HTMLResponse)
async def index():
    """Redirect to login page (or serve manage directly in passwordless mode)"""
    if admin.PASSWORDLESS_ADMIN:
        manage_file = static_path / "manage.html"
        if manage_file.exists():
            return _static_page_response(manage_file)
    login_file = static_path / "login.html"
    if login_file.exists():
        return _static_page_response(login_file)
    return HTMLResponse(
        content="<h1>Flow2API</h1><p>Frontend not found</p>", status_code=404
    )


@app.get("/login", response_class=HTMLResponse)
async def login_page():
    """Login page"""
    if admin.PASSWORDLESS_ADMIN:
        return RedirectResponse(url="/manage", status_code=302)
    login_file = static_path / "login.html"
    if login_file.exists():
        return _static_page_response(login_file)
    return HTMLResponse(content="<h1>Login Page Not Found</h1>", status_code=404)


@app.get("/manage", response_class=HTMLResponse)
async def manage_page(request: Request):
    """Management console page"""
    guard_response = _ensure_admin_page_session(request)
    if guard_response is not None:
        return guard_response
    manage_file = static_path / "manage.html"
    if manage_file.exists():
        return _static_page_response(manage_file)
    return HTMLResponse(content="<h1>Management Page Not Found</h1>", status_code=404)


@app.get("/test", response_class=HTMLResponse)
async def test_page(request: Request):
    """Model testing page"""
    guard_response = _ensure_admin_page_session(request)
    if guard_response is not None:
        return guard_response
    test_file = static_path / "test.html"
    if test_file.exists():
        return _static_page_response(test_file)
    return HTMLResponse(content="<h1>Test Page Not Found</h1>", status_code=404)


@app.get("/ready")
async def readiness_probe():
    """Readiness probe: returns 200 when DB is healthy, not draining, and >=1 active token exists."""
    import json as _json

    draining = bool(generation_queue.is_draining())
    try:
        active_tokens = await db.get_active_tokens()
        active_count = len(active_tokens)
        image_enabled_count = sum(
            1 for t in active_tokens if getattr(t, "image_enabled", True)
        )
        video_enabled_count = sum(
            1 for t in active_tokens if getattr(t, "video_enabled", False)
        )
        db_ok = True
    except Exception as exc:
        return Response(
            content=_json.dumps(
                {"status": "not_ready", "reason": f"db_error: {exc}", "draining": draining}
            ),
            status_code=503,
            media_type="application/json",
        )

    ready = db_ok and not draining and active_count >= 1
    payload = {
        "status": "ready" if ready else "not_ready",
        "db_ok": db_ok,
        "draining": draining,
        "active_tokens": active_count,
        "image_enabled_tokens": image_enabled_count,
        "video_enabled_tokens": video_enabled_count,
    }
    return Response(
        content=_json.dumps(payload),
        status_code=200 if ready else 503,
        media_type="application/json",
    )


@app.get("/metrics")
async def metrics(request: Request):
    """Prometheus metrics endpoint for the main Flow2API service."""
    import hmac as _hmac

    required_token = os.environ.get("FLOW2API_METRICS_TOKEN", "").strip()
    if required_token:
        auth_header = str(request.headers.get("authorization") or "").strip()
        provided = (
            auth_header[7:].strip()
            if auth_header.lower().startswith("bearer ")
            else str(request.query_params.get("token") or "").strip()
        )
        if not provided or not _hmac.compare_digest(
            provided.encode("utf-8"), required_token.encode("utf-8")
        ):
            return Response(
                content="Unauthorized",
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
    payload = await render_main_metrics(
        db,
        concurrency_manager=concurrency_manager,
        load_balancer=load_balancer,
    )
    return Response(content=payload, media_type=CONTENT_TYPE_LATEST)


def _ensure_admin_page_session(request: Request):
    token = admin.get_admin_token_from_cookie(request)
    if not admin.is_admin_session_token_valid(token):
        return RedirectResponse(url="/login", status_code=302)
    return None
