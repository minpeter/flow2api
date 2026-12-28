"""Database storage layer for Flow2API"""

import asyncio
import atexit
import aiosqlite
import json
import logging
import os
import queue
import re
import sqlite3
import sys
import time
import weakref
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Optional, List, Dict, Any, Tuple, Iterable
from pathlib import Path
from .account_tiers import (
    PAYGATE_TIER_TIER1P5,
    PAYGATE_TIER_TWO,
    canonicalize_paygate_tier,
    get_paygate_tier_rank,
)
from .config import DEFAULT_YESCAPTCHA_TASK_TYPE, normalize_yescaptcha_task_type
from .quota_models import (
    classify_request_media_type,
    compute_chaining_24h_window,
    compute_rolling_24h_quota_predictor,
    extract_model_resolution,
    get_official_daily_cap,
    get_quota_unit_weight,
    is_weighted_quota_family,
    normalize_quota_model_family,
)
from .models import (
    Token,
    TokenStats,
    Task,
    RequestLog,
    AdminConfig,
    ProxyConfig,
    GenerationConfig,
    CacheConfig,
    Project,
    CaptchaConfig,
    DebugConfig,
    PluginConfig,
    CallLogicConfig,
    TokenRefreshConfig,
)

_UNSET = object()
_db_logger = logging.getLogger(__name__)


def _evict_uploaded_image_l1_cache(
    *,
    token_id: Optional[int] = None,
    project_id: Optional[str] = None,
) -> None:
    """Keep the process-local L1 uploaded-image cache aligned with L2 deletions."""
    root_pkg = (__package__ or "src.core").rpartition(".")[0] or "src"
    gh_mod = sys.modules.get(f"{root_pkg}.services.generation_handler")
    if gh_mod is None:
        return
    if token_id is not None:
        evict_token = getattr(gh_mod, "evict_uploaded_image_cache_for_token", None)
        if callable(evict_token):
            evict_token(token_id)
    if project_id is not None:
        evict_project = getattr(gh_mod, "evict_uploaded_image_cache_for_project", None)
        if callable(evict_project):
            evict_project(project_id)


class _DetachedCloseFuture:
    """Minimal Future-like shim to close sqlite3 on its aiosqlite worker thread when its loop is gone."""

    def get_loop(self):
        return self

    def call_soon_threadsafe(self, *args, **kwargs):
        return None


_ACTIVE_DATABASES: "weakref.WeakSet[Database]" = weakref.WeakSet()


def _close_all_databases_at_exit() -> None:
    for db in list(_ACTIVE_DATABASES):
        try:
            db._close_pool_sync()
        except Exception:
            pass


atexit.register(_close_all_databases_at_exit)


class Database:
    """SQLite database manager"""

    def __init__(self, db_path: str = None, *, pool_connections: Optional[bool] = None):
        explicit_db_path = db_path is not None
        if db_path is None:
            # Store database in data directory
            data_dir = Path(__file__).parent.parent.parent / "data"
            data_dir.mkdir(exist_ok=True)
            db_path = str(data_dir / "flow.db")
        self.db_path = db_path
        self._pool_enabled = (not explicit_db_path) if pool_connections is None else bool(pool_connections)
        self._write_lock = asyncio.Lock()
        self._connect_timeout = 30
        self._busy_timeout_ms = 30000
        self._pool_loop: Optional[asyncio.AbstractEventLoop] = None
        self._pool_db_stat: Optional[Tuple[int, int]] = None
        self._write_conn: Optional[aiosqlite.Connection] = None
        self._read_pool: Optional[asyncio.Queue] = None
        self._read_pool_size = 4
        self._pool_init_lock: Optional[asyncio.Lock] = None
        self._pool_init_lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._tokens_revision: int = 0
        _ACTIVE_DATABASES.add(self)

    def db_exists(self) -> bool:
        """Check if database file exists"""
        return Path(self.db_path).exists()

    def _is_memory_db(self) -> bool:
        path = str(self.db_path or "")
        return path == ":memory:" or path.startswith("file::memory:")

    def _current_file_stat(self) -> Optional[Tuple[int, int]]:
        if self._is_memory_db():
            return None
        try:
            st = os.stat(self.db_path)
            return (int(st.st_dev), int(st.st_ino))
        except OSError:
            return None

    async def _configure_connection(self, db, *, enable_wal: bool = False):
        """Apply SQLite runtime settings for better concurrent behavior."""
        await db.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
        await db.execute("PRAGMA foreign_keys = ON")
        if enable_wal and not self._is_memory_db():
            await db.execute("PRAGMA journal_mode = WAL")
            await db.execute("PRAGMA wal_autocheckpoint = 200")
        await db.execute("PRAGMA synchronous = NORMAL")
        await db.execute("PRAGMA temp_store = MEMORY")
        await db.execute("PRAGMA cache_size = -32000")
        if not self._is_memory_db():
            await db.execute("PRAGMA mmap_size = 134217728")

    async def _open_configured_connection(self, *, enable_wal: bool = False) -> aiosqlite.Connection:
        conn = aiosqlite.connect(self.db_path, timeout=self._connect_timeout)
        if hasattr(conn, "daemon"):
            conn.daemon = True
        db = await conn
        try:
            await self._configure_connection(db, enable_wal=enable_wal)
            return db
        except Exception:
            try:
                await db.close()
            except Exception:
                pass
            raise

    @staticmethod
    async def _close_conn_quietly(conn: Optional[aiosqlite.Connection]) -> None:
        if conn is None:
            return
        try:
            await conn.close()
        except Exception:
            pass

    @staticmethod
    def _drain_closed_loop_tx_items(tx: Any) -> List[Any]:
        """Remove queued (future, fn) items whose event loop is already closed.

        In aiosqlite 0.20.0, Connection.run() calls
        future.get_loop().call_soon_threadsafe(...) without catching
        RuntimeError("Event loop is closed"). Draining closed-loop items before
        enqueueing our close callable prevents the worker thread from crashing
        before closing the underlying sqlite3 connection.
        """
        if tx is None or not hasattr(tx, "get_nowait") or not hasattr(tx, "put_nowait"):
            return []
        preserved_live: List[Any] = []
        deferred_sentinels: List[Any] = []
        while True:
            try:
                item = tx.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break
            if isinstance(item, tuple) and len(item) == 2:
                future = item[0]
                get_loop = getattr(future, "get_loop", None)
                if callable(get_loop):
                    try:
                        loop = get_loop()
                        is_closed = getattr(loop, "is_closed", None)
                        if callable(is_closed) and is_closed():
                            continue
                    except Exception:
                        continue
                preserved_live.append(item)
            else:
                deferred_sentinels.append(item)
        for item in preserved_live:
            try:
                tx.put_nowait(item)
            except Exception:
                pass
        return deferred_sentinels

    @staticmethod
    def _close_conn_sync_quietly(conn: Optional[aiosqlite.Connection]) -> None:
        """Close an aiosqlite.Connection when its event loop is closed or unavailable."""
        if conn is None:
            return
        try:
            is_alive = bool(getattr(conn, "is_alive", lambda: False)())
            raw_conn = getattr(conn, "_connection", None)
            tx = getattr(conn, "_tx", None)
            deferred_sentinels: List[Any] = []
            if is_alive and tx is not None:
                deferred_sentinels = Database._drain_closed_loop_tx_items(tx)
            if is_alive and raw_conn is not None and tx is not None:
                def _close_on_worker() -> None:
                    try:
                        raw_conn.close()
                    finally:
                        try:
                            conn._connection = None
                        except Exception:
                            pass

                tx.put_nowait((_DetachedCloseFuture(), _close_on_worker))
            if is_alive or getattr(conn, "_running", False):
                stop_fn = getattr(conn, "_stop_running", None) or getattr(conn, "stop", None)
                if callable(stop_fn):
                    stop_fn()
            if tx is not None:
                for sentinel in deferred_sentinels:
                    try:
                        tx.put_nowait(sentinel)
                    except Exception:
                        pass
            if is_alive and hasattr(conn, "join"):
                conn.join(timeout=1.0)
            still_alive = bool(getattr(conn, "is_alive", lambda: False)())
            if not still_alive and getattr(conn, "_connection", None) is not None:
                try:
                    conn._connection = None
                except Exception:
                    pass
        except Exception:
            pass

    @staticmethod
    def _drain_pool_connections(
        old_write: Optional[aiosqlite.Connection],
        old_queue: Optional[asyncio.Queue],
    ) -> List[aiosqlite.Connection]:
        conns: List[aiosqlite.Connection] = []
        if old_queue is not None:
            while not old_queue.empty():
                try:
                    conn = old_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if conn is not None:
                    conns.append(conn)
        if old_write is not None:
            conns.append(old_write)
        return conns

    @classmethod
    def _close_conns_sync_quietly(cls, conns: List[aiosqlite.Connection]) -> None:
        for conn in conns:
            cls._close_conn_sync_quietly(conn)

    def _close_pool_sync(self) -> None:
        """Synchronously close pooled connections (safe for atexit or closed-loop teardown)."""
        old_write = self._write_conn
        old_queue = self._read_pool
        self._write_conn = None
        self._read_pool = None
        self._pool_loop = None
        self._pool_db_stat = None

        old_conns = self._drain_pool_connections(old_write, old_queue)
        if old_conns:
            self._close_conns_sync_quietly(old_conns)

    async def _reset_pool_for_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        old_loop = self._pool_loop
        old_write = self._write_conn
        old_queue = self._read_pool
        self._write_conn = None
        self._read_pool = asyncio.Queue(maxsize=self._read_pool_size)
        self._pool_loop = loop
        self._pool_db_stat = self._current_file_stat()

        # Close cached connections from the previous loop; if the old loop is gone,
        # tear down their worker threads off the new event loop instead of leaking threads/FDs.
        old_conns = self._drain_pool_connections(old_write, old_queue)
        if not old_conns:
            return
        if old_loop is loop:
            for conn in old_conns:
                await self._close_conn_quietly(conn)
        else:
            await asyncio.to_thread(self._close_conns_sync_quietly, old_conns)

    def _needs_pool_reset(
        self,
        loop: asyncio.AbstractEventLoop,
        current_stat: Optional[Tuple[int, int]],
    ) -> bool:
        return (
            self._pool_loop is not loop
            or self._read_pool is None
            or (
                self._pool_db_stat is not None
                and current_stat is not None
                and current_stat != self._pool_db_stat
            )
            or (
                self._pool_db_stat is not None
                and current_stat is None
                and not self._is_memory_db()
            )
        )

    async def _ensure_pool_ready(self) -> None:
        loop = asyncio.get_running_loop()
        current_stat = self._current_file_stat()
        if not self._needs_pool_reset(loop, current_stat):
            if self._pool_db_stat is None and current_stat is not None:
                self._pool_db_stat = current_stat
            return

        if self._pool_init_lock is None or self._pool_init_lock_loop is not loop:
            self._pool_init_lock = asyncio.Lock()
            self._pool_init_lock_loop = loop
        async with self._pool_init_lock:
            current_stat = self._current_file_stat()
            if self._needs_pool_reset(loop, current_stat):
                await self._reset_pool_for_loop(loop)
            elif self._pool_db_stat is None and current_stat is not None:
                self._pool_db_stat = current_stat

    async def checkpoint_wal(self, mode: str = "TRUNCATE") -> bool:
        """Run a SQLite WAL checkpoint (TRUNCATE/PASSIVE/RESTART) and verify busy==0."""
        if self._is_memory_db():
            return False
        normalized_mode = str(mode or "TRUNCATE").strip().upper()
        if normalized_mode not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
            normalized_mode = "TRUNCATE"
        try:
            async with self._connect(write=True) as db:
                cursor = await db.execute(f"PRAGMA wal_checkpoint({normalized_mode})")
                row = await cursor.fetchone()
                await cursor.close()
            if not row or len(row) < 3:
                return False
            busy, log_frames, checkpointed_frames = int(row[0]), int(row[1]), int(row[2])
            if busy != 0:
                debug_logger.log_warning(
                    f"[DB] PRAGMA wal_checkpoint({normalized_mode}) blocked "
                    f"(busy={busy}, log={log_frames}, checkpointed={checkpointed_frames})"
                )
                return False
            return True
        except Exception:
            return False

    async def close(self) -> None:
        """Close pooled readers first, then TRUNCATE-checkpoint WAL and close write conn."""
        loop = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        old_loop = self._pool_loop
        old_write = self._write_conn
        old_queue = self._read_pool
        self._write_conn = None
        self._read_pool = None
        self._pool_loop = None
        self._pool_db_stat = None
        if loop is not None and old_loop is loop:
            # Close read connections BEFORE checkpointing so SQLite can TRUNCATE the WAL file.
            if old_queue is not None:
                while not old_queue.empty():
                    try:
                        await self._close_conn_quietly(old_queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
            if old_write is not None and not self._is_memory_db():
                try:
                    await old_write.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except Exception:
                    try:
                        await old_write.execute("PRAGMA wal_checkpoint(PASSIVE)")
                    except Exception:
                        pass
            await self._close_conn_quietly(old_write)
        else:
            old_conns = self._drain_pool_connections(old_write, old_queue)
            if not old_conns:
                return
            if loop is not None:
                await asyncio.to_thread(self._close_conns_sync_quietly, old_conns)
            else:
                self._close_conns_sync_quietly(old_conns)

    def _current_stats_date(self) -> str:
        """Return the logical date used by daily token statistics."""
        return date.today().isoformat()

    @asynccontextmanager
    async def _connect(self, *, write: bool = False):
        """Borrow a configured pooled SQLite connection (serializing writes)."""
        if not self._pool_enabled and not self._is_memory_db():
            if write:
                async with self._write_lock:
                    db = await self._open_configured_connection(enable_wal=True)
                    try:
                        yield db
                    finally:
                        await self._close_conn_quietly(db)
                return
            db = await self._open_configured_connection(enable_wal=False)
            try:
                yield db
            finally:
                await self._close_conn_quietly(db)
            return

        if write or self._is_memory_db():
            async with self._write_lock:
                await self._ensure_pool_ready()
                db = self._write_conn
                if db is None:
                    db = await self._open_configured_connection(enable_wal=True)
                    self._write_conn = db
                    self._pool_db_stat = self._current_file_stat()
                broken = False
                try:
                    yield db
                except (sqlite3.ProgrammingError, sqlite3.OperationalError):
                    broken = True
                    raise
                except Exception:
                    if getattr(db, "in_transaction", False):
                        try:
                            await db.rollback()
                        except Exception:
                            broken = True
                    raise
                finally:
                    if not broken and getattr(db, "in_transaction", False):
                        try:
                            await db.rollback()
                        except Exception:
                            broken = True
                    if broken:
                        if self._write_conn is db:
                            self._write_conn = None
                        await self._close_conn_quietly(db)
                    else:
                        db.row_factory = None
            return

        await self._ensure_pool_ready()
        pool = self._read_pool
        db: Optional[aiosqlite.Connection] = None
        if pool is not None and not pool.empty():
            try:
                db = pool.get_nowait()
            except asyncio.QueueEmpty:
                db = None
        if db is None:
            db = await self._open_configured_connection(enable_wal=False)
            self._pool_db_stat = self._current_file_stat()

        broken = False
        try:
            yield db
        except (sqlite3.ProgrammingError, sqlite3.OperationalError):
            broken = True
            raise
        finally:
            if not broken:
                db.row_factory = None
                current_pool = self._read_pool
                if current_pool is pool and current_pool is not None:
                    try:
                        current_pool.put_nowait(db)
                        db = None
                    except asyncio.QueueFull:
                        pass
            if db is not None:
                await self._close_conn_quietly(db)

    async def _table_exists(self, db, table_name: str) -> bool:
        """Check if a table exists in the database"""
        cursor = await db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        )
        result = await cursor.fetchone()
        return result is not None

    async def _column_exists(self, db, table_name: str, column_name: str) -> bool:
        """Check if a column exists in a table"""
        try:
            cursor = await db.execute(f"PRAGMA table_info({table_name})")
            columns = await cursor.fetchall()
            return any(col[1] == column_name for col in columns)
        except:
            return False

    async def _ensure_config_rows(self, db, config_dict: dict = None):
        """Ensure all config tables have their default rows

        Args:
            db: Database connection
            config_dict: Configuration dictionary from setting.toml (optional)
                        If None, use default values instead of reading from TOML.
        """
        # Ensure admin_config has a row
        cursor = await db.execute("SELECT COUNT(*) FROM admin_config")
        count = await cursor.fetchone()
        if count[0] == 0:
            admin_username = "admin"
            admin_password = "admin"
            api_key = "han1234"
            error_ban_threshold = 3

            if config_dict:
                global_config = config_dict.get("global", {})
                admin_username = global_config.get("admin_username", "admin")
                admin_password = global_config.get("admin_password", "admin")
                api_key = global_config.get("api_key", "han1234")

                admin_config = config_dict.get("admin", {})
                error_ban_threshold = admin_config.get("error_ban_threshold", 3)

            await db.execute(
                """
                INSERT INTO admin_config (id, username, password, api_key, error_ban_threshold)
                VALUES (1, ?, ?, ?, ?)
            """,
                (admin_username, admin_password, api_key, error_ban_threshold),
            )

        # Ensure proxy_config has a row
        cursor = await db.execute("SELECT COUNT(*) FROM proxy_config")
        count = await cursor.fetchone()
        if count[0] == 0:
            proxy_enabled = False
            proxy_url = None
            media_proxy_enabled = False
            media_proxy_url = None

            if config_dict:
                proxy_config = config_dict.get("proxy", {})
                proxy_enabled = proxy_config.get("proxy_enabled", False)
                proxy_url = proxy_config.get("proxy_url", "")
                proxy_url = proxy_url if proxy_url else None
                media_proxy_enabled = proxy_config.get(
                    "media_proxy_enabled",
                    proxy_config.get("image_io_proxy_enabled", False),
                )
                media_proxy_url = proxy_config.get(
                    "media_proxy_url", proxy_config.get("image_io_proxy_url", "")
                )
                media_proxy_url = media_proxy_url if media_proxy_url else None

            await db.execute(
                """
                INSERT INTO proxy_config (id, enabled, proxy_url, media_proxy_enabled, media_proxy_url)
                VALUES (1, ?, ?, ?, ?)
            """,
                (proxy_enabled, proxy_url, media_proxy_enabled, media_proxy_url),
            )

        # Ensure generation_config has a row
        cursor = await db.execute("SELECT COUNT(*) FROM generation_config")
        count = await cursor.fetchone()
        if count[0] == 0:
            image_timeout = 300
            video_timeout = 1500
            max_retries = 3

            if config_dict:
                generation_config = config_dict.get("generation", {})
                flow_config = config_dict.get("flow", {})
                image_timeout = generation_config.get("image_timeout", 300)
                video_timeout = generation_config.get("video_timeout", 1500)
                max_retries = flow_config.get("max_retries", 3)

            try:
                max_retries = max(1, int(max_retries))
            except Exception:
                max_retries = 3

            await db.execute(
                """
                INSERT INTO generation_config (id, image_timeout, video_timeout, max_retries)
                VALUES (1, ?, ?, ?)
            """,
                (image_timeout, video_timeout, max_retries),
            )

        # Ensure call_logic_config has a row
        cursor = await db.execute("SELECT COUNT(*) FROM call_logic_config")
        count = await cursor.fetchone()
        if count[0] == 0:
            call_mode = "default"
            polling_mode_enabled = False

            if config_dict:
                call_logic_config = config_dict.get("call_logic", {})
                call_mode = call_logic_config.get("call_mode", "default")
                if call_mode not in ("default", "polling"):
                    polling_mode_enabled = call_logic_config.get(
                        "polling_mode_enabled", False
                    )
                    call_mode = "polling" if polling_mode_enabled else "default"
                else:
                    polling_mode_enabled = call_mode == "polling"

            await db.execute(
                """
                INSERT INTO call_logic_config (id, call_mode, polling_mode_enabled)
                VALUES (1, ?, ?)
            """,
                (call_mode, polling_mode_enabled),
            )

        # Ensure cache_config has a row
        cursor = await db.execute("SELECT COUNT(*) FROM cache_config")
        count = await cursor.fetchone()
        if count[0] == 0:
            cache_enabled = False
            cache_timeout = 7200
            cache_base_url = None

            if config_dict:
                cache_config = config_dict.get("cache", {})
                cache_enabled = cache_config.get("enabled", False)
                cache_timeout = cache_config.get("timeout", 7200)
                cache_base_url = cache_config.get("base_url", "")
                # Convert empty string to None
                cache_base_url = cache_base_url if cache_base_url else None

            await db.execute(
                """
                INSERT INTO cache_config (id, cache_enabled, cache_timeout, cache_base_url)
                VALUES (1, ?, ?, ?)
            """,
                (cache_enabled, cache_timeout, cache_base_url),
            )

        # Ensure debug_config has a row
        cursor = await db.execute("SELECT COUNT(*) FROM debug_config")
        count = await cursor.fetchone()
        if count[0] == 0:
            debug_enabled = False
            log_requests = True
            log_responses = True
            mask_token = True

            if config_dict:
                debug_config = config_dict.get("debug", {})
                debug_enabled = debug_config.get("enabled", False)
                log_requests = debug_config.get("log_requests", True)
                log_responses = debug_config.get("log_responses", True)
                mask_token = debug_config.get("mask_token", True)

            await db.execute(
                """
                INSERT INTO debug_config (id, enabled, log_requests, log_responses, mask_token)
                VALUES (1, ?, ?, ?, ?)
            """,
                (debug_enabled, log_requests, log_responses, mask_token),
            )

        # Ensure captcha_config has a row
        cursor = await db.execute("SELECT COUNT(*) FROM captcha_config")
        count = await cursor.fetchone()
        if count[0] == 0:
            captcha_method = "yescaptcha"
            yescaptcha_api_key = ""
            yescaptcha_base_url = "https://api.yescaptcha.com"
            yescaptcha_task_type = DEFAULT_YESCAPTCHA_TASK_TYPE
            twocaptcha_api_key = ""
            twocaptcha_base_url = "https://api.2captcha.com"
            remote_browser_base_url = ""
            remote_browser_api_key = ""
            remote_browser_timeout = 60
            browser_count = 1
            personal_project_pool_size = 4
            personal_max_resident_tabs = 5
            browser_personal_fresh_restart_every_n_solves = 10
            personal_idle_tab_ttl_seconds = 600

            if config_dict:
                captcha_config = config_dict.get("captcha", {})
                captcha_method = captcha_config.get("captcha_method", "yescaptcha")
                yescaptcha_api_key = captcha_config.get("yescaptcha_api_key", "")
                yescaptcha_base_url = captcha_config.get(
                    "yescaptcha_base_url", "https://api.yescaptcha.com"
                )
                yescaptcha_task_type = normalize_yescaptcha_task_type(
                    captcha_config.get("yescaptcha_task_type")
                )
                twocaptcha_api_key = captcha_config.get("twocaptcha_api_key", "")
                twocaptcha_base_url = captcha_config.get(
                    "twocaptcha_base_url", "https://api.2captcha.com"
                )
                remote_browser_base_url = captcha_config.get(
                    "remote_browser_base_url", ""
                )
                remote_browser_api_key = captcha_config.get(
                    "remote_browser_api_key", ""
                )
                remote_browser_timeout = captcha_config.get(
                    "remote_browser_timeout", 60
                )
                browser_count = captcha_config.get("browser_count", 1)
                personal_project_pool_size = captcha_config.get(
                    "personal_project_pool_size", 4
                )
                personal_max_resident_tabs = captcha_config.get(
                    "personal_max_resident_tabs", 5
                )
                browser_personal_fresh_restart_every_n_solves = captcha_config.get(
                    "browser_personal_fresh_restart_every_n_solves", 10
                )
                personal_idle_tab_ttl_seconds = captcha_config.get(
                    "personal_idle_tab_ttl_seconds", 600
                )
            try:
                remote_browser_timeout = max(5, int(remote_browser_timeout))
            except Exception:
                remote_browser_timeout = 60
            try:
                browser_count = max(1, int(browser_count))
            except Exception:
                browser_count = 1
            try:
                personal_project_pool_size = max(
                    1, min(50, int(personal_project_pool_size))
                )
            except Exception:
                personal_project_pool_size = 4
            try:
                personal_max_resident_tabs = max(
                    1, min(50, int(personal_max_resident_tabs))
                )
            except Exception:
                personal_max_resident_tabs = 5
            try:
                browser_personal_fresh_restart_every_n_solves = max(
                    0, int(browser_personal_fresh_restart_every_n_solves)
                )
            except Exception:
                browser_personal_fresh_restart_every_n_solves = 10
            try:
                personal_idle_tab_ttl_seconds = max(
                    60, int(personal_idle_tab_ttl_seconds)
                )
            except Exception:
                personal_idle_tab_ttl_seconds = 600

            await db.execute(
                """
                INSERT INTO captcha_config (
                    id, captcha_method, yescaptcha_api_key, yescaptcha_base_url,
                    yescaptcha_task_type,
                    remote_browser_base_url, remote_browser_api_key, remote_browser_timeout,
                    browser_count, personal_project_pool_size,
                    personal_max_resident_tabs, browser_personal_fresh_restart_every_n_solves,
                    personal_idle_tab_ttl_seconds, twocaptcha_api_key, twocaptcha_base_url
                )
                VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                captcha_method,
                yescaptcha_api_key,
                yescaptcha_base_url,
                yescaptcha_task_type,
                remote_browser_base_url,
                remote_browser_api_key,
                remote_browser_timeout,
                browser_count,
                personal_project_pool_size,
                personal_max_resident_tabs,
                browser_personal_fresh_restart_every_n_solves,
                personal_idle_tab_ttl_seconds,
                twocaptcha_api_key,
                twocaptcha_base_url,
                ),
            )

        # 清理历史版本的邮箱不匹配报错记录（现在邮箱按 Flow 页面自动更正）
        try:
            await db.execute(
                "UPDATE tokens SET last_st_refresh_result = '' "
                "WHERE last_st_refresh_result LIKE '%登录账号与当前%'"
            )
        except Exception:
            pass

        # Ensure plugin_config has a row
        cursor = await db.execute("SELECT COUNT(*) FROM plugin_config")
        count = await cursor.fetchone()
        if count[0] == 0:
            await db.execute("""
                INSERT INTO plugin_config (id, connection_token, auto_enable_on_update)
                VALUES (1, '', 1)
            """)

        # Ensure token_refresh_config has a row
        cursor = await db.execute("SELECT COUNT(*) FROM token_refresh_config")
        count = await cursor.fetchone()
        if count[0] == 0:
            await db.execute("""
                INSERT INTO token_refresh_config (id, enabled, refresh_interval_minutes)
                VALUES (1, 1, 30)
            """)

    async def check_and_migrate_db(self, config_dict: dict = None):
        """Check database integrity and perform migrations if needed

        This method is called during upgrade mode to:
        1. Create missing tables (if they don't exist)
        2. Add missing columns to existing tables
        3. Ensure all config tables have default rows

        Args:
            config_dict: Configuration dictionary from setting.toml (optional)
                        Used only to initialize missing config rows with default values.
                        Existing config rows will NOT be overwritten.
        """
        async with self._connect(write=True) as db:
            print("Checking database integrity and performing migrations...")
            await db.execute("PRAGMA journal_mode = WAL")
            await db.execute("PRAGMA synchronous = NORMAL")

            # ========== Step 1: Create missing tables ==========
            # Check and create cache_config table if missing
            if not await self._table_exists(db, "cache_config"):
                print("  ✓ Creating missing table: cache_config")
                await db.execute("""
                    CREATE TABLE cache_config (
                        id INTEGER PRIMARY KEY DEFAULT 1,
                        cache_enabled BOOLEAN DEFAULT 0,
                        cache_timeout INTEGER DEFAULT 7200,
                        cache_base_url TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

            # Check and create proxy_config table if missing
            if not await self._table_exists(db, "proxy_config"):
                print("  ✓ Creating missing table: proxy_config")
                await db.execute("""
                    CREATE TABLE proxy_config (
                        id INTEGER PRIMARY KEY DEFAULT 1,
                        enabled BOOLEAN DEFAULT 0,
                        proxy_url TEXT,
                        media_proxy_enabled BOOLEAN DEFAULT 0,
                        media_proxy_url TEXT,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

            # Check and create call_logic_config table if missing
            if not await self._table_exists(db, "call_logic_config"):
                print("  Creating missing table: call_logic_config")
                await db.execute("""
                    CREATE TABLE call_logic_config (
                        id INTEGER PRIMARY KEY DEFAULT 1,
                        call_mode TEXT DEFAULT 'default',
                        polling_mode_enabled BOOLEAN DEFAULT 0,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

            # Check and create captcha_config table if missing
            if not await self._table_exists(db, "captcha_config"):
                print("  ✓ Creating missing table: captcha_config")
                await db.execute("""
                    CREATE TABLE captcha_config (
                        id INTEGER PRIMARY KEY DEFAULT 1,
                        captcha_method TEXT DEFAULT 'yescaptcha',
                        yescaptcha_api_key TEXT DEFAULT '',
                        yescaptcha_base_url TEXT DEFAULT 'https://api.yescaptcha.com',
                        yescaptcha_task_type TEXT DEFAULT 'RecaptchaV3TaskProxylessM1S9',
                        capmonster_api_key TEXT DEFAULT '',
                        capmonster_base_url TEXT DEFAULT 'https://api.capmonster.cloud',
                        ezcaptcha_api_key TEXT DEFAULT '',
                        ezcaptcha_base_url TEXT DEFAULT 'https://api.ez-captcha.com',
                        capsolver_api_key TEXT DEFAULT '',
                        capsolver_base_url TEXT DEFAULT 'https://api.capsolver.com',
                        captcharun_api_key TEXT DEFAULT '',
                        captcharun_base_url TEXT DEFAULT 'https://api.captcha-run.com',
                        twocaptcha_api_key TEXT DEFAULT '',
                        twocaptcha_base_url TEXT DEFAULT 'https://api.2captcha.com',
                        remote_browser_base_url TEXT DEFAULT '',
                        remote_browser_api_key TEXT DEFAULT '',
                        remote_browser_timeout INTEGER DEFAULT 60,
                        website_key TEXT DEFAULT '6LdsFiUsAAAAAIjVDZcuLhaHiDn5nnHVXVRQGeMV',
                        page_action TEXT DEFAULT 'IMAGE_GENERATION',
                        browser_proxy_enabled BOOLEAN DEFAULT 0,
                        browser_proxy_url TEXT,
                        browser_count INTEGER DEFAULT 1,
                        personal_project_pool_size INTEGER DEFAULT 4,
                        personal_max_resident_tabs INTEGER DEFAULT 5,
                        browser_personal_fresh_restart_every_n_solves INTEGER DEFAULT 10,
                        personal_idle_tab_ttl_seconds INTEGER DEFAULT 600,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

            # Check and create plugin_config table if missing
            if not await self._table_exists(db, "plugin_config"):
                print("  ✓ Creating missing table: plugin_config")
                await db.execute("""
                    CREATE TABLE plugin_config (
                        id INTEGER PRIMARY KEY DEFAULT 1,
                        connection_token TEXT DEFAULT '',
                        auto_enable_on_update BOOLEAN DEFAULT 1,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

            if not await self._table_exists(db, "token_refresh_config"):
                print("  ✓ Creating missing table: token_refresh_config")
                await db.execute("""
                    CREATE TABLE token_refresh_config (
                        id INTEGER PRIMARY KEY DEFAULT 1,
                        enabled BOOLEAN DEFAULT 1,
                        refresh_interval_minutes INTEGER DEFAULT 30,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

            # ========== Step 2: Add missing columns to existing tables ==========
            # Check and add missing columns to tokens table
            if await self._table_exists(db, "tokens"):
                columns_to_add = [
                    ("at", "TEXT"),  # Access Token
                    ("at_expires", "TIMESTAMP"),  # AT expiration time
                    ("credits", "INTEGER DEFAULT 0"),  # Balance
                    ("credits_reset_at", "TIMESTAMP"),  # Next credit reset time (UTC)
                    ("user_paygate_tier", "TEXT"),  # User tier
                    ("current_project_id", "TEXT"),  # Current project UUID
                    ("current_project_name", "TEXT"),  # Project name
                    ("image_enabled", "BOOLEAN DEFAULT 1"),
                    ("video_enabled", "BOOLEAN DEFAULT 1"),
                    ("image_concurrency", "INTEGER DEFAULT -1"),
                    ("video_concurrency", "INTEGER DEFAULT -1"),
                    ("captcha_proxy_url", "TEXT"),  # token级打码代理
                    ("extension_route_key", "TEXT"),  # extension 模式路由键
                    ("protocol_mode", "TEXT DEFAULT 'session'"),  # ST 刷新模式
                    ("google_cookies", "TEXT DEFAULT ''"),  # 协议登录 Google Cookies
                    ("login_account", "TEXT DEFAULT ''"),  # 协议登录账号提示
                    ("login_password", "TEXT DEFAULT ''"),  # 预留
                    ("proxy_url", "TEXT DEFAULT ''"),  # 协议刷新代理
                    ("auto_refresh_enabled", "BOOLEAN DEFAULT 1"),
                    ("refresh_interval_minutes", "INTEGER DEFAULT 30"),
                    ("last_st_refresh_at", "TIMESTAMP"),
                    ("last_st_refresh_result", "TEXT DEFAULT ''"),
                    ("ban_reason", "TEXT"),  # 禁用原因
                    ("banned_at", "TIMESTAMP"),  # 禁用时间
                ]

                for col_name, col_type in columns_to_add:
                    if not await self._column_exists(db, "tokens", col_name):
                        try:
                            await db.execute(
                                f"ALTER TABLE tokens ADD COLUMN {col_name} {col_type}"
                            )
                            print(f"  ✓ Added column '{col_name}' to tokens table")
                        except Exception as e:
                            print(f"  ✗ Failed to add column '{col_name}': {e}")

            # Check and add missing columns to admin_config table
            if await self._table_exists(db, "admin_config"):
                if not await self._column_exists(
                    db, "admin_config", "error_ban_threshold"
                ):
                    try:
                        await db.execute(
                            "ALTER TABLE admin_config ADD COLUMN error_ban_threshold INTEGER DEFAULT 3"
                        )
                        print(
                            "  ✓ Added column 'error_ban_threshold' to admin_config table"
                        )
                    except Exception as e:
                        print(f"  ✗ Failed to add column 'error_ban_threshold': {e}")

            # Check and add missing columns to proxy_config table
            if await self._table_exists(db, "proxy_config"):
                proxy_columns_to_add = [
                    ("media_proxy_enabled", "BOOLEAN DEFAULT 0"),
                    ("media_proxy_url", "TEXT"),
                ]

                for col_name, col_type in proxy_columns_to_add:
                    if not await self._column_exists(db, "proxy_config", col_name):
                        try:
                            await db.execute(
                                f"ALTER TABLE proxy_config ADD COLUMN {col_name} {col_type}"
                            )
                            print(
                                f"  ✓ Added column '{col_name}' to proxy_config table"
                            )
                        except Exception as e:
                            print(f"  ✗ Failed to add column '{col_name}': {e}")

            # Check and add missing columns to generation_config table
            if await self._table_exists(db, "generation_config"):
                generation_columns_to_add = [
                    ("max_retries", "INTEGER DEFAULT 3"),
                ]

                for col_name, col_type in generation_columns_to_add:
                    if not await self._column_exists(db, "generation_config", col_name):
                        try:
                            await db.execute(
                                f"ALTER TABLE generation_config ADD COLUMN {col_name} {col_type}"
                            )
                            print(
                                f"  ✓ Added column '{col_name}' to generation_config table"
                            )
                        except Exception as e:
                            print(f"  ✗ Failed to add column '{col_name}': {e}")

            # Check and add missing columns to captcha_config table
            if await self._table_exists(db, "captcha_config"):
                captcha_columns_to_add = [
                    ("browser_proxy_enabled", "BOOLEAN DEFAULT 0"),
                    ("browser_proxy_url", "TEXT"),
                    (
                        "yescaptcha_task_type",
                        "TEXT DEFAULT 'RecaptchaV3TaskProxylessM1S9'",
                    ),
                    ("capmonster_api_key", "TEXT DEFAULT ''"),
                    (
                        "capmonster_base_url",
                        "TEXT DEFAULT 'https://api.capmonster.cloud'",
                    ),
                    ("ezcaptcha_api_key", "TEXT DEFAULT ''"),
                    ("ezcaptcha_base_url", "TEXT DEFAULT 'https://api.ez-captcha.com'"),
                    ("capsolver_api_key", "TEXT DEFAULT ''"),
                    ("capsolver_base_url", "TEXT DEFAULT 'https://api.capsolver.com'"),
                    ("twocaptcha_api_key", "TEXT DEFAULT ''"),
                    ("twocaptcha_base_url", "TEXT DEFAULT 'https://api.2captcha.com'"),
                    ("captcharun_api_key", "TEXT DEFAULT ''"),
                    (
                        "captcharun_base_url",
                        "TEXT DEFAULT 'https://api.captcha-run.com'",
                    ),
                    ("browser_count", "INTEGER DEFAULT 1"),
                    ("remote_browser_base_url", "TEXT DEFAULT ''"),
                    ("remote_browser_api_key", "TEXT DEFAULT ''"),
                    ("remote_browser_timeout", "INTEGER DEFAULT 60"),
                ]

                for col_name, col_type in captcha_columns_to_add:
                    if not await self._column_exists(db, "captcha_config", col_name):
                        try:
                            await db.execute(
                                f"ALTER TABLE captcha_config ADD COLUMN {col_name} {col_type}"
                            )
                            print(
                                f"  ✓ Added column '{col_name}' to captcha_config table"
                            )
                        except Exception as e:
                            print(f"  ✗ Failed to add column '{col_name}': {e}")

            # Check and add missing columns to token_stats table
            if await self._table_exists(db, "token_stats"):
                stats_columns_to_add = [
                    ("today_image_count", "INTEGER DEFAULT 0"),
                    ("today_video_count", "INTEGER DEFAULT 0"),
                    ("today_error_count", "INTEGER DEFAULT 0"),
                    ("today_date", "DATE"),
                    ("consecutive_error_count", "INTEGER DEFAULT 0"),  # 🆕 连续错误计数
                ]

                for col_name, col_type in stats_columns_to_add:
                    if not await self._column_exists(db, "token_stats", col_name):
                        try:
                            await db.execute(
                                f"ALTER TABLE token_stats ADD COLUMN {col_name} {col_type}"
                            )
                            print(f"  ✓ Added column '{col_name}' to token_stats table")
                        except Exception as e:
                            print(f"  ✗ Failed to add column '{col_name}': {e}")

            # Check and add missing columns to plugin_config table
            if await self._table_exists(db, "plugin_config"):
                plugin_columns_to_add = [
                    ("auto_enable_on_update", "BOOLEAN DEFAULT 1"),  # 默认开启
                ]

                for col_name, col_type in plugin_columns_to_add:
                    if not await self._column_exists(db, "plugin_config", col_name):
                        try:
                            await db.execute(
                                f"ALTER TABLE plugin_config ADD COLUMN {col_name} {col_type}"
                            )
                            print(
                                f"  ✓ Added column '{col_name}' to plugin_config table"
                            )
                        except Exception as e:
                            print(f"  ✗ Failed to add column '{col_name}': {e}")

            if await self._table_exists(db, "token_refresh_config"):
                token_refresh_columns_to_add = [
                    ("enabled", "BOOLEAN DEFAULT 1"),
                    ("refresh_interval_minutes", "INTEGER DEFAULT 30"),
                    ("updated_at", "TIMESTAMP DEFAULT CURRENT_TIMESTAMP"),
                ]

                for col_name, col_type in token_refresh_columns_to_add:
                    if not await self._column_exists(
                        db, "token_refresh_config", col_name
                    ):
                        try:
                            await db.execute(
                                f"ALTER TABLE token_refresh_config ADD COLUMN {col_name} {col_type}"
                            )
                            print(
                                f"  ✓ Added column '{col_name}' to token_refresh_config table"
                            )
                        except Exception as e:
                            print(f"  ✗ Failed to add column '{col_name}': {e}")

            # Check and add missing columns to captcha_config table
            if await self._table_exists(db, "captcha_config"):
                captcha_columns_to_add = [
                    ("personal_project_pool_size", "INTEGER DEFAULT 4"),
                    ("personal_max_resident_tabs", "INTEGER DEFAULT 5"),
                    (
                        "browser_personal_fresh_restart_every_n_solves",
                        "INTEGER DEFAULT 10",
                    ),
                    ("personal_idle_tab_ttl_seconds", "INTEGER DEFAULT 600"),
                ]

                for col_name, col_type in captcha_columns_to_add:
                    if not await self._column_exists(db, "captcha_config", col_name):
                        try:
                            await db.execute(
                                f"ALTER TABLE captcha_config ADD COLUMN {col_name} {col_type}"
                            )
                            print(
                                f"  ✓ Added column '{col_name}' to captcha_config table"
                            )
                        except Exception as e:
                            print(f"  ✗ Failed to add column '{col_name}': {e}")

            # ========== Step 3: Ensure all config tables have default rows ==========
            # Note: This will NOT overwrite existing config rows
            # It only ensures missing rows are created with default values from setting.toml
            await self._ensure_config_rows(db, config_dict=config_dict)

            await db.commit()
            print("Database migration check completed.")

    async def init_db(self):
        """Initialize database tables"""
        async with self._connect(write=True) as db:
            await db.execute("PRAGMA journal_mode = WAL")
            await db.execute("PRAGMA synchronous = NORMAL")
            # Tokens table (Flow2API版本)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS tokens (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    st TEXT UNIQUE NOT NULL,
                    at TEXT,
                    at_expires TIMESTAMP,
                    email TEXT NOT NULL,
                    name TEXT,
                    remark TEXT,
                    is_active BOOLEAN DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_used_at TIMESTAMP,
                    use_count INTEGER DEFAULT 0,
                    credits INTEGER DEFAULT 0,
                    credits_reset_at TIMESTAMP,
                    user_paygate_tier TEXT,
                    current_project_id TEXT,
                    current_project_name TEXT,
                    image_enabled BOOLEAN DEFAULT 1,
                    video_enabled BOOLEAN DEFAULT 1,
                    image_concurrency INTEGER DEFAULT -1,
                    video_concurrency INTEGER DEFAULT -1,
                    captcha_proxy_url TEXT,
                    extension_route_key TEXT,
                    protocol_mode TEXT DEFAULT 'session',
                    google_cookies TEXT DEFAULT '',
                    login_account TEXT DEFAULT '',
                    login_password TEXT DEFAULT '',
                    proxy_url TEXT DEFAULT '',
                    auto_refresh_enabled BOOLEAN DEFAULT 1,
                    refresh_interval_minutes INTEGER DEFAULT 30,
                    last_st_refresh_at TIMESTAMP,
                    last_st_refresh_result TEXT DEFAULT '',
                    ban_reason TEXT,
                    banned_at TIMESTAMP
                )
            """)

            # Projects table (新增)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT UNIQUE NOT NULL,
                    token_id INTEGER NOT NULL,
                    project_name TEXT NOT NULL,
                    tool_name TEXT DEFAULT 'PINHOLE',
                    is_active BOOLEAN DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (token_id) REFERENCES tokens(id)
                )
            """)

            # Token stats table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS token_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    token_id INTEGER NOT NULL,
                    image_count INTEGER DEFAULT 0,
                    video_count INTEGER DEFAULT 0,
                    success_count INTEGER DEFAULT 0,
                    error_count INTEGER DEFAULT 0,
                    last_success_at TIMESTAMP,
                    last_error_at TIMESTAMP,
                    today_image_count INTEGER DEFAULT 0,
                    today_video_count INTEGER DEFAULT 0,
                    today_error_count INTEGER DEFAULT 0,
                    today_date DATE,
                    consecutive_error_count INTEGER DEFAULT 0,
                    FOREIGN KEY (token_id) REFERENCES tokens(id)
                )
            """)

            # Tasks table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT UNIQUE NOT NULL,
                    token_id INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'processing',
                    progress INTEGER DEFAULT 0,
                    result_urls TEXT,
                    error_message TEXT,
                    scene_id TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    completed_at TIMESTAMP,
                    FOREIGN KEY (token_id) REFERENCES tokens(id)
                )
            """)

            # Request logs table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    token_id INTEGER,
                    operation TEXT NOT NULL,
                    request_id TEXT DEFAULT '',
                    request_body TEXT,
                    response_body TEXT,
                    status_code INTEGER NOT NULL,
                    duration FLOAT NOT NULL,
                    status_text TEXT DEFAULT '',
                    progress INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (token_id) REFERENCES tokens(id)
                )
            """)

            # Admin config table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS admin_config (
                    id INTEGER PRIMARY KEY DEFAULT 1,
                    username TEXT DEFAULT 'admin',
                    password TEXT DEFAULT 'admin',
                    api_key TEXT DEFAULT 'han1234',
                    error_ban_threshold INTEGER DEFAULT 3,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Proxy config table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS proxy_config (
                    id INTEGER PRIMARY KEY DEFAULT 1,
                    enabled BOOLEAN DEFAULT 0,
                    proxy_url TEXT,
                    media_proxy_enabled BOOLEAN DEFAULT 0,
                    media_proxy_url TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Generation config table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS generation_config (
                    id INTEGER PRIMARY KEY DEFAULT 1,
                    image_timeout INTEGER DEFAULT 300,
                    video_timeout INTEGER DEFAULT 1500,
                    max_retries INTEGER DEFAULT 3,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Call logic config table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS call_logic_config (
                    id INTEGER PRIMARY KEY DEFAULT 1,
                    call_mode TEXT DEFAULT 'default',
                    polling_mode_enabled BOOLEAN DEFAULT 0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Cache config table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS cache_config (
                    id INTEGER PRIMARY KEY DEFAULT 1,
                    cache_enabled BOOLEAN DEFAULT 0,
                    cache_timeout INTEGER DEFAULT 7200,
                    cache_base_url TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Debug config table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS debug_config (
                    id INTEGER PRIMARY KEY DEFAULT 1,
                    enabled BOOLEAN DEFAULT 0,
                    log_requests BOOLEAN DEFAULT 1,
                    log_responses BOOLEAN DEFAULT 1,
                    mask_token BOOLEAN DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Captcha config table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS captcha_config (
                    id INTEGER PRIMARY KEY DEFAULT 1,
                    captcha_method TEXT DEFAULT 'yescaptcha',
                    yescaptcha_api_key TEXT DEFAULT '',
                    yescaptcha_base_url TEXT DEFAULT 'https://api.yescaptcha.com',
                    yescaptcha_task_type TEXT DEFAULT 'RecaptchaV3TaskProxylessM1S9',
                    capmonster_api_key TEXT DEFAULT '',
                    capmonster_base_url TEXT DEFAULT 'https://api.capmonster.cloud',
                    ezcaptcha_api_key TEXT DEFAULT '',
                    ezcaptcha_base_url TEXT DEFAULT 'https://api.ez-captcha.com',
                    capsolver_api_key TEXT DEFAULT '',
                    capsolver_base_url TEXT DEFAULT 'https://api.capsolver.com',
                    captcharun_api_key TEXT DEFAULT '',
                    captcharun_base_url TEXT DEFAULT 'https://api.captcha-run.com',
                    twocaptcha_api_key TEXT DEFAULT '',
                    twocaptcha_base_url TEXT DEFAULT 'https://api.2captcha.com',
                    remote_browser_base_url TEXT DEFAULT '',
                    remote_browser_api_key TEXT DEFAULT '',
                    remote_browser_timeout INTEGER DEFAULT 60,
                    website_key TEXT DEFAULT '6LdsFiUsAAAAAIjVDZcuLhaHiDn5nnHVXVRQGeMV',
                    page_action TEXT DEFAULT 'IMAGE_GENERATION',

                    browser_proxy_enabled BOOLEAN DEFAULT 0,
                    browser_proxy_url TEXT,
                    browser_count INTEGER DEFAULT 1,
                    personal_project_pool_size INTEGER DEFAULT 4,
                    personal_max_resident_tabs INTEGER DEFAULT 5,
                    browser_personal_fresh_restart_every_n_solves INTEGER DEFAULT 10,
                    personal_idle_tab_ttl_seconds INTEGER DEFAULT 600,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Plugin config table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS plugin_config (
                    id INTEGER PRIMARY KEY DEFAULT 1,
                    connection_token TEXT DEFAULT '',
                    auto_enable_on_update BOOLEAN DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            await db.execute("""
                CREATE TABLE IF NOT EXISTS token_refresh_config (
                    id INTEGER PRIMARY KEY DEFAULT 1,
                    enabled BOOLEAN DEFAULT 1,
                    refresh_interval_minutes INTEGER DEFAULT 30,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            await db.execute("""
                CREATE TABLE IF NOT EXISTS video_media_origins (
                    media_id TEXT PRIMARY KEY,
                    token_id INTEGER,
                    project_id TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)

            await db.execute("""
                CREATE TABLE IF NOT EXISTS media_origins (
                    media_id TEXT PRIMARY KEY,
                    token_id INTEGER NOT NULL,
                    project_id TEXT,
                    source TEXT DEFAULT 'unknown',
                    created_at INTEGER NOT NULL
                )
            """)

            await db.execute("""
                CREATE TABLE IF NOT EXISTS uploaded_image_cache (
                    token_id INTEGER NOT NULL,
                    project_id TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL,
                    media_id TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (token_id, project_id, image_sha256)
                )
            """)

            await db.execute("""
                CREATE TABLE IF NOT EXISTS token_quota_cooldowns (
                    token_id INTEGER NOT NULL,
                    scope_key TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    credits INTEGER,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (token_id, scope_key)
                )
            """)

            await db.execute("""
                CREATE TABLE IF NOT EXISTS quota_usage_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    token_id INTEGER NOT NULL,
                    scope TEXT NOT NULL,
                    model TEXT NOT NULL,
                    model_family TEXT NOT NULL,
                    image_type TEXT NOT NULL DEFAULT '',
                    resolution TEXT NOT NULL DEFAULT ''
                )
            """)
            if not await self._column_exists(db, "quota_usage_events", "image_type"):
                await db.execute(
                    "ALTER TABLE quota_usage_events ADD COLUMN image_type TEXT NOT NULL DEFAULT ''"
                )
            if not await self._column_exists(db, "quota_usage_events", "resolution"):
                await db.execute(
                    "ALTER TABLE quota_usage_events ADD COLUMN resolution TEXT NOT NULL DEFAULT ''"
                )

            await db.execute("""
                CREATE TABLE IF NOT EXISTS quota_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    token_id INTEGER NOT NULL,
                    scope TEXT NOT NULL,
                    model TEXT NOT NULL,
                    model_family TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    rolling_1h INTEGER NOT NULL DEFAULT 0,
                    rolling_24h INTEGER NOT NULL DEFAULT 0,
                    utc_day INTEGER NOT NULL DEFAULT 0,
                    kst_day INTEGER NOT NULL DEFAULT 0,
                    credits INTEGER,
                    detail TEXT
                )
            """)

            await db.execute("""
                CREATE TABLE IF NOT EXISTS idempotency_records (
                    cache_key TEXT PRIMARY KEY,
                    scope TEXT NOT NULL,
                    idem_key TEXT NOT NULL,
                    request_hash TEXT NOT NULL DEFAULT '',
                    status_code INTEGER NOT NULL,
                    response_body TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )
            """)

            # Create indexes
            await db.execute("CREATE INDEX IF NOT EXISTS idx_task_id ON tasks(task_id)")
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_created_at ON tasks(created_at DESC)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_idempotency_records_expires_at "
                "ON idempotency_records(expires_at)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_idempotency_records_idem_key "
                "ON idempotency_records(idem_key, created_at DESC)"
            )
            await db.execute(
                "DROP INDEX IF EXISTS idx_video_media_origins_updated_at"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_video_media_origins_updated_at_media_id "
                "ON video_media_origins(updated_at, media_id)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_media_origins_created_at "
                "ON media_origins(created_at)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_uploaded_image_cache_updated_at "
                "ON uploaded_image_cache(updated_at, token_id, project_id, image_sha256)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_uploaded_image_cache_sha256 "
                "ON uploaded_image_cache(image_sha256, updated_at DESC)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_quota_usage_token_family_created "
                "ON quota_usage_events(token_id, model_family, created_at DESC)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_quota_usage_created "
                "ON quota_usage_events(created_at DESC)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_quota_events_token_family_created "
                "ON quota_events(token_id, model_family, created_at DESC)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_quota_events_created "
                "ON quota_events(created_at DESC)"
            )
            await db.execute("CREATE INDEX IF NOT EXISTS idx_token_st ON tokens(st)")
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_project_id ON projects(project_id)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_tokens_email ON tokens(email)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_tokens_is_active_last_used_at ON tokens(is_active, last_used_at)"
            )

            # Migrate request_logs table if needed
            await self._migrate_request_logs(db)

            # Request logs query indexes (列表按 created_at 排序 / token 过滤 / status_code / request_id)
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_request_logs_created_at ON request_logs(created_at DESC)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_request_logs_token_id_created_at ON request_logs(token_id, created_at DESC)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_request_logs_status_code ON request_logs(status_code)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_request_logs_request_id ON request_logs(request_id)"
            )

            # Token stats lookup index
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_token_stats_token_id ON token_stats(token_id)"
            )

            await db.commit()

    async def _migrate_request_logs(self, db):
        """Migrate request_logs table from old schema to new schema"""
        try:
            has_model = await self._column_exists(db, "request_logs", "model")
            has_operation = await self._column_exists(db, "request_logs", "operation")

            if has_model and not has_operation:
                print("?? ?????request_logs???,????...")
                await db.execute("ALTER TABLE request_logs RENAME TO request_logs_old")
                await db.execute("""
                    CREATE TABLE request_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        token_id INTEGER,
                        operation TEXT NOT NULL,
                        request_body TEXT,
                        response_body TEXT,
                        status_code INTEGER NOT NULL,
                        duration FLOAT NOT NULL,
                        status_text TEXT DEFAULT '',
                        progress INTEGER DEFAULT 0,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (token_id) REFERENCES tokens(id)
                    )
                """)
                await db.execute("""
                    INSERT INTO request_logs (token_id, operation, request_body, status_code, duration, status_text, progress, created_at, updated_at)
                    SELECT
                        token_id,
                        model as operation,
                        json_object('model', model, 'prompt', substr(prompt, 1, 100)) as request_body,
                        CASE
                            WHEN status = 'completed' THEN 200
                            WHEN status = 'failed' THEN 500
                            ELSE 102
                        END as status_code,
                        response_time as duration,
                        CASE
                            WHEN status = 'completed' THEN 'completed'
                            WHEN status = 'failed' THEN 'failed'
                            ELSE 'processing'
                        END as status_text,
                        CASE
                            WHEN status = 'completed' THEN 100
                            WHEN status = 'failed' THEN 0
                            ELSE 0
                        END as progress,
                        created_at,
                        created_at
                    FROM request_logs_old
                """)
                await db.execute("DROP TABLE request_logs_old")
                print("? request_logs?????")

            if not await self._column_exists(db, "request_logs", "status_text"):
                await db.execute(
                    "ALTER TABLE request_logs ADD COLUMN status_text TEXT DEFAULT ''"
                )
            if not await self._column_exists(db, "request_logs", "progress"):
                await db.execute(
                    "ALTER TABLE request_logs ADD COLUMN progress INTEGER DEFAULT 0"
                )
            if not await self._column_exists(db, "request_logs", "updated_at"):
                await db.execute(
                    "ALTER TABLE request_logs ADD COLUMN updated_at TIMESTAMP"
                )
            if not await self._column_exists(db, "request_logs", "model_name"):
                await db.execute(
                    "ALTER TABLE request_logs ADD COLUMN model_name TEXT DEFAULT ''"
                )
            if not await self._column_exists(db, "request_logs", "image_type"):
                await db.execute(
                    "ALTER TABLE request_logs ADD COLUMN image_type TEXT DEFAULT ''"
                )
            if not await self._column_exists(db, "request_logs", "quota_scope"):
                await db.execute(
                    "ALTER TABLE request_logs ADD COLUMN quota_scope TEXT DEFAULT ''"
                )
            if not await self._column_exists(db, "request_logs", "failure_category"):
                await db.execute(
                    "ALTER TABLE request_logs ADD COLUMN failure_category TEXT DEFAULT ''"
                )
            if not await self._column_exists(db, "request_logs", "request_id"):
                await db.execute(
                    "ALTER TABLE request_logs ADD COLUMN request_id TEXT DEFAULT ''"
                )
            await db.execute(
                "UPDATE request_logs SET updated_at = created_at WHERE updated_at IS NULL"
            )
            # Backfill structured media/model metadata on legacy rows missing image_type/model_name
            cur = await db.execute(
                """
                SELECT id, operation, request_body, response_body, status_code
                FROM request_logs
                WHERE (model_name IS NULL OR model_name = '')
                  AND (image_type IS NULL OR image_type = '')
                  AND request_body IS NOT NULL AND request_body != ''
                ORDER BY id DESC
                LIMIT 5000
                """
            )
            legacy_rows = await cur.fetchall()
            if legacy_rows:
                updates = []
                for row_id, op, req_body, resp_body, code in legacy_rows:
                    meta = classify_request_media_type(op, request_body=req_body)
                    fail_cat = ""
                    if code is not None and int(code) >= 400 and resp_body:
                        resp_l = str(resp_body).lower()
                        if "per_model_daily_quota" in resp_l or "daily_quota_reached" in resp_l:
                            fail_cat = "quota_daily"
                        elif "user_quota_reached" in resp_l:
                            fail_cat = "quota_user"
                        elif "user_requests_throttled" in resp_l or "concurrent_limit" in resp_l:
                            fail_cat = "soft_throttle"
                        elif "unusual_activity" in resp_l:
                            fail_cat = "risk_waf"
                        elif int(code) == 499:
                            fail_cat = "client_cancelled"
                    if meta["model_name"] or meta["image_type"] or fail_cat:
                        updates.append(
                            (
                                meta["model_name"],
                                meta["image_type"],
                                meta["quota_scope"],
                                fail_cat,
                                int(row_id),
                            )
                        )
                if updates:
                    await db.executemany(
                        """
                        UPDATE request_logs
                        SET model_name = ?, image_type = ?, quota_scope = ?, failure_category = ?
                        WHERE id = ?
                        """,
                        updates,
                    )
        except Exception as e:
            print(f"?? request_logs?????: {e}")
            # Continue even if migration fails

    async def _ensure_token_identity_available(
        self,
        db,
        *,
        email: Optional[str] = None,
        login_account: Optional[str] = None,
        exclude_token_id: Optional[int] = None,
    ) -> None:
        identities = sorted(
            {
                str(value or "").strip().lower()
                for value in (email, login_account)
                if str(value or "").strip()
            }
        )
        if not identities:
            return
        clauses = []
        params: List[Any] = []
        for identity in identities:
            clauses.append(
                "(email = ? COLLATE NOCASE OR login_account = ? COLLATE NOCASE)"
            )
            params.extend((identity, identity))
        query = "SELECT id FROM tokens WHERE (" + " OR ".join(clauses) + ")"
        if exclude_token_id is not None:
            query += " AND id != ?"
            params.append(exclude_token_id)
        query += " LIMIT 1"
        cursor = await db.execute(query, params)
        if await cursor.fetchone():
            raise ValueError(f"账号已存在: {identities[0]}")

    # Token operations
    async def add_token(self, token: Token) -> int:
        """Add a new token"""
        async with self._connect(write=True) as db:
            await db.execute("BEGIN IMMEDIATE")
            await self._ensure_token_identity_available(
                db,
                email=token.email,
                login_account=token.login_account,
            )
            cursor = await db.execute(
                """
                INSERT INTO tokens (st, at, at_expires, email, name, remark, is_active,
                                   credits, credits_reset_at, user_paygate_tier, current_project_id, current_project_name,
                                   image_enabled, video_enabled, image_concurrency, video_concurrency,
                                   captcha_proxy_url, extension_route_key,
                                   protocol_mode, google_cookies, login_account, login_password,
                                   proxy_url, auto_refresh_enabled, refresh_interval_minutes,
                                   last_st_refresh_at, last_st_refresh_result)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    token.st,
                    token.at,
                    token.at_expires,
                    token.email,
                    token.name,
                    token.remark,
                    token.is_active,
                    token.credits,
                    token.credits_reset_at,
                    token.user_paygate_tier,
                    token.current_project_id,
                    token.current_project_name,
                    token.image_enabled,
                    token.video_enabled,
                    token.image_concurrency,
                    token.video_concurrency,
                    token.captcha_proxy_url,
                    token.extension_route_key,
                    token.protocol_mode,
                    token.google_cookies,
                    token.login_account,
                    token.login_password,
                    token.proxy_url,
                    token.auto_refresh_enabled,
                    token.refresh_interval_minutes,
                    token.last_st_refresh_at,
                    token.last_st_refresh_result,
                ),
            )
            await db.commit()
            self._tokens_revision += 1
            token_id = cursor.lastrowid

            # Create stats entry
            await db.execute(
                """
                INSERT INTO token_stats (token_id) VALUES (?)
            """,
                (token_id,),
            )
            await db.commit()

            return token_id

    async def get_token(self, token_id: int) -> Optional[Token]:
        """Get token by ID"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM tokens WHERE id = ?", (token_id,))
            row = await cursor.fetchone()
            if row:
                return Token(**dict(row))
            return None

    async def get_token_by_st(self, st: str) -> Optional[Token]:
        """Get token by ST"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM tokens WHERE st = ?", (st,))
            row = await cursor.fetchone()
            if row:
                return Token(**dict(row))
            return None

    async def get_token_by_email(self, email: str) -> Optional[Token]:
        """Get token by email"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT * FROM tokens
                WHERE email = ? COLLATE NOCASE
                   OR login_account = ? COLLATE NOCASE
                ORDER BY id DESC
                LIMIT 1
                """,
                (email, email),
            )
            row = await cursor.fetchone()
            if row:
                return Token(**dict(row))
            return None

    async def get_all_tokens(self) -> List[Token]:
        """Get all tokens"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM tokens ORDER BY created_at DESC")
            rows = await cursor.fetchall()
            return [Token(**dict(row)) for row in rows]

    async def get_all_tokens_with_stats(self) -> List[Dict[str, Any]]:
        """Get all tokens with merged statistics in one query"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            today = self._current_stats_date()
            cursor = await db.execute(
                """
                SELECT
                    t.*,
                    COALESCE(ts.image_count, 0) AS image_count,
                    COALESCE(ts.video_count, 0) AS video_count,
                    COALESCE(ts.error_count, 0) AS error_count,
                    COALESCE(CASE WHEN ts.today_date = ? THEN ts.today_image_count ELSE 0 END, 0) AS today_image_count,
                    COALESCE(CASE WHEN ts.today_date = ? THEN ts.today_video_count ELSE 0 END, 0) AS today_video_count,
                    COALESCE(CASE WHEN ts.today_date = ? THEN ts.today_error_count ELSE 0 END, 0) AS today_error_count,
                    COALESCE(ts.consecutive_error_count, 0) AS consecutive_error_count,
                    ts.last_error_at AS last_error_at
                FROM tokens t
                LEFT JOIN token_stats ts ON ts.token_id = t.id
                ORDER BY t.created_at DESC
            """,
                (today, today, today),
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    async def get_dashboard_stats(self) -> Dict[str, Any]:
        """Get dashboard counters with aggregated SQL queries"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            today = self._current_stats_date()

            token_cursor = await db.execute("""
                SELECT
                    COUNT(*) AS total_tokens,
                    COALESCE(SUM(CASE WHEN is_active = 1 THEN 1 ELSE 0 END), 0) AS active_tokens,
                    COALESCE(SUM(CASE WHEN is_active = 1 THEN credits ELSE 0 END), 0) AS active_credits,
                    COALESCE(SUM(credits), 0) AS total_credits
                FROM tokens
            """)
            token_row = await token_cursor.fetchone()

            reset_cursor = await db.execute("""
                SELECT credits_reset_at
                FROM tokens
                WHERE is_active = 1 AND credits_reset_at IS NOT NULL
            """)
            reset_rows = await reset_cursor.fetchall()
            earliest_reset: Optional[datetime] = None
            for r in reset_rows:
                raw_val = r["credits_reset_at"]
                dt_val: Optional[datetime] = None
                if isinstance(raw_val, datetime):
                    dt_val = raw_val
                elif isinstance(raw_val, str) and raw_val.strip():
                    try:
                        dt_val = datetime.fromisoformat(raw_val.strip().replace("Z", "+00:00"))
                    except ValueError:
                        dt_val = None
                if dt_val is not None:
                    if dt_val.tzinfo is None:
                        dt_val = dt_val.replace(tzinfo=timezone.utc)
                    else:
                        dt_val = dt_val.astimezone(timezone.utc)
                    if earliest_reset is None or dt_val < earliest_reset:
                        earliest_reset = dt_val

            stats_cursor = await db.execute(
                """
                SELECT
                    COALESCE(SUM(image_count), 0) AS total_images,
                    COALESCE(SUM(video_count), 0) AS total_videos,
                    COALESCE(SUM(error_count), 0) AS total_errors,
                    COALESCE(SUM(CASE WHEN today_date = ? THEN today_image_count ELSE 0 END), 0) AS today_images,
                    COALESCE(SUM(CASE WHEN today_date = ? THEN today_video_count ELSE 0 END), 0) AS today_videos,
                    COALESCE(SUM(CASE WHEN today_date = ? THEN today_error_count ELSE 0 END), 0) AS today_errors
                FROM token_stats
            """,
                (today, today, today),
            )
            stats_row = await stats_cursor.fetchone()

            token_data = dict(token_row) if token_row else {}
            stats_data = dict(stats_row) if stats_row else {}

            return {
                "total_tokens": int(token_data.get("total_tokens") or 0),
                "active_tokens": int(token_data.get("active_tokens") or 0),
                "active_credits": int(token_data.get("active_credits") or 0),
                "total_credits": int(token_data.get("total_credits") or 0),
                "earliest_credits_reset_at": (
                    earliest_reset.isoformat() if earliest_reset is not None else None
                ),
                "total_images": int(stats_data.get("total_images") or 0),
                "total_videos": int(stats_data.get("total_videos") or 0),
                "total_errors": int(stats_data.get("total_errors") or 0),
                "today_images": int(stats_data.get("today_images") or 0),
                "today_videos": int(stats_data.get("today_videos") or 0),
                "today_errors": int(stats_data.get("today_errors") or 0),
            }

    async def get_system_info_stats(self) -> Dict[str, int]:
        """Get lightweight system counters used by admin dashboard"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("""
                SELECT
                    COUNT(*) AS total_tokens,
                    COALESCE(SUM(CASE WHEN is_active = 1 THEN 1 ELSE 0 END), 0) AS active_tokens,
                    COALESCE(SUM(CASE WHEN is_active = 1 THEN credits ELSE 0 END), 0) AS total_credits
                FROM tokens
            """)
            row = await cursor.fetchone()
            data = dict(row) if row else {}
            return {
                "total_tokens": int(data.get("total_tokens") or 0),
                "active_tokens": int(data.get("active_tokens") or 0),
                "total_credits": int(data.get("total_credits") or 0),
            }

    async def get_active_tokens(self) -> List[Token]:
        """Get all active tokens"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM tokens WHERE is_active = 1 ORDER BY last_used_at ASC"
            )
            rows = await cursor.fetchall()
            return [Token(**dict(row)) for row in rows]

    async def update_token(self, token_id: int, **kwargs):
        """Update token fields"""
        async with self._connect(write=True) as db:
            if "email" in kwargs or "login_account" in kwargs:
                await db.execute("BEGIN IMMEDIATE")
                await self._ensure_token_identity_available(
                    db,
                    email=kwargs.get("email"),
                    login_account=kwargs.get("login_account"),
                    exclude_token_id=token_id,
                )
            updates = []
            params = []

            for key, value in kwargs.items():
                updates.append(f"{key} = ?")
                params.append(value)

            if updates:
                params.append(token_id)
                query = f"UPDATE tokens SET {', '.join(updates)} WHERE id = ?"
                await db.execute(query, params)
                await db.commit()
                self._tokens_revision += 1

    async def increment_token_use_count(
        self, token_id: int, last_used_at: Optional[datetime] = None
    ) -> None:
        """Atomically increment tokens.use_count and update last_used_at."""
        ts = last_used_at or datetime.now()
        async with self._connect(write=True) as db:
            await db.execute(
                "UPDATE tokens SET use_count = COALESCE(use_count, 0) + 1, last_used_at = ? WHERE id = ?",
                (ts, token_id),
            )
            await db.commit()
            self._tokens_revision += 1

    @staticmethod
    def _build_preserve_paygate_tier_assignment(
        incoming_tier: Optional[str],
    ) -> Tuple[str, List[Any]]:
        """Build an atomic SQL assignment preserving confirmed high tiers in DB."""
        incoming_value = canonicalize_paygate_tier(incoming_tier)
        incoming_rank = (
            get_paygate_tier_rank(incoming_value) if incoming_value is not None else -1
        )
        higher_confirmed_tiers = [
            tier
            for tier in (PAYGATE_TIER_TIER1P5, PAYGATE_TIER_TWO)
            if get_paygate_tier_rank(tier) > incoming_rank
        ]
        if not higher_confirmed_tiers:
            return "user_paygate_tier = ?", [incoming_value]

        when_clauses: List[str] = []
        params: List[Any] = []
        for tier in higher_confirmed_tiers:
            when_clauses.append(
                "WHEN UPPER(TRIM(COALESCE(user_paygate_tier, ''))) = ? THEN ?"
            )
            params.extend([tier, tier])
        params.append(incoming_value)
        return (
            f"user_paygate_tier = CASE {' '.join(when_clauses)} ELSE ? END",
            params,
        )

    async def update_token_if_cookie_matches(
        self,
        token_id: int,
        expected_cookies: str,
        *,
        preserve_confirmed_paygate_tier: bool = False,
        expected_email: Any = _UNSET,
        expected_login_account: Any = _UNSET,
        restore_cookie_expired_quarantine: bool = False,
        **kwargs,
    ) -> bool:
        """Save a refresh without overwriting a newer account Cookie push or identity change."""
        allowed = {
            "google_cookies", "st", "at", "at_expires", "credits",
            "credits_reset_at", "user_paygate_tier",
            "last_st_refresh_at", "last_st_refresh_result",
            "email", "login_account", "name",
            "is_active", "ban_reason", "banned_at",
        }
        if not set(kwargs).issubset(allowed) or (
            not kwargs and not restore_cookie_expired_quarantine
        ):
            raise ValueError("Invalid cookie refresh fields")
        if restore_cookie_expired_quarantine and (
            {"is_active", "ban_reason", "banned_at"} & set(kwargs)
        ):
            raise ValueError(
                "Cannot combine restore_cookie_expired_quarantine with explicit status/ban fields"
            )
        async with self._connect(write=True) as db:
            assignments: List[str] = []
            params: List[Any] = []
            for key, value in kwargs.items():
                if key == "user_paygate_tier" and preserve_confirmed_paygate_tier:
                    clause, clause_params = self._build_preserve_paygate_tier_assignment(
                        value
                    )
                    assignments.append(clause)
                    params.extend(clause_params)
                else:
                    assignments.append(f"{key} = ?")
                    params.append(value)

            if restore_cookie_expired_quarantine:
                assignments.extend(
                    [
                        "is_active = CASE WHEN is_active = 0 AND ban_reason = 'cookie_expired' THEN 1 ELSE is_active END",
                        "ban_reason = CASE WHEN is_active = 0 AND ban_reason = 'cookie_expired' THEN NULL ELSE ban_reason END",
                        "banned_at = CASE WHEN is_active = 0 AND ban_reason = 'cookie_expired' THEN NULL ELSE banned_at END",
                    ]
                )

            where_clauses = ["id = ?", "COALESCE(google_cookies, '') = ?"]
            where_params: List[Any] = [token_id, expected_cookies or ""]
            if expected_email is not _UNSET:
                where_clauses.append("LOWER(TRIM(COALESCE(email, ''))) = ?")
                where_params.append(str(expected_email or "").strip().lower())
            if expected_login_account is not _UNSET:
                where_clauses.append("LOWER(TRIM(COALESCE(login_account, ''))) = ?")
                where_params.append(str(expected_login_account or "").strip().lower())

            cursor = await db.execute(
                f"UPDATE tokens SET {', '.join(assignments)} WHERE {' AND '.join(where_clauses)}",
                [*params, *where_params],
            )
            await db.commit()
            if cursor.rowcount > 0:
                self._tokens_revision += 1
            return cursor.rowcount > 0

    async def deduct_token_credits(
        self, token_id: int, amount: int
    ) -> Optional[int]:
        """Atomically decrement a token's cached credit balance (clamped at 0) and return new balance."""
        deduct = max(0, int(amount))
        if deduct <= 0:
            return None
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                "UPDATE tokens SET credits = MAX(0, credits - ?) WHERE id = ? AND credits IS NOT NULL",
                (deduct, int(token_id)),
            )
            if cursor.rowcount <= 0:
                await db.commit()
                return None
            row_cur = await db.execute(
                "SELECT credits FROM tokens WHERE id = ?",
                (int(token_id),),
            )
            row = await row_cur.fetchone()
            await db.commit()
            self._tokens_revision += 1
            return int(row[0]) if row and row[0] is not None else None

    async def delete_token(self, token_id: int):
        """Delete token and related data"""
        async with self._connect(write=True) as db:
            await db.execute(
                "UPDATE request_logs SET token_id = NULL WHERE token_id = ?",
                (token_id,),
            )
            await db.execute("DELETE FROM tasks WHERE token_id = ?", (token_id,))
            await db.execute("DELETE FROM token_stats WHERE token_id = ?", (token_id,))
            await db.execute("DELETE FROM projects WHERE token_id = ?", (token_id,))
            for table in (
                "token_quota_cooldowns",
                "quota_events",
                "quota_usage_events",
                "uploaded_image_cache",
                "video_media_origins",
                "media_origins",
            ):
                try:
                    await db.execute(
                        f"DELETE FROM {table} WHERE token_id = ?",
                        (token_id,),
                    )
                except Exception:
                    pass
            await db.execute("DELETE FROM tokens WHERE id = ?", (token_id,))
            await db.commit()
            self._tokens_revision += 1
        _evict_uploaded_image_l1_cache(token_id=token_id)

    # Project operations
    async def add_project(self, project: Project) -> int:
        """Add a new project"""
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                """
                INSERT INTO projects (project_id, token_id, project_name, tool_name, is_active)
                VALUES (?, ?, ?, ?, ?)
            """,
                (
                    project.project_id,
                    project.token_id,
                    project.project_name,
                    project.tool_name,
                    project.is_active,
                ),
            )
            await db.commit()
            return cursor.lastrowid

    async def get_project_by_id(self, project_id: str) -> Optional[Project]:
        """Get project by UUID"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM projects WHERE project_id = ?", (project_id,)
            )
            row = await cursor.fetchone()
            if row:
                return Project(**dict(row))
            return None

    async def list_active_projects(
        self, token_id: Optional[int] = None, *, project_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        query = """
            SELECT p.project_id, p.project_name, p.token_id,
                   p.project_id = t.current_project_id AS is_current
            FROM projects p JOIN tokens t ON t.id = p.token_id
            WHERE p.is_active = 1 AND t.is_active = 1
        """
        params = []
        if token_id is not None:
            query += " AND p.token_id = ?"
            params.append(token_id)
        if project_id is not None:
            query += " AND p.project_id = ?"
            params.append(project_id)
        query += " ORDER BY t.created_at DESC, t.id, p.id"
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(query, params)
            return [
                {**dict(row), "is_current": bool(row["is_current"])}
                async for row in cursor
            ]

    async def get_projects_by_token(self, token_id: int) -> List[Project]:
        """Get all projects for a token"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM projects WHERE token_id = ? ORDER BY created_at DESC",
                (token_id,),
            )
            rows = await cursor.fetchall()
            return [Project(**dict(row)) for row in rows]

    async def delete_project(self, project_id: str):
        """Delete project and any cached media/origin metadata tied to it."""
        async with self._connect(write=True) as db:
            await db.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
            for table in ("uploaded_image_cache", "video_media_origins", "media_origins"):
                try:
                    await db.execute(
                        f"DELETE FROM {table} WHERE project_id = ?",
                        (project_id,),
                    )
                except Exception:
                    pass
            await db.commit()
        _evict_uploaded_image_l1_cache(project_id=project_id)

    # Task operations
    async def create_task(self, task: Task) -> int:
        """Create a new task"""
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                """
                INSERT INTO tasks (task_id, token_id, model, prompt, status, progress, scene_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    task.task_id,
                    task.token_id,
                    task.model,
                    task.prompt,
                    task.status,
                    task.progress,
                    task.scene_id,
                ),
            )
            await db.commit()
            return cursor.lastrowid

    async def get_task(self, task_id: str) -> Optional[Task]:
        """Get task by ID"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            )
            row = await cursor.fetchone()
            if row:
                task_dict = dict(row)
                # Parse result_urls from JSON
                if task_dict.get("result_urls"):
                    task_dict["result_urls"] = json.loads(task_dict["result_urls"])
                return Task(**task_dict)
            return None

    async def update_task(self, task_id: str, **kwargs):
        """Update task"""
        async with self._connect(write=True) as db:
            updates = []
            params = []

            for key, value in kwargs.items():
                if value is not None:
                    # Convert list to JSON string for result_urls
                    if key == "result_urls" and isinstance(value, list):
                        value = json.dumps(value)
                    updates.append(f"{key} = ?")
                    params.append(value)

            if updates:
                params.append(task_id)
                query = f"UPDATE tasks SET {', '.join(updates)} WHERE task_id = ?"
                await db.execute(query, params)
                await db.commit()

    async def list_tasks(
        self,
        *,
        limit: int = 20,
        after: Optional[str] = None,
        order: str = "desc",
    ) -> List[Task]:
        """List tasks ordered by id (for /v1/videos listing)."""
        safe_limit = max(1, min(100, int(limit or 20)))
        direction = "ASC" if str(order or "").lower() == "asc" else "DESC"
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            where = ""
            params: List[Any] = []
            if after:
                cursor_id = await db.execute(
                    "SELECT id FROM tasks WHERE task_id = ?",
                    (str(after).strip(),),
                )
                after_row = await cursor_id.fetchone()
                if after_row is not None:
                    op = ">" if direction == "ASC" else "<"
                    where = f"WHERE id {op} ?"
                    params.append(int(after_row["id"]))
            params.append(safe_limit)
            cursor = await db.execute(
                f"SELECT * FROM tasks {where} ORDER BY id {direction} LIMIT ?",
                params,
            )
            rows = await cursor.fetchall()
            result: List[Task] = []
            for row in rows:
                d = dict(row)
                if d.get("result_urls"):
                    try:
                        d["result_urls"] = json.loads(d["result_urls"])
                    except Exception:
                        pass
                result.append(Task(**d))
            return result

    async def delete_task(self, task_id: str) -> bool:
        """Delete a task by task_id and return True if a row was removed."""
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                "DELETE FROM tasks WHERE task_id = ?", (task_id,)
            )
            await db.commit()
            return bool(cursor.rowcount)

    async def fail_orphaned_tasks(
        self,
        error_message: str = "Server restarted before video task completed",
    ) -> int:
        """Mark any queued/in_progress/processing tasks as failed on startup."""
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                """
                UPDATE tasks
                SET status = 'failed',
                    error_message = COALESCE(NULLIF(error_message, ''), ?),
                    completed_at = COALESCE(completed_at, ?)
                WHERE LOWER(COALESCE(status, '')) IN ('queued', 'in_progress', 'processing')
                """,
                (str(error_message or "Server restarted before task completed"), time.time()),
            )
            await db.commit()
            return int(cursor.rowcount or 0)

    async def fail_orphaned_request_logs(
        self,
        error_message: str = "Server restarted before request completed",
    ) -> int:
        """Mark any lingering HTTP 102 (processing) request_logs rows as 503 on startup."""
        msg = str(error_message or "Server restarted before request completed")
        async with self._connect(write=True) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, response_body, status_text
                FROM request_logs
                WHERE status_code = 102
                """
            )
            rows = await cursor.fetchall()
            if not rows:
                return 0
            for row in rows:
                payload: Dict[str, Any] = {}
                raw_body = row["response_body"]
                if isinstance(raw_body, str) and raw_body.strip():
                    try:
                        parsed = json.loads(raw_body)
                        if isinstance(parsed, dict):
                            payload = parsed
                    except Exception:
                        payload = {}
                prev_stage = str(
                    row["status_text"] or payload.get("status_text") or ""
                ).strip()
                if prev_stage:
                    payload["interrupted_stage"] = prev_stage
                payload["status"] = "failed"
                payload["status_text"] = "interrupted_by_restart"
                payload["error"] = msg
                await db.execute(
                    """
                    UPDATE request_logs
                    SET status_code = 503,
                        failure_category = COALESCE(NULLIF(failure_category, ''), 'server_restarted'),
                        status_text = 'interrupted_by_restart',
                        response_body = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = ? AND status_code = 102
                    """,
                    (json.dumps(payload, ensure_ascii=False), row["id"]),
                )
            await db.commit()
            return len(rows)

    # Persistent idempotency store operations
    @staticmethod
    def _deserialize_idempotency_row(row: Any) -> Optional[Dict[str, Any]]:
        if row is None:
            return None
        record = dict(row)
        raw_body = record.get("response_body")
        if isinstance(raw_body, str):
            try:
                record["response_body"] = json.loads(raw_body) if raw_body else {}
            except Exception:
                record["response_body"] = {}
        elif raw_body is None:
            record["response_body"] = {}
        return record

    async def get_idempotency_record(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Retrieve a non-expired idempotency record by composite cache_key."""
        cleaned = str(cache_key or "").strip()
        if not cleaned:
            return None
        now = time.time()
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT cache_key, scope, idem_key, request_hash, status_code, response_body, created_at, expires_at
                FROM idempotency_records
                WHERE cache_key = ? AND expires_at > ?
                """,
                (cleaned, now),
            )
            row = await cursor.fetchone()
            return self._deserialize_idempotency_row(row)

    async def get_idempotency_record_by_key(
        self, idem_key: str
    ) -> Optional[Dict[str, Any]]:
        """Retrieve the most recent non-expired idempotency record by raw idem_key."""
        cleaned = str(idem_key or "").strip()
        if not cleaned:
            return None
        now = time.time()
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT cache_key, scope, idem_key, request_hash, status_code, response_body, created_at, expires_at
                FROM idempotency_records
                WHERE idem_key = ? AND expires_at > ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (cleaned, now),
            )
            row = await cursor.fetchone()
            return self._deserialize_idempotency_row(row)

    async def upsert_idempotency_record(
        self,
        *,
        cache_key: str,
        scope: str,
        idem_key: str,
        request_hash: str,
        status_code: int,
        response_body: Any,
        ttl_seconds: float = 3600.0,
        max_entries: int = 2000,
    ) -> None:
        """Persist a completed idempotent response in SQLite and prune expired rows."""
        now = time.time()
        expires_at = now + max(1.0, float(ttl_seconds or 3600.0))
        serialized_body = (
            response_body
            if isinstance(response_body, str)
            else json.dumps(response_body, ensure_ascii=False, default=str)
        )
        async with self._connect(write=True) as db:
            await db.execute(
                "DELETE FROM idempotency_records WHERE expires_at <= ?",
                (now,),
            )
            await db.execute(
                """
                INSERT INTO idempotency_records (
                    cache_key, scope, idem_key, request_hash, status_code, response_body, created_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    request_hash = excluded.request_hash,
                    status_code = excluded.status_code,
                    response_body = excluded.response_body,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (
                    str(cache_key),
                    str(scope),
                    str(idem_key),
                    str(request_hash or ""),
                    int(status_code),
                    serialized_body,
                    now,
                    expires_at,
                ),
            )
            if max_entries > 0:
                cursor = await db.execute("SELECT COUNT(*) FROM idempotency_records")
                row = await cursor.fetchone()
                total = int(row[0]) if row else 0
                if total > max_entries:
                    overflow = total - max_entries
                    await db.execute(
                        """
                        DELETE FROM idempotency_records
                        WHERE cache_key IN (
                            SELECT cache_key FROM idempotency_records
                            ORDER BY created_at ASC
                            LIMIT ?
                        )
                        """,
                        (overflow,),
                    )
            await db.commit()

    async def prune_expired_idempotency_records(self) -> int:
        """Remove expired idempotency records from SQLite."""
        now = time.time()
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                "DELETE FROM idempotency_records WHERE expires_at <= ?",
                (now,),
            )
            await db.commit()
            return int(cursor.rowcount or 0)

    async def delete_video_media_origins(self, media_ids: List[str]) -> int:
        """Delete persisted origin entries for deleted Flow media IDs."""
        cleaned = [str(m or "").strip() for m in (media_ids or []) if str(m or "").strip()]
        if not cleaned:
            return 0
        placeholders = ",".join("?" for _ in cleaned)
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                f"DELETE FROM video_media_origins WHERE media_id IN ({placeholders})",
                cleaned,
            )
            await db.commit()
            return int(cursor.rowcount or 0)

    @staticmethod
    def _extract_request_id_from_payloads(
        request_body: Optional[str], response_body: Optional[str]
    ) -> str:
        """Extract a stable request/generation identifier from JSON payloads for indexed lookup."""
        for raw in (response_body, request_body):
            if not isinstance(raw, str) or not raw.strip():
                continue
            try:
                parsed = json.loads(raw)
            except Exception:
                continue
            if not isinstance(parsed, dict):
                continue
            for key in ("request_id", "id", "task_id", "generation_id"):
                val = parsed.get(key)
                if isinstance(val, str):
                    cleaned = val.strip()
                    if cleaned and len(cleaned) <= 128:
                        return cleaned
            perf = parsed.get("performance")
            if isinstance(perf, dict):
                for key in ("request_id", "id", "task_id", "generation_id"):
                    val = perf.get(key)
                    if isinstance(val, str):
                        cleaned = val.strip()
                        if cleaned and len(cleaned) <= 128:
                            return cleaned
        return ""

    async def get_request_log_by_request_id(
        self, request_id: str, *, fallback_scan_limit: int = 500
    ) -> Optional[Dict[str, Any]]:
        """Lookup a request_logs row matching an embedded request_id string."""
        cleaned = str(request_id or "").strip()
        if not cleaned:
            return None
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            # 1. Exact numeric primary key lookup
            if cleaned.isdigit():
                cursor = await db.execute(
                    "SELECT * FROM request_logs WHERE id = ?",
                    (int(cleaned),),
                )
                row = await cursor.fetchone()
                if row:
                    return dict(row)
            # 2. Indexed request_id column lookup (O(log N))
            try:
                cursor = await db.execute(
                    """
                    SELECT * FROM request_logs
                    WHERE request_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (cleaned,),
                )
                row = await cursor.fetchone()
                if row:
                    return dict(row)
            except Exception:
                pass
            # 3. Bounded legacy fallback scan for pre-migration rows without request_id populated
            scan_limit = max(1, int(fallback_scan_limit or 500))
            pattern = f'%"{cleaned}"%'
            cursor = await db.execute(
                """
                SELECT * FROM (
                    SELECT * FROM request_logs
                    ORDER BY id DESC
                    LIMIT ?
                ) AS recent_logs
                WHERE response_body LIKE ? OR request_body LIKE ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (scan_limit, pattern, pattern),
            )
            row = await cursor.fetchone()
            return dict(row) if row else None

    async def prune_old_records(
        self, retention_days: int = 30, max_request_logs: Optional[int] = None
    ) -> Dict[str, int]:
        """Prune old request_logs, tasks, quota_events, quota_usage_events, and expired
        idempotency_records / token_quota_cooldowns; cap request_logs rows; TRUNCATE WAL."""
        days = max(1, int(retention_days or 30))
        modifier = f"-{days} days"
        if max_request_logs is None:
            try:
                max_request_logs = int(os.environ.get("FLOW2API_MAX_REQUEST_LOGS", "50000"))
            except Exception:
                max_request_logs = 50000
        deleted = {
            "request_logs": 0,
            "tasks": 0,
            "quota_events": 0,
            "quota_usage_events": 0,
            "idempotency_records": 0,
            "token_quota_cooldowns": 0,
        }
        now = time.time()
        async with self._connect(write=True) as db:
            for table in ("request_logs", "tasks", "quota_events", "quota_usage_events"):
                try:
                    cur = await db.execute(
                        f"DELETE FROM {table} WHERE created_at < datetime('now', ?)",
                        (modifier,),
                    )
                    deleted[table] = int(cur.rowcount or 0)
                except Exception:
                    pass
            for table in ("idempotency_records", "token_quota_cooldowns"):
                try:
                    cur = await db.execute(
                        f"DELETE FROM {table} WHERE expires_at <= ?",
                        (now,),
                    )
                    deleted[table] = int(cur.rowcount or 0)
                except Exception:
                    pass
            if max_request_logs and max_request_logs > 0:
                try:
                    cur = await db.execute(
                        """
                        DELETE FROM request_logs
                        WHERE id NOT IN (
                            SELECT id FROM request_logs ORDER BY id DESC LIMIT ?
                        )
                        """,
                        (int(max_request_logs),),
                    )
                    deleted["request_logs"] += int(cur.rowcount or 0)
                except Exception:
                    pass
            await db.commit()
            try:
                await db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except Exception:
                pass
        return deleted

    # Video media origin persistence (keeps video_media_id -> (token_id, project_id) across restarts)
    async def upsert_video_media_origin(
        self,
        media_id: str,
        token_id: Optional[int],
        project_id: str,
        max_entries: int = 5000,
    ) -> None:
        """Persist origin (token_id, project_id) for a generated video media ID."""
        normalized_media_id = str(media_id or "").strip()
        normalized_project_id = str(project_id or "").strip()
        if not normalized_media_id or not normalized_project_id:
            return

        now = time.time()
        async with self._connect(write=True) as db:
            await db.execute(
                """
                INSERT INTO video_media_origins (media_id, token_id, project_id, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(media_id) DO UPDATE SET
                    token_id = excluded.token_id,
                    project_id = excluded.project_id,
                    updated_at = excluded.updated_at
                """,
                (normalized_media_id, token_id, normalized_project_id, now),
            )
            if max_entries and max_entries > 0:
                cursor = await db.execute("SELECT COUNT(*) FROM video_media_origins")
                row = await cursor.fetchone()
                total_rows = int(row[0]) if row else 0
                if total_rows > max_entries:
                    await db.execute(
                        """
                        DELETE FROM video_media_origins
                        WHERE media_id IN (
                            SELECT media_id
                            FROM video_media_origins
                            ORDER BY updated_at ASC, media_id ASC
                            LIMIT ?
                        )
                        """,
                        (total_rows - max_entries,),
                    )
            await db.commit()

    async def save_media_origin(
        self,
        media_id: str,
        token_id: int,
        project_id: Optional[str] = None,
        source: str = "unknown",
        max_rows: int = 20000,
    ) -> None:
        """Persist media_id -> (token_id, project_id) ownership for multi-account routing."""
        cleaned = str(media_id or "").strip()
        if not cleaned or token_id is None:
            return
        now = int(time.time())
        async with self._connect(write=True) as db:
            await db.execute(
                """
                INSERT INTO media_origins (media_id, token_id, project_id, source, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(media_id) DO UPDATE SET
                    token_id = excluded.token_id,
                    project_id = COALESCE(excluded.project_id, media_origins.project_id),
                    source = excluded.source,
                    created_at = excluded.created_at
                """,
                (
                    cleaned,
                    int(token_id),
                    str(project_id or "").strip() or None,
                    str(source or "unknown"),
                    now,
                ),
            )
            if max_rows > 0:
                cursor = await db.execute("SELECT COUNT(*) FROM media_origins")
                row = await cursor.fetchone()
                total = int(row[0]) if row else 0
                if total > max_rows:
                    excess = total - max_rows
                    await db.execute(
                        """
                        DELETE FROM media_origins
                        WHERE media_id IN (
                            SELECT media_id FROM media_origins
                            ORDER BY created_at ASC, media_id ASC
                            LIMIT ?
                        )
                        """,
                        (excess,),
                    )
            await db.commit()

    async def get_media_origin(self, media_id: str) -> Optional[dict]:
        """Look up owning token_id and project_id for a Flow media_id."""
        cleaned = str(media_id or "").strip()
        if not cleaned:
            return None
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT media_id, token_id, project_id, source, created_at "
                "FROM media_origins WHERE media_id = ?",
                (cleaned,),
            )
            row = await cursor.fetchone()
            if not row:
                return None
            return {
                "media_id": row[0],
                "token_id": int(row[1]),
                "project_id": row[2],
                "source": row[3],
                "created_at": int(row[4]),
            }

    async def get_video_media_origin(
        self, media_id: str
    ) -> Optional[Tuple[Optional[int], str]]:
        """Look up persisted (token_id, project_id) for a video media ID."""
        normalized_media_id = str(media_id or "").strip()
        if not normalized_media_id:
            return None

        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT token_id, project_id FROM video_media_origins WHERE media_id = ?",
                (normalized_media_id,),
            )
            row = await cursor.fetchone()
            if not row:
                return None
            project_id = str(row[1] or "").strip()
            if not project_id:
                return None
            token_id = int(row[0]) if row[0] is not None else None
            return (token_id, project_id)

    # Uploaded reference image cache (token_id, project_id, image_sha256) -> media_id
    async def get_uploaded_image_media_id(
        self,
        token_id: int,
        project_id: str,
        image_sha256: str,
        *,
        max_age_seconds: int = 86400,
    ) -> Optional[str]:
        """Look up cached media_id for (token_id, project_id, image_sha256) if unexpired."""
        if token_id is None:
            return None
        normalized_project_id = str(project_id or "").strip()
        normalized_sha256 = str(image_sha256 or "").strip().lower()
        if not normalized_project_id or not normalized_sha256:
            return None
        if max_age_seconds is not None and max_age_seconds <= 0:
            return None

        normalized_token_id = int(token_id)
        async with self._connect() as db:
            cursor = await db.execute(
                """
                SELECT media_id, updated_at
                FROM uploaded_image_cache
                WHERE token_id = ? AND project_id = ? AND image_sha256 = ?
                """,
                (normalized_token_id, normalized_project_id, normalized_sha256),
            )
            row = await cursor.fetchone()

        if not row:
            return None
        media_id = str(row[0] or "").strip()
        if not media_id:
            return None
        updated_at = float(row[1]) if row[1] is not None else 0.0
        now = time.time()
        if max_age_seconds is not None and (now - updated_at) > float(
            max_age_seconds
        ):
            return None
        # Throttled LRU touch (at most once per hour per entry) so hot reference
        # images stay fresh and avoid premature eviction under heavy traffic.
        # Performed outside the outer read context to prevent :memory: deadlocks
        # and read-pool / WAL lock inversion.
        if (now - updated_at) > 3600.0:
            try:
                async with self._connect(write=True) as wdb:
                    await wdb.execute(
                        """
                        UPDATE uploaded_image_cache
                        SET updated_at = ?
                        WHERE token_id = ? AND project_id = ? AND image_sha256 = ?
                        """,
                        (now, normalized_token_id, normalized_project_id, normalized_sha256),
                    )
                    await wdb.commit()
            except Exception:
                pass
        return media_id

    async def upsert_uploaded_image_media_id(
        self,
        token_id: int,
        project_id: str,
        image_sha256: str,
        media_id: str,
        *,
        max_entries: Optional[int] = None,
    ) -> None:
        """Persist (token_id, project_id, image_sha256) -> media_id and prune oldest rows."""
        if max_entries is None:
            try:
                max_entries = max(
                    1000,
                    int(os.environ.get("FLOW2API_UPLOAD_CACHE_MAX_ENTRIES", "20000") or 20000),
                )
            except Exception:
                max_entries = 20000
        if token_id is None:
            return
        normalized_project_id = str(project_id or "").strip()
        normalized_sha256 = str(image_sha256 or "").strip().lower()
        normalized_media_id = str(media_id or "").strip()
        if not normalized_project_id or not normalized_sha256 or not normalized_media_id:
            return

        normalized_token_id = int(token_id)
        now = time.time()
        async with self._connect(write=True) as db:
            await db.execute(
                """
                INSERT INTO uploaded_image_cache (
                    token_id, project_id, image_sha256, media_id, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(token_id, project_id, image_sha256) DO UPDATE SET
                    media_id = excluded.media_id,
                    updated_at = excluded.updated_at
                """,
                (
                    normalized_token_id,
                    normalized_project_id,
                    normalized_sha256,
                    normalized_media_id,
                    now,
                ),
            )
            if max_entries and max_entries > 0:
                cursor = await db.execute("SELECT COUNT(*) FROM uploaded_image_cache")
                row = await cursor.fetchone()
                total_rows = int(row[0]) if row else 0
                if total_rows > max_entries:
                    await db.execute(
                        """
                        DELETE FROM uploaded_image_cache
                        WHERE rowid IN (
                            SELECT rowid
                            FROM uploaded_image_cache
                            ORDER BY updated_at ASC, token_id ASC, project_id ASC, image_sha256 ASC
                            LIMIT ?
                        )
                        """,
                        (total_rows - max_entries,),
                    )
            await db.commit()

    async def delete_uploaded_image_media_ids(
        self,
        token_id: int,
        project_id: str,
        image_sha256s: Iterable[str],
    ) -> None:
        """Delete cached media_id entries for stale-cache invalidation."""
        if token_id is None:
            return
        normalized_project_id = str(project_id or "").strip()
        hashes = list(
            dict.fromkeys(
                str(item or "").strip().lower()
                for item in (image_sha256s or ())
                if str(item or "").strip()
            )
        )
        if not normalized_project_id or not hashes:
            return

        normalized_token_id = int(token_id)
        async with self._connect(write=True) as db:
            chunk_size = 500
            for offset in range(0, len(hashes), chunk_size):
                chunk = hashes[offset : offset + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                await db.execute(
                    f"""
                    DELETE FROM uploaded_image_cache
                    WHERE token_id = ? AND project_id = ? AND image_sha256 IN ({placeholders})
                    """,
                    (normalized_token_id, normalized_project_id, *chunk),
                )
            await db.commit()

    async def load_recent_uploaded_image_cache(
        self,
        *,
        max_age_seconds: Optional[int] = None,
        limit: int = 4000,
    ) -> List[tuple[int, str, str, str, float]]:
        """Load recent unexpired L2 upload cache entries ordered oldest-to-newest for L1 LRU hydration."""
        cap = max(1, min(int(limit or 4000), 20000))
        if max_age_seconds is not None and max_age_seconds <= 0:
            return []
        cutoff = (
            time.time() - float(max_age_seconds)
            if max_age_seconds is not None
            else 0.0
        )
        async with self._connect() as db:
            cursor = await db.execute(
                """
                SELECT token_id, project_id, image_sha256, media_id, updated_at
                FROM uploaded_image_cache
                WHERE updated_at >= ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (cutoff, cap),
            )
            rows = await cursor.fetchall()
        entries: List[tuple[int, str, str, str, float]] = []
        for row in reversed(rows):
            try:
                tid = int(row[0])
                pid = str(row[1] or "").strip()
                sha = str(row[2] or "").strip().lower()
                mid = str(row[3] or "").strip()
                ts = float(row[4]) if row[4] is not None else 0.0
                if pid and sha and mid:
                    entries.append((tid, pid, sha, mid, ts))
            except Exception:
                continue
        return entries

    async def find_uploaded_image_cache_affinity(
        self,
        image_sha256s: Iterable[str],
        *,
        token_id: Optional[int] = None,
        exclude_token_ids: Optional[Iterable[int]] = None,
        max_age_seconds: Optional[int] = None,
    ) -> tuple[Optional[int], Optional[str]]:
        """Indexed L2 lookup for the warmest (token_id, project_id) matching the given SHA-256 hashes."""
        hashes = list(
            dict.fromkeys(
                str(item or "").strip().lower()
                for item in (image_sha256s or ())
                if str(item or "").strip()
            )
        )
        if not hashes:
            return (None, None)
        if max_age_seconds is not None and max_age_seconds <= 0:
            return (None, None)
        cutoff = (
            time.time() - float(max_age_seconds)
            if max_age_seconds is not None
            else 0.0
        )
        excluded = {int(tid) for tid in (exclude_token_ids or ()) if tid is not None}
        placeholders = ",".join("?" for _ in hashes[:64])
        params: List[Any] = [*hashes[:64], cutoff]
        where_extra = ""
        if token_id is not None:
            where_extra = " AND token_id = ?"
            params.append(int(token_id))
        async with self._connect() as db:
            cursor = await db.execute(
                f"""
                SELECT token_id, project_id, image_sha256, updated_at
                FROM uploaded_image_cache
                WHERE image_sha256 IN ({placeholders}) AND updated_at >= ?{where_extra}
                """,
                tuple(params),
            )
            rows = await cursor.fetchall()
        if not rows:
            return (None, None)

        if token_id is not None:
            by_project: Dict[str, tuple[set[str], float]] = {}
            for row in rows:
                pid = str(row[1] or "").strip()
                sha = str(row[2] or "").strip().lower()
                ts = float(row[3]) if row[3] is not None else 0.0
                if not pid or not sha:
                    continue
                entry = by_project.get(pid)
                if entry is None:
                    by_project[pid] = ({sha}, ts)
                else:
                    entry[0].add(sha)
                    if ts > entry[1]:
                        by_project[pid] = (entry[0], ts)
            if not by_project:
                return (int(token_id), None)
            best_pid = max(
                by_project.items(),
                key=lambda kv: (len(kv[1][0]), kv[1][1]),
            )[0]
            return (int(token_id), best_pid)

        by_token_project: Dict[tuple[int, str], tuple[set[str], float]] = {}
        for row in rows:
            tid = int(row[0])
            if tid in excluded:
                continue
            pid = str(row[1] or "").strip()
            sha = str(row[2] or "").strip().lower()
            ts = float(row[3]) if row[3] is not None else 0.0
            if not pid or not sha:
                continue
            key = (tid, pid)
            entry = by_token_project.get(key)
            if entry is None:
                by_token_project[key] = ({sha}, ts)
            else:
                entry[0].add(sha)
                if ts > entry[1]:
                    by_token_project[key] = (entry[0], ts)
        if not by_token_project:
            return (None, None)
        best_key = max(
            by_token_project.items(),
            key=lambda kv: (len(kv[1][0]), kv[1][1], -kv[0][0]),
        )[0]
        return best_key

    # Persisted quota cooldown & telemetry operations
    async def upsert_token_quota_cooldown(
        self,
        token_id: int,
        scope_key: str,
        expires_at: float,
        credits: Optional[int] = None,
        *,
        preserve_active: bool = False,
    ) -> None:
        now = time.time()
        async with self._connect(write=True) as db:
            if preserve_active:
                await db.execute(
                    """
                    INSERT INTO token_quota_cooldowns (token_id, scope_key, expires_at, credits, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(token_id, scope_key) DO UPDATE SET
                        expires_at = CASE
                            WHEN token_quota_cooldowns.expires_at <= ? THEN excluded.expires_at
                            WHEN excluded.expires_at < token_quota_cooldowns.expires_at THEN excluded.expires_at
                            ELSE token_quota_cooldowns.expires_at
                        END,
                        credits = COALESCE(excluded.credits, token_quota_cooldowns.credits),
                        updated_at = excluded.updated_at
                    """,
                    (int(token_id), str(scope_key), float(expires_at), credits, now, now),
                )
            else:
                await db.execute(
                    """
                    INSERT INTO token_quota_cooldowns (token_id, scope_key, expires_at, credits, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(token_id, scope_key) DO UPDATE SET
                        expires_at = excluded.expires_at,
                        credits = excluded.credits,
                        updated_at = excluded.updated_at
                    """,
                    (int(token_id), str(scope_key), float(expires_at), credits, now),
                )
            await db.commit()

    async def delete_token_quota_cooldown(
        self,
        token_id: int,
        scope_key: Optional[str] = None,
        scope_prefix: Optional[str] = None,
    ) -> None:
        async with self._connect(write=True) as db:
            if scope_key is not None:
                await db.execute(
                    "DELETE FROM token_quota_cooldowns WHERE token_id = ? AND scope_key = ?",
                    (int(token_id), str(scope_key)),
                )
            elif scope_prefix is not None:
                await db.execute(
                    "DELETE FROM token_quota_cooldowns WHERE token_id = ? AND (scope_key = ? OR scope_key LIKE ?)",
                    (int(token_id), str(scope_prefix), f"{scope_prefix}:%"),
                )
            else:
                await db.execute(
                    "DELETE FROM token_quota_cooldowns WHERE token_id = ?",
                    (int(token_id),),
                )
            await db.commit()

    async def get_active_token_quota_cooldowns(self) -> List[Dict[str, Any]]:
        now = time.time()
        async with self._connect(write=True) as db:
            await db.execute(
                "DELETE FROM token_quota_cooldowns WHERE expires_at <= ?", (now,)
            )
            await db.commit()
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT token_id, scope_key, expires_at, credits, updated_at
                FROM token_quota_cooldowns
                WHERE expires_at > ?
                ORDER BY token_id, scope_key
                """,
                (now,),
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    @staticmethod
    def _utc_now_str(dt: Optional[datetime] = None) -> str:
        target = dt or datetime.now(timezone.utc)
        if target.tzinfo is not None:
            target = target.astimezone(timezone.utc)
        return target.strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _window_bounds(ref_utc: datetime) -> tuple[str, str, str, str]:
        one_hour_ago = (ref_utc - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
        day_ago = (ref_utc - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
        utc_day_start = ref_utc.strftime("%Y-%m-%d 00:00:00")
        kst_tz = timezone(timedelta(hours=9))
        kst_day_start_utc = (
            ref_utc.astimezone(kst_tz)
            .replace(hour=0, minute=0, second=0, microsecond=0)
            .astimezone(timezone.utc)
            .strftime("%Y-%m-%d %H:%M:%S")
        )
        return one_hour_ago, day_ago, utc_day_start, kst_day_start_utc

    async def record_quota_usage_event(
        self,
        token_id: int,
        scope: str,
        model: str,
        *,
        created_at: Optional[str] = None,
        image_type: Optional[str] = None,
        resolution: Optional[str] = None,
    ) -> None:
        model_str = str(model or "unknown").strip() or "unknown"
        family = normalize_quota_model_family(model_str) or model_str
        meta = classify_request_media_type(
            "generate_video"
            if scope == "video"
            else ("generate_audio" if scope == "audio" else "generate_image"),
            model_str,
        )
        eff_image_type = str(image_type or meta.get("image_type") or "").strip()
        eff_resolution = str(
            resolution or meta.get("resolution") or extract_model_resolution(model_str) or ""
        ).strip()
        ts = created_at or self._utc_now_str()
        prune_before = (datetime.now(timezone.utc) - timedelta(days=30)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        async with self._connect(write=True) as db:
            await db.execute(
                """
                INSERT INTO quota_usage_events (
                    created_at, token_id, scope, model, model_family, image_type, resolution
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, int(token_id), str(scope), model_str, family, eff_image_type, eff_resolution),
            )
            if (int(time.time()) % 97) == 0:
                await db.execute(
                    "DELETE FROM quota_usage_events WHERE created_at < ?",
                    (prune_before,),
                )
            await db.commit()

    @staticmethod
    def _parse_utc_ts(ts_str: Any) -> Optional[float]:
        if not ts_str:
            return None
        try:
            dt = datetime.strptime(
                str(ts_str)[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception:
            return None

    async def get_chaining_window_for_token(
        self,
        token_id: int,
        scope: str,
        model_or_family: str,
        *,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute active Google Flow first-gen-anchored 24h chaining window for one (token, family)."""
        family = normalize_quota_model_family(model_or_family) or str(model_or_family or "")
        ref_now = float(time.time() if now_ts is None else now_ts)
        lookback_str = datetime.fromtimestamp(
            ref_now - 72 * 3600, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S")
        async with self._connect() as db:
            cur = await db.execute(
                """
                SELECT created_at
                FROM quota_usage_events
                WHERE token_id = ? AND scope = ? AND model_family = ? AND created_at >= ?
                ORDER BY created_at ASC, id ASC
                """,
                (int(token_id), str(scope), family, lookback_str),
            )
            rows = await cur.fetchall()
        timestamps = [
            parsed
            for (raw_ts,) in rows
            if (parsed := self._parse_utc_ts(raw_ts)) is not None
        ]
        return compute_chaining_24h_window(timestamps, now_ts=ref_now)

    async def get_rolling_quota_predictor_for_token(
        self,
        token_id: int,
        scope: str,
        model_or_family: str,
        *,
        ceiling: Optional[int] = None,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute weighted rolling-24h quota predictor for one (token, family)."""
        family = normalize_quota_model_family(model_or_family) or str(model_or_family or "")
        ref_now = float(time.time() if now_ts is None else now_ts)
        lookback_str = datetime.fromtimestamp(
            ref_now - 86400, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S")
        async with self._connect() as db:
            cur = await db.execute(
                """
                SELECT created_at, model, resolution
                FROM quota_usage_events
                WHERE token_id = ? AND scope = ? AND model_family = ? AND created_at >= ?
                ORDER BY created_at ASC, id ASC
                """,
                (int(token_id), str(scope), family, lookback_str),
            )
            rows = await cur.fetchall()
        weighted_events: List[tuple[float, int]] = []
        for raw_ts, raw_model, raw_res in rows:
            parsed = self._parse_utc_ts(raw_ts)
            if parsed is None:
                continue
            weight = get_quota_unit_weight(family, raw_res, model=raw_model)
            weighted_events.append((parsed, weight))
        return compute_rolling_24h_quota_predictor(
            weighted_events, ceiling=ceiling, now_ts=ref_now
        )

    async def get_active_window_usage_events(
        self,
    ) -> Dict[tuple[int, str], List[tuple[float, int]]]:
        """Return {(token_id, 'scope:family'): [(unix_ts, weight), ...]} for the rolling 24h window."""
        now_ts = time.time()
        lookback_str = datetime.fromtimestamp(
            now_ts - 86400, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S")
        async with self._connect() as db:
            cur = await db.execute(
                """
                SELECT token_id, scope, model_family, model, resolution, created_at
                FROM quota_usage_events
                WHERE created_at >= ?
                ORDER BY created_at ASC
                """,
                (lookback_str,),
            )
            rows = await cur.fetchall()
        result: Dict[tuple[int, str], List[tuple[float, int]]] = {}
        for tid, scope, fam, raw_model, raw_res, raw_ts in rows:
            parsed = self._parse_utc_ts(raw_ts)
            if parsed is None or parsed < now_ts - 86400:
                continue
            key = (int(tid), f"{scope}:{fam}")
            weight = get_quota_unit_weight(fam, raw_res, model=raw_model)
            result.setdefault(key, []).append((parsed, weight))
        return result

    async def get_active_window_usage_map(self) -> Dict[tuple[int, str], int]:
        """Return {(token_id, 'scope:family'): weighted_rolling_24h_units} for load-balancer initialization."""
        now_ts = time.time()
        lookback_str = datetime.fromtimestamp(
            now_ts - 86400, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S")
        async with self._connect() as db:
            cur = await db.execute(
                """
                SELECT token_id, scope, model_family, model, resolution
                FROM quota_usage_events
                WHERE created_at >= ?
                """,
                (lookback_str,),
            )
            rows = await cur.fetchall()
        result: Dict[tuple[int, str], int] = {}
        for tid, scope, fam, raw_model, raw_res in rows:
            key = (int(tid), f"{scope}:{fam}")
            weight = get_quota_unit_weight(fam, raw_res, model=raw_model)
            result[key] = result.get(key, 0) + weight
        return result

    async def record_quota_event(
        self,
        token_id: int,
        scope: str,
        model: str,
        event_type: str,
        *,
        credits: Optional[int] = None,
        detail: str = "",
        created_at: Optional[str] = None,
    ) -> Dict[str, int]:
        model_str = str(model or "unknown").strip() or "unknown"
        family = normalize_quota_model_family(model_str) or model_str
        ref_dt = datetime.now(timezone.utc)
        if created_at:
            try:
                ref_dt = datetime.strptime(created_at[:19], "%Y-%m-%d %H:%M:%S").replace(
                    tzinfo=timezone.utc
                )
            except Exception:
                ref_dt = datetime.now(timezone.utc)
        ts = created_at or self._utc_now_str(ref_dt)
        one_h, one_d, utc_start, kst_start = self._window_bounds(ref_dt)
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN created_at >= ? AND created_at <= ? THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN created_at >= ? AND created_at <= ? THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN created_at >= ? AND created_at <= ? THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN created_at >= ? AND created_at <= ? THEN 1 ELSE 0 END), 0)
                FROM quota_usage_events
                WHERE token_id = ? AND model_family = ?
                """,
                (
                    one_h,
                    ts,
                    one_d,
                    ts,
                    utc_start,
                    ts,
                    kst_start,
                    ts,
                    int(token_id),
                    family,
                ),
            )
            row = await cursor.fetchone()
            r1h, r24h, utc_day, kst_day = (
                int(row[0] or 0),
                int(row[1] or 0),
                int(row[2] or 0),
                int(row[3] or 0),
            )
            await db.execute(
                """
                INSERT INTO quota_events (
                    created_at, token_id, scope, model, model_family, event_type,
                    rolling_1h, rolling_24h, utc_day, kst_day, credits, detail
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    int(token_id),
                    str(scope),
                    model_str,
                    family,
                    str(event_type),
                    r1h,
                    r24h,
                    utc_day,
                    kst_day,
                    credits,
                    str(detail or "")[:300],
                ),
            )
            await db.commit()
        return {
            "rolling_1h": r1h,
            "rolling_24h": r24h,
            "utc_day": utc_day,
            "kst_day": kst_day,
        }

    async def backfill_quota_telemetry_from_request_logs(self) -> int:
        """One-time idempotent backfill of quota_usage_events and quota_events from request_logs."""
        async with self._connect(write=True) as db:
            cur = await db.execute("SELECT COUNT(*) FROM quota_usage_events")
            existing = int((await cur.fetchone())[0] or 0)
            if existing > 0:
                return 0

            cur = await db.execute(
                """
                SELECT created_at, token_id, operation, status_code, request_body, response_body
                FROM request_logs
                WHERE operation IN ('generate_image', 'generate_video', 'edit_video', 'extend_video')
                ORDER BY id ASC
                """
            )
            rows = await cur.fetchall()
            if not rows:
                return 0

            usage_batch = []
            quota_candidates = []
            for ts, tid, op, code, req_body, resp_body in rows:
                if not ts:
                    continue
                ts_norm = str(ts)[:19].replace("T", " ")
                scope = "image" if op == "generate_image" else "video"
                model = "unknown"
                if req_body:
                    try:
                        parsed = json.loads(req_body)
                        if isinstance(parsed, dict) and parsed.get("model"):
                            model = str(parsed["model"])
                    except Exception:
                        pass
                family = normalize_quota_model_family(model) or model
                if code == 200 and tid is not None:
                    usage_batch.append((ts_norm, int(tid), scope, model, family))
                elif resp_body:
                    resp_s = str(resp_body)
                    if "PER_MODEL_DAILY_QUOTA_REACHED" in resp_s or "DAILY_QUOTA_REACHED" in resp_s:
                        mentioned = [
                            int(m)
                            for m in re.findall(
                                r"#(\d+)\s*(?:每日模型限额|일일 모델 한도|daily model quota)",
                                resp_s,
                            )
                        ]
                        if not mentioned and tid is not None:
                            mentioned = [int(tid)]
                        for m_tid in dict.fromkeys(mentioned):
                            quota_candidates.append(
                                (ts_norm, m_tid, scope, model, family, "per_model_daily_quota", resp_s[:240])
                            )

            if usage_batch:
                await db.executemany(
                    """
                    INSERT INTO quota_usage_events (created_at, token_id, scope, model, model_family)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    usage_batch,
                )

            last_seen: Dict[tuple[int, str], datetime] = {}
            for ts_norm, m_tid, scope, model, family, ev_type, detail in quota_candidates:
                try:
                    dt = datetime.strptime(ts_norm, "%Y-%m-%d %H:%M:%S").replace(
                        tzinfo=timezone.utc
                    )
                except Exception:
                    continue
                prev = last_seen.get((m_tid, family))
                if prev is not None and (dt - prev).total_seconds() < 600:
                    continue
                last_seen[(m_tid, family)] = dt
                one_h, one_d, utc_start, kst_start = self._window_bounds(dt)
                c = await db.execute(
                    """
                    SELECT
                        COALESCE(SUM(CASE WHEN created_at >= ? AND created_at <= ? THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN created_at >= ? AND created_at <= ? THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN created_at >= ? AND created_at <= ? THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN created_at >= ? AND created_at <= ? THEN 1 ELSE 0 END), 0)
                    FROM quota_usage_events
                    WHERE token_id = ? AND model_family = ?
                    """,
                    (one_h, ts_norm, one_d, ts_norm, utc_start, ts_norm, kst_start, ts_norm, m_tid, family),
                )
                r1h, r24h, uday, kday = [int(x or 0) for x in (await c.fetchone())]
                await db.execute(
                    """
                    INSERT INTO quota_events (
                        created_at, token_id, scope, model, model_family, event_type,
                        rolling_1h, rolling_24h, utc_day, kst_day, credits, detail
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (ts_norm, m_tid, scope, model, family, ev_type, r1h, r24h, uday, kday, detail),
                )
            await db.commit()
            return len(usage_batch)

    async def get_quota_telemetry_summary(
        self,
        active_cooldowns: Optional[List[Dict[str, Any]]] = None,
        token_runtime_health: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Compute per-account/per-model rolling usage, chaining 24h windows, observed ceilings, and active cooldowns."""
        now_utc = datetime.now(timezone.utc)
        now_ts = now_utc.timestamp()
        now_str = self._utc_now_str(now_utc)
        one_h, one_d, utc_start, kst_start = self._window_bounds(now_utc)
        lookback_8d = (now_utc - timedelta(days=8)).strftime("%Y-%m-%d %H:%M:%S")
        seven_d = (now_utc - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")

        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            tok_rows = await (
                await db.execute(
                    "SELECT id, email, user_paygate_tier, credits, is_active FROM tokens ORDER BY id"
                )
            ).fetchall()
            tokens_by_id = {int(r["id"]): dict(r) for r in tok_rows}

            usage_rows = await (
                await db.execute(
                    """
                    SELECT
                        token_id,
                        scope,
                        model_family,
                        COALESCE(SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END), 0) AS last_1h_ok,
                        COALESCE(SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END), 0) AS last_24h_ok,
                        COALESCE(SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END), 0) AS today_utc_ok,
                        COALESCE(SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END), 0) AS today_kst_ok,
                        COUNT(*) AS total_7d_ok
                    FROM quota_usage_events
                    WHERE created_at >= ?
                    GROUP BY token_id, scope, model_family
                    """,
                    (one_h, one_d, utc_start, kst_start, seven_d),
                )
            ).fetchall()

            window_raw_rows = await (
                await db.execute(
                    """
                    SELECT token_id, scope, model_family, model, image_type, resolution, created_at
                    FROM quota_usage_events
                    WHERE created_at >= ?
                    ORDER BY created_at ASC, id ASC
                    """,
                    (lookback_8d,),
                )
            ).fetchall()

            ev_rows = await (
                await db.execute(
                    """
                    SELECT token_id, scope, model_family, event_type, rolling_24h, kst_day, created_at
                    FROM quota_events
                    WHERE created_at >= ?
                    ORDER BY id DESC
                    """,
                    (seven_d,),
                )
            ).fetchall()

            recent_rows = await (
                await db.execute(
                    """
                    SELECT id, created_at, token_id, scope, model, model_family, event_type,
                           rolling_1h, rolling_24h, utc_day, kst_day, credits, detail
                    FROM quota_events
                    ORDER BY id DESC
                    LIMIT 30
                    """
                )
            ).fetchall()

        weighted_events_by_key: Dict[tuple[int, str, str], List[tuple[float, int]]] = {}
        image_types_24h_by_key: Dict[tuple[int, str, str], Dict[str, int]] = {}
        for wr in window_raw_rows:
            k = (int(wr["token_id"]), str(wr["scope"]), str(wr["model_family"]))
            ts_val = self._parse_utc_ts(wr["created_at"])
            raw_model = str(wr["model"] or "")
            raw_res = str(wr["resolution"] or "").strip()
            if ts_val is not None:
                weight = get_quota_unit_weight(k[2], raw_res, model=raw_model)
                weighted_events_by_key.setdefault(k, []).append((ts_val, weight))
            if str(wr["created_at"] or "") >= one_d:
                img_t = str(wr["image_type"] or "").strip()
                if not img_t:
                    img_t = classify_request_media_type(
                        "generate_video" if k[1] == "video" else "generate_image",
                        raw_model,
                    ).get("image_type") or k[2]
                counts_map = image_types_24h_by_key.setdefault(k, {})
                counts_map[img_t] = counts_map.get(img_t, 0) + 1

        cooldown_by_key: Dict[tuple[int, str], Dict[str, Any]] = {}
        for cd in active_cooldowns or ():
            tid = int(cd["token_id"])
            skey = str(cd["scope_key"])
            cooldown_by_key[(tid, skey)] = cd

        buckets: Dict[tuple[int, str, str], Dict[str, Any]] = {}
        for r in usage_rows:
            tid = int(r["token_id"])
            scope = str(r["scope"])
            fam = str(r["model_family"])
            tok = tokens_by_id.get(tid, {})
            buckets[(tid, scope, fam)] = {
                "token_id": tid,
                "email": tok.get("email") or f"#{tid}",
                "tier": tok.get("user_paygate_tier") or "PAYGATE_TIER_NOT_PAID",
                "credits": int(tok.get("credits") or 0),
                "is_active": bool(tok.get("is_active", True)),
                "scope": scope,
                "model_family": fam,
                "last_1h_ok": int(r["last_1h_ok"] or 0),
                "last_24h_ok": int(r["last_24h_ok"] or 0),
                "today_utc_ok": int(r["today_utc_ok"] or 0),
                "today_kst_ok": int(r["today_kst_ok"] or 0),
                "total_7d_ok": int(r["total_7d_ok"] or 0),
                "quota_hits_7d": 0,
                "soft_throttle_hits_7d": 0,
                "risk_hits_7d": 0,
                "recoveries_7d": 0,
                "ceiling_samples_24h": [],
                "last_quota_hit_at": None,
            }

        for r in ev_rows:
            tid = int(r["token_id"])
            scope = str(r["scope"])
            fam = str(r["model_family"])
            ev_type = str(r["event_type"])
            key = (tid, scope, fam)
            if key not in buckets:
                tok = tokens_by_id.get(tid, {})
                buckets[key] = {
                    "token_id": tid,
                    "email": tok.get("email") or f"#{tid}",
                    "tier": tok.get("user_paygate_tier") or "PAYGATE_TIER_NOT_PAID",
                    "credits": int(tok.get("credits") or 0),
                    "is_active": bool(tok.get("is_active", True)),
                    "scope": scope,
                    "model_family": fam,
                    "last_1h_ok": 0,
                    "last_24h_ok": 0,
                    "today_utc_ok": 0,
                    "today_kst_ok": 0,
                    "total_7d_ok": 0,
                    "quota_hits_7d": 0,
                    "soft_throttle_hits_7d": 0,
                    "risk_hits_7d": 0,
                    "recoveries_7d": 0,
                    "ceiling_samples_24h": [],
                    "last_quota_hit_at": None,
                }
            b = buckets[key]
            if ev_type in ("per_model_daily_quota", "daily_quota", "user_quota"):
                b["quota_hits_7d"] += 1
                if b["last_quota_hit_at"] is None:
                    b["last_quota_hit_at"] = r["created_at"]
                raw_24h_sample = int(r["rolling_24h"] or 0)
                ev_ts = self._parse_utc_ts(r["created_at"])
                b["ceiling_samples_24h"].append((ev_ts, raw_24h_sample))
            elif ev_type == "soft_throttle":
                b["soft_throttle_hits_7d"] += 1
            elif ev_type == "risk_cooldown":
                b["risk_hits_7d"] += 1
            elif ev_type == "recovered":
                b["recoveries_7d"] += 1

        for (tid, skey), cd in cooldown_by_key.items():
            if ":" in skey:
                scope, fam = skey.split(":", 1)
                key = (tid, scope, fam)
                if key not in buckets:
                    tok = tokens_by_id.get(tid, {})
                    buckets[key] = {
                        "token_id": tid,
                        "email": tok.get("email") or f"#{tid}",
                        "tier": tok.get("user_paygate_tier") or "PAYGATE_TIER_NOT_PAID",
                        "credits": int(tok.get("credits") or 0),
                        "is_active": bool(tok.get("is_active", True)),
                        "scope": scope,
                        "model_family": fam,
                        "last_1h_ok": 0,
                        "last_24h_ok": 0,
                        "today_utc_ok": 0,
                        "today_kst_ok": 0,
                        "total_7d_ok": 0,
                        "quota_hits_7d": 0,
                        "soft_throttle_hits_7d": 0,
                        "risk_hits_7d": 0,
                        "recoveries_7d": 0,
                        "ceiling_samples_24h": [],
                        "last_quota_hit_at": None,
                    }

        per_account_models = []
        for (tid, scope, fam), b in sorted(
            buckets.items(),
            key=lambda item: (-item[1]["last_24h_ok"], item[0][2], item[0][0]),
        ):
            raw_hit_records = b.pop("ceiling_samples_24h")
            weighted_series = weighted_events_by_key.get((tid, scope, fam), ())
            weighted_family = is_weighted_quota_family(fam)
            official_cap = get_official_daily_cap(fam, b["tier"])

            # Compute resolution-weighted 24h ceiling samples at each historical quota hit
            computed_samples: List[int] = []
            for ev_ts, fallback_raw in raw_hit_records:
                sample_val = fallback_raw
                if weighted_family and ev_ts is not None and weighted_series:
                    w_sum = sum(
                        w
                        for ts_val, w in weighted_series
                        if (ev_ts - 86400.0) <= ts_val <= (ev_ts + 60.0)
                    )
                    if w_sum > 0:
                        sample_val = w_sum
                if sample_val > 0:
                    computed_samples.append(int(sample_val))

            # Filter out obvious partial-history outliers (< 55% of official cap) when full-window hits exist
            if official_cap and official_cap > 0 and computed_samples:
                full_window_samples = [
                    s for s in computed_samples if s >= int(official_cap * 0.55)
                ]
                if full_window_samples:
                    computed_samples = full_window_samples

            samples = sorted(computed_samples)
            observed_ceiling = None
            if samples:
                mid = len(samples) // 2
                median = (
                    samples[mid]
                    if len(samples) % 2 == 1
                    else int(round((samples[mid - 1] + samples[mid]) / 2))
                )
                observed_ceiling = {
                    "min": samples[0],
                    "median": median,
                    "max": samples[-1],
                    "samples": len(samples),
                    "weighted": weighted_family,
                }

            effective_ceiling = (
                observed_ceiling["median"]
                if (
                    observed_ceiling
                    and (
                        not official_cap
                        or observed_ceiling["median"] >= int(official_cap * 0.55)
                    )
                )
                else (
                    official_cap
                    if official_cap
                    else (observed_ceiling["median"] if observed_ceiling else None)
                )
            )

            cd = cooldown_by_key.get((tid, f"{scope}:{fam}")) or cooldown_by_key.get(
                (tid, scope)
            )
            active_quota_cd_sec = (
                int(cd.get("remaining_seconds") or 0)
                if (cd and cd.get("is_quota"))
                else 0
            )

            pred = compute_rolling_24h_quota_predictor(
                weighted_series,
                ceiling=effective_ceiling,
                now_ts=now_ts,
                cooldown_remaining_seconds=active_quota_cd_sec,
            )

            b["window_active"] = bool(pred["active"])
            b["window_used"] = int(pred["window_used_units"])
            b["window_used_raw"] = int(pred["window_used_raw"])
            b["window_weighted"] = weighted_family
            b["window_start_at"] = (
                datetime.fromtimestamp(pred["window_start_ts"], tz=timezone.utc).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                if pred["window_start_ts"] is not None
                else None
            )
            b["window_reset_at"] = (
                datetime.fromtimestamp(pred["window_reset_ts"], tz=timezone.utc).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                if pred["window_reset_ts"] is not None
                else None
            )
            b["window_reset_in_seconds"] = int(pred["full_reset_seconds"])
            b["oldest_ageout_seconds"] = int(pred["oldest_ageout_seconds"])
            b["next_slot_in_seconds"] = int(pred["next_slot_in_seconds"])
            b["predicted_recovery_in_seconds"] = int(pred["predicted_recovery_in_seconds"])
            b["remaining_units"] = pred["remaining_units"]
            b["official_daily_cap"] = official_cap
            b["effective_ceiling"] = effective_ceiling
            b["utilization_pct"] = pred["utilization_pct"]
            b["image_types_24h"] = image_types_24h_by_key.get((tid, scope, fam), {})

            runtime_h = (token_runtime_health or {}).get(tid) or {}
            b["health_score"] = runtime_h.get("health_score", 1.0)
            b["pacing_gear"] = runtime_h.get("pacing_gear", 0)
            b["pacing_gap_ms"] = runtime_h.get("pacing_gap_ms", 400)
            b["is_warm"] = runtime_h.get("is_warm", True)

            b["observed_24h_ceiling"] = observed_ceiling
            b["cooldown"] = (
                {
                    "active": True,
                    "scope_key": cd["scope_key"],
                    "type": (
                        "quota"
                        if cd.get("is_quota")
                        else ("soft_throttle" if cd.get("is_soft_throttle") else "risk")
                    ),
                    "remaining_seconds": int(cd.get("remaining_seconds") or 0),
                    "next_probe_seconds": int(cd.get("next_probe_seconds") or 0),
                    "risk_streak": int(cd.get("risk_streak") or 0),
                }
                if cd
                else {"active": False}
            )
            per_account_models.append(b)

        recent_events = []
        for r in recent_rows:
            item = dict(r)
            tok = tokens_by_id.get(int(item["token_id"]), {})
            item["email"] = tok.get("email") or f"#{item['token_id']}"
            recent_events.append(item)

        return {
            "generated_at": now_str,
            "per_account_models": per_account_models,
            "active_cooldowns": list(active_cooldowns or ()),
            "recent_events": recent_events,
        }

    # Token stats operations (kept for compatibility, now delegates to specific methods)
    async def increment_token_stats(self, token_id: int, stat_type: str):
        """Increment token statistics (delegates to specific methods)"""
        if stat_type == "image":
            await self.increment_image_count(token_id)
        elif stat_type == "video":
            await self.increment_video_count(token_id)
        elif stat_type == "error":
            await self.increment_error_count(token_id)

    async def get_token_stats(self, token_id: int) -> Optional[TokenStats]:
        """Get token statistics"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM token_stats WHERE token_id = ?", (token_id,)
            )
            row = await cursor.fetchone()
            if row:
                return TokenStats(**dict(row))
            return None

    async def increment_image_count(self, token_id: int):
        """Increment image generation count with daily reset"""
        async with self._connect(write=True) as db:
            today = self._current_stats_date()
            # Get current stats
            cursor = await db.execute(
                "SELECT today_date FROM token_stats WHERE token_id = ?", (token_id,)
            )
            row = await cursor.fetchone()

            # If date changed, reset all daily counters before recording today's image usage.
            if row and row[0] != today:
                await db.execute(
                    """
                    UPDATE token_stats
                    SET image_count = image_count + 1,
                        today_image_count = 1,
                        today_video_count = 0,
                        today_error_count = 0,
                        today_date = ?
                    WHERE token_id = ?
                """,
                    (today, token_id),
                )
            else:
                # Same day, just increment both
                await db.execute(
                    """
                    UPDATE token_stats
                    SET image_count = image_count + 1,
                        today_image_count = today_image_count + 1,
                        today_date = ?
                    WHERE token_id = ?
                """,
                    (today, token_id),
                )
            await db.commit()

    async def increment_video_count(self, token_id: int):
        """Increment video generation count with daily reset"""
        async with self._connect(write=True) as db:
            today = self._current_stats_date()
            # Get current stats
            cursor = await db.execute(
                "SELECT today_date FROM token_stats WHERE token_id = ?", (token_id,)
            )
            row = await cursor.fetchone()

            # If date changed, reset all daily counters before recording today's video usage.
            if row and row[0] != today:
                await db.execute(
                    """
                    UPDATE token_stats
                    SET video_count = video_count + 1,
                        today_image_count = 0,
                        today_video_count = 1,
                        today_error_count = 0,
                        today_date = ?
                    WHERE token_id = ?
                """,
                    (today, token_id),
                )
            else:
                # Same day, just increment both
                await db.execute(
                    """
                    UPDATE token_stats
                    SET video_count = video_count + 1,
                        today_video_count = today_video_count + 1,
                        today_date = ?
                    WHERE token_id = ?
                """,
                    (today, token_id),
                )
            await db.commit()

    async def increment_error_count(self, token_id: int):
        """Increment error count with daily reset

        Updates two counters:
        - error_count: Historical total errors (never reset)
        - consecutive_error_count: Consecutive errors (reset on success/enable)
        - today_error_count: Today's errors (reset on date change)
        """
        async with self._connect(write=True) as db:
            today = self._current_stats_date()
            # Get current stats
            cursor = await db.execute(
                "SELECT today_date FROM token_stats WHERE token_id = ?", (token_id,)
            )
            row = await cursor.fetchone()

            # If date changed, reset all daily counters before recording today's error.
            if row and row[0] != today:
                await db.execute(
                    """
                    UPDATE token_stats
                    SET error_count = error_count + 1,
                        consecutive_error_count = consecutive_error_count + 1,
                        today_image_count = 0,
                        today_video_count = 0,
                        today_error_count = 1,
                        today_date = ?,
                        last_error_at = CURRENT_TIMESTAMP
                    WHERE token_id = ?
                """,
                    (today, token_id),
                )
            else:
                # Same day, just increment all counters
                await db.execute(
                    """
                    UPDATE token_stats
                    SET error_count = error_count + 1,
                        consecutive_error_count = consecutive_error_count + 1,
                        today_error_count = today_error_count + 1,
                        today_date = ?,
                        last_error_at = CURRENT_TIMESTAMP
                    WHERE token_id = ?
                """,
                    (today, token_id),
                )
            await db.commit()

    async def reset_error_count(self, token_id: int):
        """Reset consecutive error count (only reset consecutive_error_count, keep error_count and today_error_count)

        This is called when:
        - Token is manually enabled by admin
        - Token cookies are refreshed

        Note: error_count (total historical errors) is NEVER reset
        """
        async with self._connect(write=True) as db:
            await db.execute(
                """
                UPDATE token_stats SET consecutive_error_count = 0 WHERE token_id = ?
            """,
                (token_id,),
            )
            await db.commit()

    async def record_token_success(self, token_id: int):
        """Record a successful request for a token.

        Increments success_count, updates last_success_at, and resets
        consecutive_error_count to 0 while preserving historical error counts.
        """
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                """
                UPDATE token_stats
                SET success_count = COALESCE(success_count, 0) + 1,
                    consecutive_error_count = 0,
                    last_success_at = CURRENT_TIMESTAMP
                WHERE token_id = ?
            """,
                (token_id,),
            )
            if cursor.rowcount == 0:
                await db.execute(
                    """
                    INSERT INTO token_stats (
                        token_id, success_count, consecutive_error_count, last_success_at
                    ) VALUES (?, 1, 0, CURRENT_TIMESTAMP)
                """,
                    (token_id,),
                )
            await db.commit()

    # Config operations
    async def get_admin_config(self) -> Optional[AdminConfig]:
        """Get admin configuration"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM admin_config WHERE id = 1")
            row = await cursor.fetchone()
            if row:
                return AdminConfig(**dict(row))
            return None

    async def update_admin_config(self, **kwargs):
        """Update admin configuration"""
        async with self._connect(write=True) as db:
            updates = []
            params = []

            for key, value in kwargs.items():
                if value is not None:
                    updates.append(f"{key} = ?")
                    params.append(value)

            if updates:
                updates.append("updated_at = CURRENT_TIMESTAMP")
                query = f"UPDATE admin_config SET {', '.join(updates)} WHERE id = 1"
                await db.execute(query, params)
                await db.commit()

    async def get_proxy_config(self) -> Optional[ProxyConfig]:
        """Get proxy configuration"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM proxy_config WHERE id = 1")
            row = await cursor.fetchone()
            if row:
                return ProxyConfig(**dict(row))
            return None

    async def update_proxy_config(
        self,
        enabled: bool,
        proxy_url: Optional[str] = None,
        media_proxy_enabled: Optional[bool] = None,
        media_proxy_url: Optional[str] = None,
    ):
        """Update proxy configuration"""
        async with self._connect(write=True) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM proxy_config WHERE id = 1")
            row = await cursor.fetchone()

            if row:
                current = dict(row)
                new_media_proxy_enabled = (
                    media_proxy_enabled
                    if media_proxy_enabled is not None
                    else current.get("media_proxy_enabled", False)
                )
                new_media_proxy_url = (
                    media_proxy_url
                    if media_proxy_url is not None
                    else current.get("media_proxy_url")
                )

                await db.execute(
                    """
                    UPDATE proxy_config
                    SET enabled = ?, proxy_url = ?,
                        media_proxy_enabled = ?, media_proxy_url = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = 1
                """,
                    (enabled, proxy_url, new_media_proxy_enabled, new_media_proxy_url),
                )
            else:
                new_media_proxy_enabled = (
                    media_proxy_enabled if media_proxy_enabled is not None else False
                )
                new_media_proxy_url = media_proxy_url
                await db.execute(
                    """
                    INSERT INTO proxy_config (id, enabled, proxy_url, media_proxy_enabled, media_proxy_url)
                    VALUES (1, ?, ?, ?, ?)
                """,
                    (enabled, proxy_url, new_media_proxy_enabled, new_media_proxy_url),
                )

            await db.commit()

    async def get_generation_config(self) -> Optional[GenerationConfig]:
        """Get generation configuration"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM generation_config WHERE id = 1")
            row = await cursor.fetchone()
            if row:
                return GenerationConfig(**dict(row))
            return None

    async def update_generation_config(
        self,
        image_timeout: Optional[int] = None,
        video_timeout: Optional[int] = None,
        max_retries: Optional[int] = None,
    ):
        """Update generation configuration"""
        async with self._connect(write=True) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM generation_config WHERE id = 1")
            row = await cursor.fetchone()
            current = dict(row) if row else {}

            normalized_image_timeout = (
                image_timeout
                if image_timeout is not None
                else current.get("image_timeout", 300)
            )
            normalized_video_timeout = (
                video_timeout
                if video_timeout is not None
                else current.get("video_timeout", 1500)
            )
            try:
                normalized_max_retries = (
                    max(1, int(max_retries))
                    if max_retries is not None
                    else max(1, int(current.get("max_retries", 3)))
                )
            except Exception:
                normalized_max_retries = 3

            if row:
                await db.execute(
                    """
                    UPDATE generation_config
                    SET image_timeout = ?, video_timeout = ?, max_retries = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = 1
                """,
                    (
                        normalized_image_timeout,
                        normalized_video_timeout,
                        normalized_max_retries,
                    ),
                )
            else:
                await db.execute(
                    """
                    INSERT INTO generation_config (id, image_timeout, video_timeout, max_retries)
                    VALUES (1, ?, ?, ?)
                """,
                    (
                        normalized_image_timeout,
                        normalized_video_timeout,
                        normalized_max_retries,
                    ),
                )
            await db.commit()

    async def get_call_logic_config(self) -> CallLogicConfig:
        """Get token call logic configuration."""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM call_logic_config WHERE id = 1")
            row = await cursor.fetchone()
            if row:
                row_dict = dict(row)
                mode = row_dict.get("call_mode")
                if mode not in ("default", "polling"):
                    row_dict["call_mode"] = (
                        "polling" if row_dict.get("polling_mode_enabled") else "default"
                    )
                return CallLogicConfig(**row_dict)
            return CallLogicConfig(call_mode="default", polling_mode_enabled=False)

    async def update_call_logic_config(self, call_mode: str):
        """Update token call logic configuration."""
        normalized = "polling" if call_mode == "polling" else "default"
        polling_mode_enabled = normalized == "polling"
        async with self._connect(write=True) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO call_logic_config (id, call_mode, polling_mode_enabled, updated_at)
                VALUES (1, ?, ?, CURRENT_TIMESTAMP)
            """,
                (normalized, polling_mode_enabled),
            )
            await db.commit()

    # Request log operations
    async def add_request_log(self, log: RequestLog) -> int:
        """Add request log and return log id"""
        meta = classify_request_media_type(
            log.operation, log.model_name, request_body=log.request_body
        )
        model_name = str(log.model_name or meta["model_name"] or "")
        image_type = str(log.image_type or meta["image_type"] or "")
        quota_scope = str(log.quota_scope or meta["quota_scope"] or "")
        failure_category = str(log.failure_category or "")
        request_id = str(getattr(log, "request_id", None) or "").strip() or (
            self._extract_request_id_from_payloads(log.request_body, log.response_body)
        )
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                """
                INSERT INTO request_logs (
                    token_id, operation, request_id, model_name, image_type, quota_scope, failure_category,
                    request_body, response_body, status_code, duration, status_text, progress
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    log.token_id,
                    log.operation,
                    request_id,
                    model_name,
                    image_type,
                    quota_scope,
                    failure_category,
                    log.request_body,
                    log.response_body,
                    log.status_code,
                    log.duration,
                    log.status_text or "",
                    log.progress,
                ),
            )
            await db.commit()
            return cursor.lastrowid

    async def update_request_log(self, log_id: int, **kwargs):
        """Update an existing request log row."""
        if not kwargs:
            return

        allowed_fields = {
            "token_id",
            "operation",
            "request_id",
            "model_name",
            "image_type",
            "quota_scope",
            "failure_category",
            "request_body",
            "response_body",
            "status_code",
            "duration",
            "status_text",
            "progress",
        }
        update_fields = {
            key: value for key, value in kwargs.items() if key in allowed_fields
        }
        if not update_fields:
            return

        if "request_id" in update_fields:
            cleaned_rid = str(update_fields.get("request_id") or "").strip()
            if cleaned_rid:
                update_fields["request_id"] = cleaned_rid
            else:
                update_fields.pop("request_id", None)

        if "request_id" not in update_fields and (
            "response_body" in update_fields or "request_body" in update_fields
        ):
            extracted_rid = self._extract_request_id_from_payloads(
                update_fields.get("request_body"),
                update_fields.get("response_body"),
            )
            if extracted_rid:
                update_fields["request_id"] = extracted_rid

        if not update_fields:
            return

        clauses = []
        values = []
        for key, value in update_fields.items():
            clauses.append(f"{key} = ?")
            values.append(value)
        clauses.append("updated_at = CURRENT_TIMESTAMP")
        values.append(log_id)

        async with self._connect(write=True) as db:
            await db.execute(
                f"UPDATE request_logs SET {', '.join(clauses)} WHERE id = ?",
                values,
            )
            await db.commit()

    async def get_logs(
        self,
        limit: int = 100,
        token_id: Optional[int] = None,
        include_payload: bool = False,
    ):
        """Get request logs with token info, optionally including payload fields"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            payload_columns = (
                "rl.request_body, rl.response_body," if include_payload else ""
            )
            response_excerpt_column = "substr(COALESCE(rl.response_body, ''), 1, 2048) as response_body_excerpt,"
            has_status_text = await self._column_exists(
                db, "request_logs", "status_text"
            )
            has_progress = await self._column_exists(db, "request_logs", "progress")
            has_updated_at = await self._column_exists(db, "request_logs", "updated_at")
            has_model_name = await self._column_exists(db, "request_logs", "model_name")
            has_image_type = await self._column_exists(db, "request_logs", "image_type")
            has_quota_scope = await self._column_exists(
                db, "request_logs", "quota_scope"
            )
            has_failure_category = await self._column_exists(
                db, "request_logs", "failure_category"
            )
            status_text_column = (
                "rl.status_text," if has_status_text else "'' as status_text,"
            )
            progress_column = "rl.progress," if has_progress else "0 as progress,"
            updated_at_column = (
                "rl.updated_at," if has_updated_at else "rl.created_at as updated_at,"
            )
            model_name_col = "rl.model_name" if has_model_name else "''"
            image_type_col = "rl.image_type" if has_image_type else "''"
            quota_scope_col = "rl.quota_scope" if has_quota_scope else "''"
            failure_category_col = (
                "rl.failure_category" if has_failure_category else "''"
            )
            media_columns = (
                f"{model_name_col} as model_name,"
                f"{image_type_col} as image_type,"
                f"{quota_scope_col} as quota_scope,"
                f"{failure_category_col} as failure_category,"
            )

            if token_id:
                cursor = await db.execute(
                    f"""
                    SELECT
                        rl.id,
                        rl.token_id,
                        rl.operation,
                        {media_columns}
                        {payload_columns}
                        {response_excerpt_column}
                        rl.status_code,
                        rl.duration,
                        {status_text_column}
                        {progress_column}
                        rl.created_at,
                        {updated_at_column}
                        t.email as token_email,
                        t.name as token_username
                    FROM request_logs rl
                    LEFT JOIN tokens t ON rl.token_id = t.id
                    WHERE rl.token_id = ?
                    ORDER BY rl.created_at DESC
                    LIMIT ?
                """,
                    (token_id, limit),
                )
            else:
                cursor = await db.execute(
                    f"""
                    SELECT
                        rl.id,
                        rl.token_id,
                        rl.operation,
                        {media_columns}
                        {payload_columns}
                        {response_excerpt_column}
                        rl.status_code,
                        rl.duration,
                        {status_text_column}
                        {progress_column}
                        rl.created_at,
                        {updated_at_column}
                        t.email as token_email,
                        t.name as token_username
                    FROM request_logs rl
                    LEFT JOIN tokens t ON rl.token_id = t.id
                    ORDER BY rl.created_at DESC
                    LIMIT ?
                """,
                    (limit,),
                )

            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    async def get_log_detail(self, log_id: int) -> Optional[Dict[str, Any]]:
        """Get single request log detail including payload fields"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            has_status_text = await self._column_exists(
                db, "request_logs", "status_text"
            )
            has_progress = await self._column_exists(db, "request_logs", "progress")
            has_updated_at = await self._column_exists(db, "request_logs", "updated_at")
            has_model_name = await self._column_exists(db, "request_logs", "model_name")
            has_image_type = await self._column_exists(db, "request_logs", "image_type")
            has_quota_scope = await self._column_exists(
                db, "request_logs", "quota_scope"
            )
            has_failure_category = await self._column_exists(
                db, "request_logs", "failure_category"
            )
            status_text_column = (
                "rl.status_text," if has_status_text else "'' as status_text,"
            )
            progress_column = "rl.progress," if has_progress else "0 as progress,"
            updated_at_column = (
                "rl.updated_at," if has_updated_at else "rl.created_at as updated_at,"
            )
            model_name_col = "rl.model_name" if has_model_name else "''"
            image_type_col = "rl.image_type" if has_image_type else "''"
            quota_scope_col = "rl.quota_scope" if has_quota_scope else "''"
            failure_category_col = (
                "rl.failure_category" if has_failure_category else "''"
            )
            media_columns = (
                f"{model_name_col} as model_name,"
                f"{image_type_col} as image_type,"
                f"{quota_scope_col} as quota_scope,"
                f"{failure_category_col} as failure_category,"
            )
            cursor = await db.execute(
                f"""
                SELECT
                    rl.id,
                    rl.token_id,
                    rl.operation,
                    {media_columns}
                    rl.request_body,
                    rl.response_body,
                    rl.status_code,
                    rl.duration,
                    {status_text_column}
                    {progress_column}
                    rl.created_at,
                    {updated_at_column}
                    t.email as token_email,
                    t.name as token_username
                FROM request_logs rl
                LEFT JOIN tokens t ON rl.token_id = t.id
                WHERE rl.id = ?
                LIMIT 1
            """,
                (log_id,),
            )
            row = await cursor.fetchone()
            return dict(row) if row else None

    async def clear_all_logs(self):
        """Clear all request logs"""
        async with self._connect(write=True) as db:
            await db.execute("DELETE FROM request_logs")
            await db.commit()

    async def init_config_from_toml(
        self, config_dict: dict, is_first_startup: bool = True
    ):
        """
        Initialize database configuration from setting.toml

        Args:
            config_dict: Configuration dictionary from setting.toml
            is_first_startup: If True, initialize all config rows from setting.toml.
                            If False (upgrade mode), only ensure missing config rows exist with default values.
        """
        async with self._connect(write=True) as db:
            if is_first_startup:
                # First startup: Initialize all config tables with values from setting.toml
                await self._ensure_config_rows(db, config_dict)
            else:
                # Upgrade mode: Only ensure missing config rows exist (with default values, not from TOML)
                await self._ensure_config_rows(db, config_dict=None)

            await db.commit()

    async def reload_config_to_memory(self):
        """
        Reload all configuration from database to in-memory Config instance.
        This should be called after any configuration update to ensure hot-reload.

        Includes:
        - Admin config (username, password, api_key)
        - Cache config (enabled, timeout, base_url)
        - Generation config (image_timeout, video_timeout)
        - Proxy config will be handled by ProxyManager
        """
        from .config import config

        def _warn_drift(setting_key: str, prev_val: Any, db_val: Any, *, secret: bool = False):
            if prev_val == db_val:
                return
            if secret:
                msg = (
                    f"[CONFIG_DRIFT] DB setting {setting_key} overrides differing "
                    f"setting.toml value (<redacted>)"
                )
            else:
                msg = (
                    f"[CONFIG_DRIFT] DB setting {setting_key}={db_val!r} overrides "
                    f"setting.toml value {prev_val!r}"
                )
            _db_logger.warning(msg)
            print(f"WARNING: {msg}", flush=True)

        # Reload admin config
        admin_config = await self.get_admin_config()
        if admin_config:
            _warn_drift("global.admin_username", config.admin_username, admin_config.username)
            _warn_drift("global.admin_password", config.admin_password, admin_config.password, secret=True)
            _warn_drift("global.api_key", config.api_key, admin_config.api_key, secret=True)
            config.set_admin_username_from_db(admin_config.username)
            config.set_admin_password_from_db(admin_config.password)
            config.api_key = admin_config.api_key

        # Reload cache config
        cache_config = await self.get_cache_config()
        if cache_config:
            _warn_drift("cache.enabled", bool(config.cache_enabled), bool(cache_config.cache_enabled))
            _warn_drift("cache.timeout", int(config.cache_timeout), int(cache_config.cache_timeout))
            _warn_drift("cache.base_url", str(config.cache_base_url or ""), str(cache_config.cache_base_url or ""))
            config.set_cache_enabled(cache_config.cache_enabled)
            config.set_cache_timeout(cache_config.cache_timeout)
            config.set_cache_base_url(cache_config.cache_base_url or "")

        # Reload generation config
        generation_config = await self.get_generation_config()
        if generation_config:
            _warn_drift("generation.image_timeout", int(config.image_timeout), int(generation_config.image_timeout))
            _warn_drift("generation.video_timeout", int(config.video_timeout), int(generation_config.video_timeout))
            _warn_drift("flow.max_retries", int(config.flow_max_retries), int(generation_config.max_retries))
            config.set_image_timeout(generation_config.image_timeout)
            config.set_video_timeout(generation_config.video_timeout)
            config.set_flow_max_retries(generation_config.max_retries)

        # Reload call logic config
        call_logic_config = await self.get_call_logic_config()
        if call_logic_config:
            _warn_drift("call_logic.call_mode", config.call_logic_mode, call_logic_config.call_mode)
            config.set_call_logic_mode(call_logic_config.call_mode)

        # Reload debug config
        debug_config = await self.get_debug_config()
        if debug_config:
            _warn_drift("debug.enabled", bool(config.debug_enabled), bool(debug_config.enabled))
            config.set_debug_enabled(debug_config.enabled)

        # Reload captcha config
        captcha_config = await self.get_captcha_config()
        if captcha_config:
            _warn_drift("captcha.captcha_method", config.captcha_method, captcha_config.captcha_method)
            _warn_drift("captcha.browser_count", int(config.browser_count), int(captcha_config.browser_count))
            _warn_drift("captcha.personal_project_pool_size", int(config.personal_project_pool_size), int(captcha_config.personal_project_pool_size))
            _warn_drift("captcha.personal_max_resident_tabs", int(config.personal_max_resident_tabs), int(captcha_config.personal_max_resident_tabs))
            _warn_drift("captcha.browser_personal_fresh_restart_every_n_solves", int(config.browser_personal_fresh_restart_every_n_solves), int(captcha_config.browser_personal_fresh_restart_every_n_solves))
            _warn_drift("captcha.personal_idle_tab_ttl_seconds", int(config.personal_idle_tab_ttl_seconds), int(captcha_config.personal_idle_tab_ttl_seconds))
            _warn_drift("captcha.remote_browser_timeout", int(config.remote_browser_timeout), int(captcha_config.remote_browser_timeout))
            config.set_captcha_method(captcha_config.captcha_method)
            config.set_yescaptcha_api_key(captcha_config.yescaptcha_api_key)
            config.set_yescaptcha_base_url(captcha_config.yescaptcha_base_url)
            config.set_yescaptcha_task_type(captcha_config.yescaptcha_task_type)
            config.set_capmonster_api_key(captcha_config.capmonster_api_key)
            config.set_capmonster_base_url(captcha_config.capmonster_base_url)
            config.set_ezcaptcha_api_key(captcha_config.ezcaptcha_api_key)
            config.set_ezcaptcha_base_url(captcha_config.ezcaptcha_base_url)
            config.set_capsolver_api_key(captcha_config.capsolver_api_key)
            config.set_capsolver_base_url(captcha_config.capsolver_base_url)
            config.set_captcharun_api_key(captcha_config.captcharun_api_key)
            config.set_captcharun_base_url(captcha_config.captcharun_base_url)
            config.set_twocaptcha_api_key(captcha_config.twocaptcha_api_key)
            config.set_twocaptcha_base_url(captcha_config.twocaptcha_base_url)
            config.set_remote_browser_base_url(captcha_config.remote_browser_base_url)
            config.set_remote_browser_api_key(captcha_config.remote_browser_api_key)
            config.set_remote_browser_timeout(captcha_config.remote_browser_timeout)
            config.set_browser_count(captcha_config.browser_count)
            config.set_personal_project_pool_size(
                captcha_config.personal_project_pool_size
            )
            config.set_personal_max_resident_tabs(
                captcha_config.personal_max_resident_tabs
            )
            config.set_browser_personal_fresh_restart_every_n_solves(
                captcha_config.browser_personal_fresh_restart_every_n_solves
            )
            config.set_personal_idle_tab_ttl_seconds(
                captcha_config.personal_idle_tab_ttl_seconds
            )

    # Cache config operations
    async def get_cache_config(self) -> CacheConfig:
        """Get cache configuration"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM cache_config WHERE id = 1")
            row = await cursor.fetchone()
            if row:
                return CacheConfig(**dict(row))
            # Return default if not found
            return CacheConfig(cache_enabled=False, cache_timeout=7200)

    async def update_cache_config(
        self, enabled: bool = None, timeout: int = None, base_url: Optional[str] = None
    ):
        """Update cache configuration"""
        async with self._connect(write=True) as db:
            db.row_factory = aiosqlite.Row
            # Get current values
            cursor = await db.execute("SELECT * FROM cache_config WHERE id = 1")
            row = await cursor.fetchone()

            if row:
                current = dict(row)
                # Use new values if provided, otherwise keep existing
                new_enabled = (
                    enabled
                    if enabled is not None
                    else current.get("cache_enabled", False)
                )
                new_timeout = (
                    timeout
                    if timeout is not None
                    else current.get("cache_timeout", 7200)
                )
                new_base_url = (
                    base_url if base_url is not None else current.get("cache_base_url")
                )

                # If base_url is explicitly set to empty string, treat as None
                if base_url == "":
                    new_base_url = None

                await db.execute(
                    """
                    UPDATE cache_config
                    SET cache_enabled = ?, cache_timeout = ?, cache_base_url = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = 1
                """,
                    (new_enabled, new_timeout, new_base_url),
                )
            else:
                # Insert default row if not exists
                new_enabled = enabled if enabled is not None else False
                new_timeout = timeout if timeout is not None else 7200
                new_base_url = base_url if base_url is not None else None

                await db.execute(
                    """
                    INSERT INTO cache_config (id, cache_enabled, cache_timeout, cache_base_url)
                    VALUES (1, ?, ?, ?)
                """,
                    (new_enabled, new_timeout, new_base_url),
                )

            await db.commit()

    # Debug config operations
    async def get_debug_config(self) -> "DebugConfig":
        """Get debug configuration"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM debug_config WHERE id = 1")
            row = await cursor.fetchone()
            if row:
                return DebugConfig(**dict(row))
            # Return default if not found
            return DebugConfig(
                enabled=False, log_requests=True, log_responses=True, mask_token=True
            )

    async def update_debug_config(
        self,
        enabled: bool = None,
        log_requests: bool = None,
        log_responses: bool = None,
        mask_token: bool = None,
    ):
        """Update debug configuration"""
        async with self._connect(write=True) as db:
            db.row_factory = aiosqlite.Row
            # Get current values
            cursor = await db.execute("SELECT * FROM debug_config WHERE id = 1")
            row = await cursor.fetchone()

            if row:
                current = dict(row)
                # Use new values if provided, otherwise keep existing
                new_enabled = (
                    enabled if enabled is not None else current.get("enabled", False)
                )
                new_log_requests = (
                    log_requests
                    if log_requests is not None
                    else current.get("log_requests", True)
                )
                new_log_responses = (
                    log_responses
                    if log_responses is not None
                    else current.get("log_responses", True)
                )
                new_mask_token = (
                    mask_token
                    if mask_token is not None
                    else current.get("mask_token", True)
                )

                await db.execute(
                    """
                    UPDATE debug_config
                    SET enabled = ?, log_requests = ?, log_responses = ?, mask_token = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = 1
                """,
                    (new_enabled, new_log_requests, new_log_responses, new_mask_token),
                )
            else:
                # Insert default row if not exists
                new_enabled = enabled if enabled is not None else False
                new_log_requests = log_requests if log_requests is not None else True
                new_log_responses = log_responses if log_responses is not None else True
                new_mask_token = mask_token if mask_token is not None else True

                await db.execute(
                    """
                    INSERT INTO debug_config (id, enabled, log_requests, log_responses, mask_token)
                    VALUES (1, ?, ?, ?, ?)
                """,
                    (new_enabled, new_log_requests, new_log_responses, new_mask_token),
                )

            await db.commit()

    # Captcha config operations
    async def get_captcha_config(self) -> CaptchaConfig:
        """Get captcha configuration"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM captcha_config WHERE id = 1")
            row = await cursor.fetchone()
            if row:
                return CaptchaConfig(**dict(row))
            return CaptchaConfig()

    async def update_captcha_config(
        self,
        captcha_method: str = None,
        yescaptcha_api_key: str = None,
        yescaptcha_base_url: str = None,
        yescaptcha_task_type: str = None,
        capmonster_api_key: str = None,
        capmonster_base_url: str = None,
        ezcaptcha_api_key: str = None,
        ezcaptcha_base_url: str = None,
        capsolver_api_key: str = None,
        capsolver_base_url: str = None,
        captcharun_api_key: str = None,
        captcharun_base_url: str = None,
        twocaptcha_api_key: str = None,
        twocaptcha_base_url: str = None,
        remote_browser_base_url: str = None,
        remote_browser_api_key: str = None,
        remote_browser_timeout: int = None,
        browser_proxy_enabled: bool = None,
        browser_proxy_url: str = None,
        browser_count: int = None,
        personal_project_pool_size: int = None,
        personal_max_resident_tabs: int = None,
        browser_personal_fresh_restart_every_n_solves: int = None,
        personal_idle_tab_ttl_seconds: int = None,
    ):
        """Update captcha configuration"""
        async with self._connect(write=True) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM captcha_config WHERE id = 1")
            row = await cursor.fetchone()

            if row:
                current = dict(row)
                new_method = (
                    captcha_method
                    if captcha_method is not None
                    else current.get("captcha_method", "yescaptcha")
                )
                new_yes_key = (
                    yescaptcha_api_key
                    if yescaptcha_api_key is not None
                    else current.get("yescaptcha_api_key", "")
                )
                new_yes_url = (
                    yescaptcha_base_url
                    if yescaptcha_base_url is not None
                    else current.get(
                        "yescaptcha_base_url", "https://api.yescaptcha.com"
                    )
                )
                new_yes_task_type = normalize_yescaptcha_task_type(
                    yescaptcha_task_type
                    if yescaptcha_task_type is not None
                    else current.get("yescaptcha_task_type")
                )
                new_cap_key = (
                    capmonster_api_key
                    if capmonster_api_key is not None
                    else current.get("capmonster_api_key", "")
                )
                new_cap_url = (
                    capmonster_base_url
                    if capmonster_base_url is not None
                    else current.get(
                        "capmonster_base_url", "https://api.capmonster.cloud"
                    )
                )
                new_ez_key = (
                    ezcaptcha_api_key
                    if ezcaptcha_api_key is not None
                    else current.get("ezcaptcha_api_key", "")
                )
                new_ez_url = (
                    ezcaptcha_base_url
                    if ezcaptcha_base_url is not None
                    else current.get("ezcaptcha_base_url", "https://api.ez-captcha.com")
                )
                new_cs_key = (
                    capsolver_api_key
                    if capsolver_api_key is not None
                    else current.get("capsolver_api_key", "")
                )
                new_cs_url = (
                    capsolver_base_url
                    if capsolver_base_url is not None
                    else current.get("capsolver_base_url", "https://api.capsolver.com")
                )
                new_run_key = (
                    captcharun_api_key
                    if captcharun_api_key is not None
                    else current.get("captcharun_api_key", "")
                )
                new_run_url = (
                    captcharun_base_url
                    if captcharun_base_url is not None
                    else current.get(
                        "captcharun_base_url", "https://api.captcha-run.com"
                    )
                )
                new_remote_base_url = (
                    remote_browser_base_url
                    if remote_browser_base_url is not None
                    else current.get("remote_browser_base_url", "")
                )
                new_remote_api_key = (
                    remote_browser_api_key
                    if remote_browser_api_key is not None
                    else current.get("remote_browser_api_key", "")
                )
                new_remote_timeout = (
                    remote_browser_timeout
                    if remote_browser_timeout is not None
                    else current.get("remote_browser_timeout", 60)
                )
                new_proxy_enabled = (
                    browser_proxy_enabled
                    if browser_proxy_enabled is not None
                    else current.get("browser_proxy_enabled", False)
                )
                new_proxy_url = (
                    browser_proxy_url
                    if browser_proxy_url is not None
                    else current.get("browser_proxy_url")
                )
                new_browser_count = (
                    browser_count
                    if browser_count is not None
                    else current.get("browser_count", 1)
                )
                new_personal_project_pool_size = (
                    personal_project_pool_size
                    if personal_project_pool_size is not None
                    else current.get("personal_project_pool_size", 4)
                )
                new_personal_max_tabs = (
                    personal_max_resident_tabs
                    if personal_max_resident_tabs is not None
                    else current.get("personal_max_resident_tabs", 5)
                )
                new_personal_fresh_restart_every = (
                    browser_personal_fresh_restart_every_n_solves
                    if browser_personal_fresh_restart_every_n_solves is not None
                    else current.get(
                        "browser_personal_fresh_restart_every_n_solves", 10
                    )
                )
                new_personal_idle_ttl = (
                    personal_idle_tab_ttl_seconds
                    if personal_idle_tab_ttl_seconds is not None
                    else current.get("personal_idle_tab_ttl_seconds", 600)
                )
                new_remote_timeout = (
                    max(5, int(new_remote_timeout))
                    if new_remote_timeout is not None
                    else 60
                )
                new_browser_count = max(1, min(20, int(new_browser_count)))
                new_personal_project_pool_size = max(
                    1, min(50, int(new_personal_project_pool_size))
                )
                new_personal_max_tabs = max(
                    1, min(50, int(new_personal_max_tabs))
                )  # 限制1-50
                new_personal_fresh_restart_every = max(
                    0, int(new_personal_fresh_restart_every)
                )
                new_personal_idle_ttl = max(60, int(new_personal_idle_ttl))  # 最少60秒

                await db.execute(
                    """
                    UPDATE captcha_config
                    SET captcha_method = ?, yescaptcha_api_key = ?, yescaptcha_base_url = ?,
                        yescaptcha_task_type = ?,
                        capmonster_api_key = ?, capmonster_base_url = ?,
                        ezcaptcha_api_key = ?, ezcaptcha_base_url = ?,
                        capsolver_api_key = ?, capsolver_base_url = ?,
                        captcharun_api_key = ?, captcharun_base_url = ?,
                        remote_browser_base_url = ?, remote_browser_api_key = ?, remote_browser_timeout = ?,
                        browser_proxy_enabled = ?, browser_proxy_url = ?, browser_count = ?,
                        personal_project_pool_size = ?,
                        personal_max_resident_tabs = ?,
                        browser_personal_fresh_restart_every_n_solves = ?,
                        personal_idle_tab_ttl_seconds = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = 1
                """,
                    (
                        new_method,
                        new_yes_key,
                        new_yes_url,
                        new_yes_task_type,
                        new_cap_key,
                        new_cap_url,
                        new_ez_key,
                        new_ez_url,
                        new_cs_key,
                        new_cs_url,
                        new_run_key,
                        new_run_url,
                        (new_remote_base_url or "").strip(),
                        (new_remote_api_key or "").strip(),
                        new_remote_timeout,
                        new_proxy_enabled,
                        new_proxy_url,
                        new_browser_count,
                        new_personal_project_pool_size,
                        new_personal_max_tabs,
                        new_personal_fresh_restart_every,
                        new_personal_idle_ttl,
                    ),
                )
            else:
                new_method = (
                    captcha_method if captcha_method is not None else "yescaptcha"
                )
                new_yes_key = (
                    yescaptcha_api_key if yescaptcha_api_key is not None else ""
                )
                new_yes_url = (
                    yescaptcha_base_url
                    if yescaptcha_base_url is not None
                    else "https://api.yescaptcha.com"
                )
                new_yes_task_type = normalize_yescaptcha_task_type(yescaptcha_task_type)
                new_cap_key = (
                    capmonster_api_key if capmonster_api_key is not None else ""
                )
                new_cap_url = (
                    capmonster_base_url
                    if capmonster_base_url is not None
                    else "https://api.capmonster.cloud"
                )
                new_ez_key = ezcaptcha_api_key if ezcaptcha_api_key is not None else ""
                new_ez_url = (
                    ezcaptcha_base_url
                    if ezcaptcha_base_url is not None
                    else "https://api.ez-captcha.com"
                )
                new_cs_key = capsolver_api_key if capsolver_api_key is not None else ""
                new_cs_url = (
                    capsolver_base_url
                    if capsolver_base_url is not None
                    else "https://api.capsolver.com"
                )
                new_run_key = (
                    captcharun_api_key if captcharun_api_key is not None else ""
                )
                new_run_url = (
                    captcharun_base_url
                    if captcharun_base_url is not None
                    else "https://api.captcha-run.com"
                )
                new_remote_base_url = (
                    remote_browser_base_url
                    if remote_browser_base_url is not None
                    else ""
                )
                new_remote_api_key = (
                    remote_browser_api_key if remote_browser_api_key is not None else ""
                )
                new_remote_timeout = (
                    remote_browser_timeout if remote_browser_timeout is not None else 60
                )
                new_proxy_enabled = (
                    browser_proxy_enabled
                    if browser_proxy_enabled is not None
                    else False
                )
                new_proxy_url = browser_proxy_url
                new_browser_count = browser_count if browser_count is not None else 1
                new_personal_project_pool_size = (
                    personal_project_pool_size
                    if personal_project_pool_size is not None
                    else 4
                )
                new_personal_max_tabs = (
                    personal_max_resident_tabs
                    if personal_max_resident_tabs is not None
                    else 5
                )
                new_personal_fresh_restart_every = (
                    browser_personal_fresh_restart_every_n_solves
                    if browser_personal_fresh_restart_every_n_solves is not None
                    else 10
                )
                new_personal_idle_ttl = (
                    personal_idle_tab_ttl_seconds
                    if personal_idle_tab_ttl_seconds is not None
                    else 600
                )
                new_remote_timeout = max(5, int(new_remote_timeout))
                new_browser_count = max(1, min(20, int(new_browser_count)))
                new_personal_project_pool_size = max(
                    1, min(50, int(new_personal_project_pool_size))
                )
                new_personal_max_tabs = max(1, min(50, int(new_personal_max_tabs)))
                new_personal_fresh_restart_every = max(
                    0, int(new_personal_fresh_restart_every)
                )
                new_personal_idle_ttl = max(60, int(new_personal_idle_ttl))

                await db.execute(
                    """
                    INSERT INTO captcha_config (id, captcha_method, yescaptcha_api_key, yescaptcha_base_url,
                        yescaptcha_task_type,
                        capmonster_api_key, capmonster_base_url, ezcaptcha_api_key, ezcaptcha_base_url,
                        capsolver_api_key, capsolver_base_url,
                        captcharun_api_key, captcharun_base_url,
                        remote_browser_base_url, remote_browser_api_key, remote_browser_timeout,
                        browser_proxy_enabled, browser_proxy_url, browser_count,
                        personal_project_pool_size,
                        personal_max_resident_tabs, browser_personal_fresh_restart_every_n_solves,
                        personal_idle_tab_ttl_seconds)
                    VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        new_method,
                        new_yes_key,
                        new_yes_url,
                        new_yes_task_type,
                        new_cap_key,
                        new_cap_url,
                        new_ez_key,
                        new_ez_url,
                        new_cs_key,
                        new_cs_url,
                        new_run_key,
                        new_run_url,
                        (new_remote_base_url or "").strip(),
                        (new_remote_api_key or "").strip(),
                        new_remote_timeout,
                        new_proxy_enabled,
                        new_proxy_url,
                        new_browser_count,
                        new_personal_project_pool_size,
                        new_personal_max_tabs,
                        new_personal_fresh_restart_every,
                        new_personal_idle_ttl,
                    ),
                )

            # Keep the new provider update in the same transaction as the existing fields.
            previous_captcha = dict(row) if row else {}
            await db.execute(
                "UPDATE captcha_config SET twocaptcha_api_key = ?, twocaptcha_base_url = ? WHERE id = 1",
                (
                    twocaptcha_api_key
                    if twocaptcha_api_key is not None
                    else previous_captcha.get("twocaptcha_api_key", ""),
                    twocaptcha_base_url
                    if twocaptcha_base_url is not None
                    else previous_captcha.get("twocaptcha_base_url", "https://api.2captcha.com"),
                ),
            )
            await db.commit()

    # Plugin config operations
    async def get_plugin_config(self) -> PluginConfig:
        """Get plugin configuration"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM plugin_config WHERE id = 1")
            row = await cursor.fetchone()
            if row:
                return PluginConfig(**dict(row))
            return PluginConfig()

    async def update_plugin_config(
        self, connection_token: str, auto_enable_on_update: bool = True
    ):
        """Update plugin configuration"""
        async with self._connect(write=True) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM plugin_config WHERE id = 1")
            row = await cursor.fetchone()

            if row:
                await db.execute(
                    """
                    UPDATE plugin_config
                    SET connection_token = ?, auto_enable_on_update = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = 1
                """,
                    (connection_token, auto_enable_on_update),
                )
            else:
                await db.execute(
                    """
                    INSERT INTO plugin_config (id, connection_token, auto_enable_on_update)
                    VALUES (1, ?, ?)
                """,
                    (connection_token, auto_enable_on_update),
                )

            await db.commit()

    async def get_token_refresh_config(self) -> TokenRefreshConfig:
        """Get protocol ST refresh configuration"""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM token_refresh_config WHERE id = 1")
            row = await cursor.fetchone()
            if row:
                return TokenRefreshConfig(**dict(row))
            return TokenRefreshConfig()

    async def update_all_tokens_refresh_interval(self, minutes: int) -> int:
        """Apply one Cookie refresh interval to every account."""
        try:
            normalized = max(1, int(minutes))
        except Exception:
            raise ValueError("refresh_interval_minutes must be a positive integer")
        async with self._connect(write=True) as db:
            cursor = await db.execute(
                "UPDATE tokens SET refresh_interval_minutes = ?", (normalized,)
            )
            await db.commit()
            if cursor.rowcount > 0:
                self._tokens_revision += 1
            return cursor.rowcount

    async def update_token_refresh_config(
        self,
        enabled: Optional[bool] = None,
        refresh_interval_minutes: Optional[int] = None,
    ) -> TokenRefreshConfig:
        """Update protocol ST refresh configuration."""
        async with self._connect(write=True) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM token_refresh_config WHERE id = 1")
            row = await cursor.fetchone()
            current = dict(row) if row else {}
            new_enabled = (
                enabled if enabled is not None else bool(current.get("enabled", True))
            )
            try:
                new_interval = int(
                    refresh_interval_minutes
                    if refresh_interval_minutes is not None
                    else current.get("refresh_interval_minutes", 30)
                )
            except Exception:
                new_interval = 30
            new_interval = max(1, new_interval)

            if row:
                await db.execute(
                    """
                    UPDATE token_refresh_config
                    SET enabled = ?, refresh_interval_minutes = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = 1
                """,
                    (new_enabled, new_interval),
                )
            else:
                await db.execute(
                    """
                    INSERT INTO token_refresh_config (id, enabled, refresh_interval_minutes)
                    VALUES (1, ?, ?)
                """,
                    (new_enabled, new_interval),
                )
            await db.commit()

        return await self.get_token_refresh_config()

    async def get_today_usage_summary(self) -> dict:
        """Return today's request_logs counts grouped by operation and success/error."""
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                """
                SELECT operation,
                       COUNT(*) AS total,
                       SUM(CASE WHEN status_code >= 200 AND status_code < 300 THEN 1 ELSE 0 END) AS succeeded,
                       SUM(CASE WHEN status_code >= 400 OR status_code = 0 THEN 1 ELSE 0 END) AS failed
                FROM request_logs
                WHERE date(created_at, 'localtime') = date('now', 'localtime')
                GROUP BY operation
                ORDER BY total DESC
                """
            ) as cursor:
                rows = await cursor.fetchall()
        by_operation = {}
        total_all = 0
        succeeded_all = 0
        failed_all = 0
        for row in rows:
            op = str(row["operation"] or "unknown")
            t = int(row["total"] or 0)
            s = int(row["succeeded"] or 0)
            f = int(row["failed"] or 0)
            by_operation[op] = {"total": t, "succeeded": s, "failed": f}
            total_all += t
            succeeded_all += s
            failed_all += f
        return {
            "total": total_all,
            "succeeded": succeeded_all,
            "failed": failed_all,
            "by_operation": by_operation,
        }
