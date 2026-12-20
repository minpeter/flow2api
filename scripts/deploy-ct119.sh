#!/usr/bin/env bash
# Zero-drop graceful-drain deployment script for Flow2API on CT 119.
#
# Flow:
#   1. git fetch origin <branch> & verify fast-forward feasibility
#   2. Enable in-memory drain mode (POST /api/admin/drain -> new generation calls get 503 + Retry-After)
#   3. Wait until all in-flight image/video/direct requests complete (in_flight_total == 0)
#   4. git merge --ff-only origin/<branch> && systemctl restart flow2api.service
#   5. Verify service health, drain.enabled == false, and token routing flags
#
# Safety:
#   - EXIT/INT/TERM trap automatically disables drain mode if anything fails before restart.
#   - Drain mode also has an in-memory server-side TTL (timeout + 60s) and always resets to
#     disabled on service restart.

set -euo pipefail

SSH_HOST="${FLOW2API_DEPLOY_HOST:-root@10.10.10.46}"
APP_DIR="${FLOW2API_APP_DIR:-/opt/flow2api}"
SERVICE_NAME="${FLOW2API_SERVICE_NAME:-flow2api.service}"
API_BASE="${FLOW2API_LOCAL_API:-http://127.0.0.1:8000}"
BRANCH="homelab-patches"
TIMEOUT=300
RETRY_AFTER=5
FORCE=0
RESTART_ONLY=0
DRY_RUN=0
ALLOW_NO_DRAIN=0
LOCAL_MODE="auto"
REASON=""

usage() {
  cat <<'EOF'
Usage: scripts/deploy-ct119.sh [options]

Options:
  --host <user@host>   SSH target when run from workstation (default: root@10.10.10.46)
  --local              Run directly on CT 119 (auto-detected when /opt/flow2api exists)
  --branch <branch>    Git branch to fast-forward merge (default: homelab-patches)
  --timeout <sec>      Max seconds to wait for in-flight requests to drain (default: 300)
  --retry-after <sec>  Retry-After header seconds while draining (default: 5)
  --reason <text>      Custom drain reason string
  --force              Drain & restart even if already at origin/<branch>
  --restart-only       Skip git fetch/merge; only drain, restart, and verify health
  --dry-run            Inspect pending commit diff & queue status without draining/restarting
  --allow-no-drain     Proceed with restart if server predates /api/admin/drain (HTTP 404)
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      SSH_HOST="$2"
      LOCAL_MODE="remote"
      shift 2
      ;;
    --local)
      LOCAL_MODE="local"
      shift
      ;;
    --branch)
      BRANCH="$2"
      shift 2
      ;;
    --timeout)
      TIMEOUT="$2"
      shift 2
      ;;
    --retry-after)
      RETRY_AFTER="$2"
      shift 2
      ;;
    --reason)
      REASON="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --restart-only)
      RESTART_ONLY=1
      FORCE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --allow-no-drain)
      ALLOW_NO_DRAIN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "$TIMEOUT" =~ ^[0-9]+$ ]] || [[ "$TIMEOUT" -lt 1 ]]; then
  echo "Invalid --timeout value: $TIMEOUT" >&2
  exit 2
fi
if ! [[ "$RETRY_AFTER" =~ ^[0-9]+$ ]] || [[ "$RETRY_AFTER" -lt 1 ]]; then
  echo "Invalid --retry-after value: $RETRY_AFTER" >&2
  exit 2
fi

if [[ "$LOCAL_MODE" == "auto" ]]; then
  if [[ -d "$APP_DIR/.git" ]] && command -v systemctl >/dev/null 2>&1 && systemctl cat "$SERVICE_NAME" >/dev/null 2>&1; then
    LOCAL_MODE="local"
  else
    LOCAL_MODE="remote"
  fi
fi

if [[ "$LOCAL_MODE" == "remote" ]]; then
  remote_args=(
    --local
    --branch "$BRANCH"
    --timeout "$TIMEOUT"
    --retry-after "$RETRY_AFTER"
  )
  [[ -n "$REASON" ]] && remote_args+=(--reason "$REASON")
  [[ "$FORCE" -eq 1 ]] && remote_args+=(--force)
  [[ "$RESTART_ONLY" -eq 1 ]] && remote_args+=(--restart-only)
  [[ "$DRY_RUN" -eq 1 ]] && remote_args+=(--dry-run)
  [[ "$ALLOW_NO_DRAIN" -eq 1 ]] && remote_args+=(--allow-no-drain)

  echo "[deploy] Running zero-drop deploy on ${SSH_HOST} (branch=${BRANCH}, timeout=${TIMEOUT}s)..."
  exec ssh -o BatchMode=yes "$SSH_HOST" bash -s -- "${remote_args[@]}" < "$0"
fi

# ---------------------------------------------------------------------------
# Local execution on CT 119
# ---------------------------------------------------------------------------
cd "$APP_DIR"

PYTHON_BIN="$APP_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

CURRENT_SHA="$(git rev-parse HEAD)"
CURRENT_SHORT="${CURRENT_SHA:0:7}"
if [[ "$RESTART_ONLY" -eq 1 ]]; then
  TARGET_SHA="$CURRENT_SHA"
  TARGET_SHORT="$CURRENT_SHORT"
else
  if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "[deploy] ERROR: Working tree in $APP_DIR has uncommitted tracked changes. Aborting." >&2
    git status --short >&2
    exit 1
  fi

  echo "[deploy] Fetching origin/${BRANCH} in ${APP_DIR}..."
  git fetch origin "$BRANCH" --quiet

  TARGET_SHA="$(git rev-parse "origin/${BRANCH}")"
  TARGET_SHORT="${TARGET_SHA:0:7}"

  if ! git merge-base --is-ancestor "$CURRENT_SHA" "$TARGET_SHA"; then
    echo "[deploy] ERROR: Cannot fast-forward ${CURRENT_SHORT} -> ${TARGET_SHORT} (branches diverged)." >&2
    exit 1
  fi
fi

if [[ "$CURRENT_SHA" == "$TARGET_SHA" && "$FORCE" -ne 1 ]]; then
  echo "[deploy] Already up to date at ${CURRENT_SHORT} (origin/${BRANCH}). Use --force to drain & restart anyway."
  exit 0
fi

if [[ "$CURRENT_SHA" != "$TARGET_SHA" ]]; then
  echo "[deploy] Pending commits (${CURRENT_SHORT}..${TARGET_SHORT}):"
  git log --oneline "${CURRENT_SHA}..${TARGET_SHA}"
else
  echo "[deploy] Forced zero-drop restart at ${CURRENT_SHORT}."
fi

if [[ -z "$REASON" ]]; then
  REASON="deploy ${CURRENT_SHORT}->${TARGET_SHORT}"
fi

ADMIN_TOKEN="${FLOW2API_ADMIN_TOKEN:-}"
if [[ -z "$ADMIN_TOKEN" ]]; then
  ADMIN_TOKEN="$(
    (curl -sS -X POST "${API_BASE}/api/login" \
      -H 'Content-Type: application/json' \
      -d '{"username":"admin","password":""}' 2>/dev/null || true) \
    | "$PYTHON_BIN" -c '
import json, sys
try:
    data = json.load(sys.stdin)
    print(data.get("token") or "")
except Exception:
    print("")
'
  )"
fi

auth_headers=()
if [[ -n "$ADMIN_TOKEN" ]]; then
  auth_headers=(-H "Authorization: Bearer ${ADMIN_TOKEN}")
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[deploy] --dry-run enabled; inspecting live queue/drain status without mutating server:"
  curl -sS "${auth_headers[@]}" "${API_BASE}/api/queue/status" | "$PYTHON_BIN" -m json.tool
  exit 0
fi

DRAIN_ACTIVE=0
disable_drain_on_exit() {
  local rc=$?
  if [[ "$DRAIN_ACTIVE" -eq 1 ]]; then
    echo ""
    echo "[deploy] Disabling drain mode due to early exit (rc=${rc})..." >&2
    curl -sS -X POST "${API_BASE}/api/admin/drain" \
      "${auth_headers[@]}" \
      -H 'Content-Type: application/json' \
      -d '{"enabled":false}' >/dev/null 2>&1 || true
    DRAIN_ACTIVE=0
  fi
  exit "$rc"
}
trap disable_drain_on_exit EXIT INT TERM

DRAIN_TTL=$((TIMEOUT + 60))
DRAIN_PAYLOAD="$("$PYTHON_BIN" -c '
import json, sys
print(json.dumps({
    "enabled": True,
    "reason": sys.argv[1],
    "retry_after_seconds": int(sys.argv[2]),
    "max_duration_seconds": int(sys.argv[3]),
}))
' "$REASON" "$RETRY_AFTER" "$DRAIN_TTL")"

DRAIN_RESP_FILE="$(mktemp)"
DRAIN_HTTP_CODE="$(
  curl -sS -o "$DRAIN_RESP_FILE" -w '%{http_code}' \
    -X POST "${API_BASE}/api/admin/drain" \
    "${auth_headers[@]}" \
    -H 'Content-Type: application/json' \
    -d "$DRAIN_PAYLOAD" || true
)"

if [[ "$DRAIN_HTTP_CODE" == "200" ]]; then
  DRAIN_ACTIVE=1
  echo "[deploy] Drain mode ENABLED (retry_after=${RETRY_AFTER}s, ttl=${DRAIN_TTL}s, reason=${REASON})."
elif [[ "$DRAIN_HTTP_CODE" == "404" && "$ALLOW_NO_DRAIN" -eq 1 ]]; then
  echo "[deploy] WARNING: /api/admin/drain returned 404 (older server). Proceeding because --allow-no-drain was set."
else
  echo "[deploy] ERROR: Failed to enable drain mode (HTTP ${DRAIN_HTTP_CODE}): $(cat "$DRAIN_RESP_FILE")" >&2
  rm -f "$DRAIN_RESP_FILE"
  exit 1
fi
rm -f "$DRAIN_RESP_FILE"

if [[ "$DRAIN_ACTIVE" -eq 1 ]]; then
  START_TS="$(date +%s)"
  LAST_LOG=""
  while true; do
    STATUS_JSON="$(curl -sS "${auth_headers[@]}" "${API_BASE}/api/queue/status" 2>/dev/null || true)"
    if [[ -z "$STATUS_JSON" ]]; then
      sleep 1
      continue
    fi
    PARSED="$("$PYTHON_BIN" -c '
import json, sys
d = json.loads(sys.argv[1])
gq = d.get("generation_queue") or {}
img = gq.get("image") or {}
vid = gq.get("video") or {}
dr = d.get("drain") or {}
img_a = int(img.get("active", 0))
img_q = int(img.get("queued", 0))
vid_a = int(vid.get("active", 0))
vid_q = int(vid.get("queued", 0))
dir_a = int(dr.get("direct_active", 0))
in_flight = int(dr.get("in_flight_total", img_a + img_q + vid_a + vid_q + dir_a))
rejected = int(dr.get("total_rejected", 0))
print(f"{in_flight}|{img_a}|{img_q}|{vid_a}|{vid_q}|{dir_a}|{rejected}")
' "$STATUS_JSON")"

    IFS='|' read -r IN_FLIGHT IMG_A IMG_Q VID_A VID_Q DIR_A REJECTED <<<"$PARSED"
    ELAPSED=$(( $(date +%s) - START_TS ))
    LINE="image=${IMG_A}(q=${IMG_Q}) video=${VID_A}(q=${VID_Q}) direct=${DIR_A} in_flight=${IN_FLIGHT} rejected=${REJECTED}"
    if [[ "$LINE" != "$LAST_LOG" || $((ELAPSED % 10)) -eq 0 ]]; then
      echo "[drain ${ELAPSED}s/${TIMEOUT}s] ${LINE}"
      LAST_LOG="$LINE"
    fi

    if [[ "$IN_FLIGHT" -eq 0 ]]; then
      echo "[deploy] All in-flight requests drained cleanly in ${ELAPSED}s (rejected=${REJECTED})."
      break
    fi

    if [[ "$ELAPSED" -ge "$TIMEOUT" ]]; then
      echo "[deploy] ERROR: Timed out after ${TIMEOUT}s with in_flight=${IN_FLIGHT}. Aborting restart and re-enabling traffic." >&2
      exit 1
    fi
    sleep 1
  done
fi

if [[ "$CURRENT_SHA" != "$TARGET_SHA" ]]; then
  echo "[deploy] Fast-forwarding ${CURRENT_SHORT} -> ${TARGET_SHORT}..."
  git merge --ff-only "origin/${BRANCH}"
fi

# Restart resets in-memory drain to false; disarm EXIT trap before restart.
DRAIN_ACTIVE=0
echo "[deploy] Restarting ${SERVICE_NAME}..."
systemctl restart "$SERVICE_NAME"

HEALTH_DEADLINE=$(( $(date +%s) + 45 ))
while true; do
  if systemctl is-active --quiet "$SERVICE_NAME"; then
    if [[ -z "${FLOW2API_ADMIN_TOKEN:-}" ]]; then
      POST_TOKEN="$(
        (curl -sS -X POST "${API_BASE}/api/login" \
          -H 'Content-Type: application/json' \
          -d '{"username":"admin","password":""}' 2>/dev/null || true) \
        | "$PYTHON_BIN" -c '
import json, sys
try:
    data = json.load(sys.stdin)
    print(data.get("token") or "")
except Exception:
    print("")
'
      )"
      if [[ -n "$POST_TOKEN" ]]; then
        auth_headers=(-H "Authorization: Bearer ${POST_TOKEN}")
      fi
    fi
    HEALTH_JSON="$(curl -sS "${auth_headers[@]}" "${API_BASE}/api/queue/status" 2>/dev/null || true)"
    if [[ -n "$HEALTH_JSON" ]]; then
      READY="$("$PYTHON_BIN" -c '
import json, sys
try:
    d = json.loads(sys.argv[1])
    dr = d.get("drain") or {}
    if isinstance(d.get("generation_queue"), dict) and dr.get("enabled") is False:
        print("OK")
except Exception:
    pass
' "$HEALTH_JSON")"
      if [[ "$READY" == "OK" ]]; then
        break
      fi
    fi
  fi

  if [[ "$(date +%s)" -ge "$HEALTH_DEADLINE" ]]; then
    echo "[deploy] ERROR: ${SERVICE_NAME} did not become healthy within 45s." >&2
    systemctl status "$SERVICE_NAME" --no-pager -n 20 >&2 || true
    exit 1
  fi
  sleep 1
done

NEW_SHA="$(git rev-parse --short HEAD)"
echo "[deploy] SUCCESS: ${SERVICE_NAME} is active at ${NEW_SHA} (drain.enabled=false)."

if [[ -f "$APP_DIR/data/flow.db" ]]; then
  "$PYTHON_BIN" -c '
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
rows = conn.execute(
    "SELECT id, email, is_active, image_enabled, video_enabled, credits FROM tokens ORDER BY id"
).fetchall()
conn.close()
print("[deploy] Token routing status:")
for r in rows:
    print(f"  #{r[0]} {r[1]} active={r[2]} image={r[3]} video={r[4]} credits={r[5]}")
' "$APP_DIR/data/flow.db"
fi
