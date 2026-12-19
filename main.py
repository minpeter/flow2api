"""Flow2API - Main Entry Point"""

import os
from src.main import app
import uvicorn

if __name__ == "__main__":
    from src.core.config import config

    try:
        graceful_timeout = max(
            5,
            min(
                120,
                int(os.environ.get("FLOW2API_GRACEFUL_SHUTDOWN_TIMEOUT", "20") or 20),
            ),
        )
    except Exception:
        graceful_timeout = 20

    uvicorn.run(
        "src.main:app",
        host=config.server_host,
        port=config.server_port,
        reload=False,
        timeout_graceful_shutdown=graceful_timeout,
    )
