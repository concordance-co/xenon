"""CLI entrypoint: `uv run -m pipelines_v2.dashboard serve [...]`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from pipelines_v2.core.config import load_workspace_config
from pipelines_v2.core.env import load_dotenv_if_present


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pipelines_v2.dashboard")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the dashboard API server.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument(
        "--local-catalog-root",
        default=None,
        help="Optional local catalog root; falls back to xenon.toml or ~/.xenon/pipelines_v2/catalog.",
    )
    serve.add_argument(
        "--catalog-postgres-env",
        default=None,
        help="Optional env var name for a Postgres-backed catalog. Falls back to xenon.toml when omitted.",
    )
    serve.add_argument(
        "--static-dir",
        default=None,
        help="Optional prebuilt frontend directory (e.g. dashboard/dist). Falls back to xenon.toml when omitted.",
    )
    serve.add_argument(
        "--reload",
        action="store_true",
        help="Enable uvicorn auto-reload for development.",
    )
    serve.add_argument(
        "--stale-after-seconds",
        type=float,
        default=120.0,
        help="Seconds without recorded activity after which a 'running' run is shown as stale.",
    )
    serve.add_argument(
        "--cache-list-ttl",
        type=float,
        default=15.0,
        help="TTL (seconds) for list_workflow_runs cache entries.",
    )
    serve.add_argument(
        "--cache-hot-ttl",
        type=float,
        default=15.0,
        help="TTL (seconds) for in-flight (non-terminal) run/step entries.",
    )
    serve.add_argument(
        "--cache-cold-ttl",
        type=float,
        default=3600.0,
        help="TTL (seconds) for terminal runs + artifact manifests (write-once).",
    )
    serve.add_argument(
        "--cache-maxsize",
        type=int,
        default=2048,
        help="Maximum number of cache entries before LRU eviction.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv_if_present()
    ns = _build_parser().parse_args(list(argv) if argv is not None else None)
    if ns.command == "serve":
        return _serve(ns)
    return 1


def _serve(ns: argparse.Namespace) -> int:
    import uvicorn

    config = load_workspace_config()
    static_dir = Path(ns.static_dir) if ns.static_dir else config.dashboard_static_dir()
    kwargs = {
        "local_root": Path(ns.local_catalog_root) if ns.local_catalog_root else None,
        "catalog_postgres_env": ns.catalog_postgres_env,
        "static_dir": static_dir,
        "cache_list_ttl": ns.cache_list_ttl,
        "cache_hot_ttl": ns.cache_hot_ttl,
        "cache_cold_ttl": ns.cache_cold_ttl,
        "cache_maxsize": ns.cache_maxsize,
        "stale_after_seconds": ns.stale_after_seconds,
    }
    address = f"http://{ns.host}:{ns.port}"
    if static_dir is not None and (Path(static_dir) / "index.html").is_file():
        print(f"Xenon interface: {address}", file=sys.stderr)
    else:
        # Without a built frontend the server answers the API only.
        print(
            f"Xenon API: {address}/api/health\n"
            f"The interface is not built{f' at {static_dir}' if static_dir else ''}. "
            "Build it with: (cd dashboard && npm install && npm run build)",
            file=sys.stderr,
        )
    if ns.reload:
        # uvicorn reloads only an app it imports by name. Hand the arguments
        # to the factory through the environment, which the reloader
        # subprocess inherits.
        import json
        import os

        import pipelines_v2
        from pipelines_v2.dashboard.server import SERVE_ARGS_ENV

        os.environ[SERVE_ARGS_ENV] = json.dumps(
            {key: (str(value) if isinstance(value, Path) else value) for key, value in kwargs.items()}
        )
        uvicorn.run(
            "pipelines_v2.dashboard.server:create_app_from_env",
            factory=True,
            host=ns.host,
            port=ns.port,
            reload=True,
            reload_dirs=[str(Path(pipelines_v2.__file__).resolve().parent)],
        )
        return 0

    from pipelines_v2.dashboard.server import create_app

    app = create_app(**kwargs)
    uvicorn.run(app, host=ns.host, port=ns.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
