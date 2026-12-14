"""Entry point for the OneComp MCP server: ``python -m onecomp.mcp``.

Starts an MCP server on stdio (newline-delimited JSON-RPC 2.0) exposing
the OneComp tools: estimate_memory, recommend_recipe, quantize, and
evaluate.

Copyright 2025-2026 Fujitsu Ltd.

Author: Yuma Ichikawa
"""

import argparse
import os
from pathlib import Path


def main(argv=None):
    """Run the MCP server on stdio until stdin is closed."""
    parser = argparse.ArgumentParser(description="OneComp MCP stdio server")
    parser.add_argument(
        "--protocol",
        choices=("auto", "modern", "legacy"),
        default="auto",
        help="auto accepts initialized legacy and stateless modern requests",
    )
    parser.add_argument(
        "--allow-unauthenticated-sessions",
        action="store_true",
        help="compatibility mode: permit compaction session IDs without a token",
    )
    parser.add_argument(
        "--compaction-only",
        action="store_true",
        help="serve dependency-free formal compaction tools without loading model tooling",
    )
    parser.add_argument(
        "--wal-root",
        type=Path,
        help=(
            "confine persistent compaction archives below this server-owned directory "
            "(default: $ONECOMP_MCP_WAL_ROOT, else ~/.cache/onecomp/arc-mcp)"
        ),
    )
    parser.add_argument(
        "--tenant",
        default=os.environ.get("ONECOMP_MCP_TENANT") or None,
        help=(
            "serve compaction sessions of this tenant only and refuse calls that name "
            "another (default: $ONECOMP_MCP_TENANT; unset, a call's tenant_id is trusted)"
        ),
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=0,
        help="most compaction sessions open at once (default: 0 = unlimited)",
    )
    parser.add_argument(
        "--summary-key-path",
        type=Path,
        help=(
            "keep the key under which resumed compaction sessions trust their earlier "
            "summaries in this file, created on first use and readable by its owner "
            "only (default: a key private to this process)"
        ),
    )
    arguments = parser.parse_args(argv)
    if arguments.max_sessions < 0:
        parser.error("--max-sessions must be 0 (unlimited) or a positive integer")
    if arguments.tenant is not None:
        from .session_registry import validate_tenant  # pylint: disable=import-outside-toplevel

        try:
            validate_tenant(arguments.tenant, "--tenant")
        except ValueError as exc:
            parser.error(str(exc))
    # JSON-RPC over stdio is UTF-8 with LF framing whatever the locale says.
    from ..compaction.stdio import use_utf8_stdio  # pylint: disable=import-outside-toplevel

    use_utf8_stdio()

    if arguments.wal_root is not None:
        wal_root = arguments.wal_root.expanduser().resolve()
        existed = wal_root.exists()
        if existed and not wal_root.is_dir():
            parser.error(f"--wal-root is not a directory: {wal_root}")
        try:
            wal_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            parser.error(f"cannot create --wal-root {wal_root}: {exc}")
        if not existed:
            try:
                os.chmod(wal_root, 0o700)
            except OSError:
                pass
        os.environ["ONECOMP_MCP_WAL_ROOT"] = str(wal_root)

    summary_key_path = None
    if arguments.summary_key_path is not None:
        from ..compaction.config import (  # pylint: disable=import-outside-toplevel
            load_summary_key,
        )

        summary_key_path = str(arguments.summary_key_path.expanduser().resolve())
        try:
            load_summary_key(summary_key_path)
        except (OSError, ValueError) as exc:
            parser.error(f"--summary-key-path: {exc}")

    # Parse first so ``--help`` remains dependency-free. Model tooling is loaded
    # only for the full server; the compaction-only path imports no torch,
    # transformers, model, or accelerator package.
    from .compaction_tools import (  # pylint: disable=import-outside-toplevel
        build_compaction_tools,
        close_all_sessions,
        set_session_limit,
    )
    from .modern_protocol import (  # pylint: disable=import-outside-toplevel
        CompatibleMCPServer,
        ModernMCPServer,
    )
    from .protocol import MCPServer  # pylint: disable=import-outside-toplevel

    server_class = {
        "auto": CompatibleMCPServer,
        "modern": ModernMCPServer,
        "legacy": MCPServer,
    }[arguments.protocol]
    if arguments.compaction_only:
        tools = build_compaction_tools(
            require_session_token=not arguments.allow_unauthenticated_sessions,
            profile="formal-v1",
            tenant=arguments.tenant,
            summary_key_path=summary_key_path,
        )
    else:
        from .tools import build_tools  # pylint: disable=import-outside-toplevel

        tools = build_tools(
            require_session_token=not arguments.allow_unauthenticated_sessions,
            compaction_profile="formal-v1",
            compaction_tenant=arguments.tenant,
            compaction_summary_key_path=summary_key_path,
        )
    set_session_limit(arguments.max_sessions)
    server = server_class(tools=tools)
    try:
        server.serve_forever()
    finally:
        close_all_sessions()


if __name__ == "__main__":
    main()
