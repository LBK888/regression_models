#!/usr/bin/env python3
"""MCP (Model Context Protocol) server for AI agents, over stdio.

Register with an MCP client, for example in .mcp.json:

    {"mcpServers": {"regression-models": {
        "command": ".venv/Scripts/python.exe", "args": ["mcp_server.py"]}}}

See .claude/skills/regression-models/SKILL.md for what the tools do.
"""

import multiprocessing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from agent.mcp_server import main

    sys.exit(main())
