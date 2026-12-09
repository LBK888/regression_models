"""Interfaces for AI agents and scripts: a JSON command line and an MCP server.

``agent.api``        the operations, as plain functions returning JSON-ready dicts
``agent.cli``        ``python cli.py <command>`` — one JSON document on stdout
``agent.jobs``       background jobs (status / log / result files) for long runs
``agent.mcp_server`` ``python mcp_server.py`` — Model Context Protocol over stdio
"""
