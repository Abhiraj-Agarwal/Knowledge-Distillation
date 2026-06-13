# =============================================================================
# mcp_server/__init__.py
# =============================================================================
# PURPOSE:
#   Makes the `mcp_server` directory a Python package.
#
# MODULES INSIDE mcp_server/:
#   server.py  — FastMCP server exposing knowledge distillation tools as MCP resources
#
# WHAT IS MCP?
#   Model Context Protocol (MCP) is an open standard by Anthropic that lets
#   AI assistants (like Claude) safely and standardly interact with external
#   tools and data sources. An MCP server exposes:
#     - RESOURCES: Read-only data (model metrics, config)
#     - TOOLS:     Callable actions (generate text, compare models)
#
#   Once this server is running, you can connect it to Claude Desktop or
#   any MCP-compatible client and query your models directly from chat.
#
# HOW TO START THE SERVER:
#   python mcp_server/server.py
# =============================================================================
