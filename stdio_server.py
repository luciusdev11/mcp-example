"""Launch the Round 2 MCP Server through the local stdio transport."""

from server import mcp


if __name__ == "__main__":
    # stdout is reserved for MCP JSON-RPC messages.
    mcp.run(transport="stdio")
