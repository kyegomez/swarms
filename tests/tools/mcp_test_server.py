"""
Real MCP server used by the MCPManager test suite.

Started as a subprocess by ``tests/tools/test_mcp_manager.py``. It speaks the
actual MCP protocol over streamable HTTP (no mocks) and can require an API key
so authentication can be exercised end to end.

Usage:
    python mcp_test_server.py <port> <profile>

Profiles:
    open        no authentication
    apikey      requires "X-API-Key: test-key-123"
    bearer      requires "Authorization: Bearer test-token-abc"
"""

import sys

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

try:
    # mcp 1.x
    from mcp.server.fastmcp import FastMCP

    def _build_server(port: int):
        return FastMCP(
            "swarms-test-server", host="127.0.0.1", port=port
        )

except ImportError:
    # 2.x renamed FastMCP to MCPServer and moved the transport settings
    # off the constructor; uvicorn binds the port here either way.
    from mcp.server.mcpserver import MCPServer

    def _build_server(port: int):
        return MCPServer("swarms-test-server")


API_KEY = "test-key-123"
BEARER_TOKEN = "test-token-abc"


def build_app(profile: str, port: int):
    mcp = _build_server(port)

    @mcp.tool()
    def add(a: int, b: int) -> int:
        """Add two numbers together."""
        return a + b

    @mcp.tool()
    def greet(name: str) -> str:
        """Greet someone by name."""
        return f"Hello, {name}!"

    @mcp.tool()
    def boom() -> str:
        """Always raises, so error handling can be tested."""
        raise ValueError("intentional tool failure")

    # A tool unique to this port, used to verify multi-server routing.
    @mcp.tool()
    def whoami() -> str:
        """Return the identity of this server instance."""
        return f"server-{port}"

    app = mcp.streamable_http_app()

    if profile != "open":

        async def require_auth(request, call_next):
            if profile == "apikey":
                ok = request.headers.get("x-api-key") == API_KEY
            else:
                ok = (
                    request.headers.get("authorization")
                    == f"Bearer {BEARER_TOKEN}"
                )
            if not ok:
                return JSONResponse(
                    {"error": "unauthorized"}, status_code=401
                )
            return await call_next(request)

        app.add_middleware(BaseHTTPMiddleware, dispatch=require_auth)

    return app


if __name__ == "__main__":
    port = int(sys.argv[1])
    profile = sys.argv[2] if len(sys.argv) > 2 else "open"

    import uvicorn

    uvicorn.run(
        build_app(profile, port),
        host="127.0.0.1",
        port=port,
        log_level="error",
    )
