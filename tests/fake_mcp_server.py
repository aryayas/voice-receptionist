"""A tiny REAL MCP server for tests (started as a subprocess over stdio).

Works with both MCP 1.x (FastMCP) and 2.x (MCPServer), like the real JobHunt server.
"""
try:
    from mcp.server.fastmcp import FastMCP as Server          # MCP 1.x
except ImportError:
    from mcp.server.mcpserver import MCPServer as Server      # MCP 2.x

server = Server("fake-jobhunt")
STATUS = {1: "found"}


@server.tool()
def application_stats() -> dict:
    """Count applications by status."""
    counts: dict = {}
    for s in STATUS.values():
        counts[s] = counts.get(s, 0) + 1
    return counts


@server.tool()
def list_applications(status: str = "") -> list[dict]:
    """List applications.

    Args:
        status: optional filter
    """
    return [{"id": i, "status": s} for i, s in STATUS.items() if not status or s == status]


@server.tool()
def update_application_status(job_id: int, status: str) -> str:
    """Change one application's status.

    Args:
        job_id: the job id
        status: the new status
    """
    if job_id not in STATUS:
        raise ValueError(f"no job with id {job_id}")
    STATUS[job_id] = status
    return f"Job #{job_id} is now '{status}'."


if __name__ == "__main__":
    print("fake server: this goes to stdout BEFORE run() and must not break anything",
          file=__import__("sys").stderr)
    server.run()
