"""Tests for McpToolbox against a REAL MCP server process (tests/fake_mcp_server.py)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from voice import mcp_tools

SERVER = Path(__file__).with_name("fake_mcp_server.py")


@pytest.fixture(scope="module")
def box():
    toolbox = mcp_tools.McpToolbox(sys.executable, [str(SERVER)], name="fake").start()
    yield toolbox
    toolbox.close()


def test_tools_are_discovered(box):
    assert box.tool_names == ["application_stats", "list_applications",
                              "update_application_status"]


def test_declarations_for_gemini(box):
    decls = {d.name: d for d in box.declarations()[0].function_declarations}
    schema = decls["update_application_status"].parameters_json_schema
    assert schema["required"] == ["job_id", "status"]
    assert schema["properties"]["job_id"]["type"] == "integer"
    assert "title" not in str(schema)                       # cleaned for Gemini
    assert "Change one application" in decls["update_application_status"].description


def test_calls_return_plain_dicts(box):
    assert box.call("application_stats", {}) == {"found": 1}          # dict result
    assert box.call("list_applications", {}) == {"result": [{"id": 1, "status": "found"}]}
    assert box.call("update_application_status", {"job_id": 1, "status": "applied"}) == \
        {"result": "Job #1 is now 'applied'."}
    assert box.call("application_stats", {}) == {"applied": 1}        # state really changed


def test_errors_never_raise(box):
    # MCP 1.x includes the server's message; 2.x only says "Error executing tool ..."
    error = box.call("update_application_status", {"job_id": 99, "status": "x"})["error"]
    assert "no job with id 99" in error or "update_application_status" in error
    assert box.call("teleport", {}) == {"error": "Unknown tool 'teleport'."}
    assert "error" in box.call("update_application_status", {"job_id": "abc"})


def test_closed_toolbox_reports_not_connected():
    toolbox = mcp_tools.McpToolbox(sys.executable, [str(SERVER)], name="short").start()
    toolbox.close()
    assert toolbox.call("application_stats", {}) == {"error": "Not connected to 'short'."}


def test_bad_server_fails_clearly():
    toolbox = mcp_tools.McpToolbox(sys.executable, ["-c", "import sys; sys.exit(3)"], name="broken")
    with pytest.raises((RuntimeError, TimeoutError)):
        toolbox.start(wait=20)


# ------------------------------------------------------------ helpers
def test_clean_schema_removes_titles_everywhere():
    raw = {"title": "X", "type": "object",
           "properties": {"a": {"title": "A", "type": "string"}}, "anyOf": [{"title": "t"}]}
    assert mcp_tools.clean_schema(raw) == {"type": "object", "properties": {"a": {"type": "string"}},
                                           "anyOf": [{}]}


@pytest.mark.parametrize("result, expected", [
    (SimpleNamespace(content=[SimpleNamespace(text='{"a": 1}')], is_error=False,
                     structured_content=None), {"a": 1}),
    (SimpleNamespace(content=[SimpleNamespace(text="[1, 2]")], is_error=False,
                     structured_content=None), {"result": [1, 2]}),
    (SimpleNamespace(content=[SimpleNamespace(text="plain words")], is_error=False,
                     structured_content=None), {"result": "plain words"}),
    (SimpleNamespace(content=[SimpleNamespace(text="boom")], is_error=True,
                     structured_content=None), {"error": "boom"}),
    (SimpleNamespace(content=[], isError=False, structuredContent={"result": 5}),
     {"result": 5}),                                         # older camelCase fields
    (SimpleNamespace(content=[], is_error=False, structured_content=None), {"result": None}),
])
def test_result_to_dict(result, expected):
    assert mcp_tools.result_to_dict(result) == expected


def test_python_in_venv(tmp_path):
    with pytest.raises(FileNotFoundError):
        mcp_tools.python_in_venv(str(tmp_path))
    exe = tmp_path / ".venv" / "Scripts" / "python.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    assert mcp_tools.python_in_venv(str(tmp_path)) == str(exe)


def test_server_stderr_goes_to_a_file_and_is_shown_live(tmp_path):
    """The server's stderr is a FILE (Windows-safe), and new lines are passed on live."""
    import time
    shown = []
    log_file = tmp_path / "logs" / "server.log"
    with mcp_tools.McpToolbox(sys.executable, [str(SERVER)], name="fake",
                              errlog_path=str(log_file), on_server_log=shown.append) as box:
        box.call("application_stats", {})
        for _ in range(25):                     # the tail thread polls every 0.2 s
            if shown:
                break
            time.sleep(0.2)
    assert log_file.exists()
    assert any("fake server:" in line for line in shown)
    assert not any("Processing request" in line for line in shown)  # MCP chatter filtered
