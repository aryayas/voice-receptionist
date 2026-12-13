"""Tests for the Finale persona (Disha) and how it connects to JobHunt."""

import sys
from pathlib import Path

import pytest

from voice import brain, jobhunt


def test_disha_is_configured_safely():
    disha = jobhunt.build_brain(toolbox=object())
    assert disha.greeting() == jobhunt.GREETING
    assert disha.confirm_tools == {"review_draft", "update_application_status"}
    assert "find_job_and_draft_email" in disha.tool_fillers
    assert disha.max_output_tokens >= 600
    prompt = disha.system_prompt
    assert "Disha" in prompt and "Never read URLs" in prompt
    assert "Never write Hindi in Latin letters" in prompt
    assert "clinic" not in prompt.lower()                    # not Priya's job


def test_every_confirm_tool_is_a_write_tool():
    assert not {"list_applications", "application_stats", "read_draft_email",
                "find_job_and_draft_email"} & jobhunt.CONFIRM_TOOLS


def test_missing_jobhunt_folder_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="JOBHUNT_DIR"):
        jobhunt.jobhunt_toolbox(str(tmp_path))


def test_toolbox_uses_jobhunts_own_python(tmp_path):
    (tmp_path / jobhunt.SERVER_SCRIPT).write_text("")
    exe = tmp_path / ".venv" / "Scripts" / "python.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    box = jobhunt.jobhunt_toolbox(str(tmp_path))
    assert box.command == str(exe)                           # NOT our own venv's python
    assert box.args == [jobhunt.SERVER_SCRIPT] and box.cwd == str(tmp_path)


def test_disha_end_to_end_over_real_mcp():
    """Disha's brain + a real MCP server process; only Gemini is scripted."""
    from google.genai import types
    from voice.mcp_tools import McpToolbox

    def call(name, **args):
        return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(
            role="model", parts=[types.Part.from_function_call(name=name, args=args)]))])

    def text(t):
        return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(
            role="model", parts=[types.Part.from_text(text=t)]))])

    class Gemini:
        def __init__(self, script):
            self.script, self.models = list(script), self

        def generate_content(self, model, contents, config):
            return self.script.pop(0)

    server = Path(__file__).with_name("fake_mcp_server.py")
    with McpToolbox(sys.executable, [str(server)], name="fake") as box:
        disha = jobhunt.build_brain(box, client=Gemini([
            call("update_application_status", job_id=1, status="applied"),
            text("Job 1 को applied mark करूँ? हाँ बोलिए।"),
            text("Done."),
        ]))
        disha.reply("job 1 ko applied mark karo")
        assert box.call("application_stats", {}) == {"found": 1}      # not changed yet
        disha.reply("हाँ")
        assert box.call("application_stats", {}) == {"applied": 1}    # changed after yes


@pytest.mark.parametrize("line, shown", [
    ("🧭 Supervisor → job_finder   (No job yet.)", "🧭 Supervisor → job_finder   (No job yet.)"),
    ("   → NEW: AI Engineer @ FullStack (Remote, India)", "→ NEW: AI Engineer @ FullStack (Remote, India)"),
    ('HTTP Request: POST https://generativelanguage.googleapis.com/... "HTTP/1.1 200 OK"', None),
    ("AFC is enabled with max remote calls: 10.", None),
    ("Processing request of type CallToolRequest", None),
    ("", None),
    ("Retrying google.genai._api_client.BaseApiClient._request_once in 8.94 seconds as it raised "
     "ClientError: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, " + "x" * 2000,
     "⏳ Gemini free-tier limit (15 requests/min) reached, retrying in 9s"),
    ('HTTP/1.1 429 Too Many Requests 429 RESOURCE_EXHAUSTED', "⏳ Gemini free-tier limit (15 requests/min) reached"),
])
def test_server_log_lines_are_summarized(line, shown):
    assert jobhunt.summarize_server_line(line) == shown


def test_long_lines_are_cut():
    assert len(jobhunt.summarize_server_line("x" * 1000)) == 200


def test_prompt_checks_for_a_draft_before_review():
    assert "make sure a draft is waiting" in jobhunt.SYSTEM_PROMPT
