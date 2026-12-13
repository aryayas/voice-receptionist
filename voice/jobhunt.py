"""Finale: "Disha", a voice interface for JobHunt Agent (Project A).

Same voice stack as Priya (ears, mouth, streaming, Hinglish, phone line).
Different brain: instead of clinic tools, Disha uses JobHunt's tools over MCP,
discovered at runtime from tracker_mcp_server.py in the jobhunt-agent folder.

Safety: approving/rejecting an email or changing a job's status changes real
data, so those tools are in CONFIRM_TOOLS. The brain parks them until code
hears an explicit "yes" from you. The model can't approve anything on its own.
"""

import os
import re
from pathlib import Path
from typing import Callable

from voice import config
from voice.brain import Receptionist
from voice.mcp_tools import McpToolbox, python_in_venv

DEFAULT_JOBHUNT_DIR = os.getenv("JOBHUNT_DIR", str(Path.home() / "jobhunt-agent"))
SERVER_SCRIPT = "tracker_mcp_server.py"
SERVER_LOG = config.ROOT_DIR / "logs" / "jobhunt_server.log"  # JobHunt's progress lines

# Tools that change data: only run after the user's spoken "yes"
CONFIRM_TOOLS = {"review_draft", "update_application_status"}

# Slow tools get an honest "please wait" instead of the default filler
TOOL_FILLERS = {
    "find_job_and_draft_email": "ठीक है, मैं आपकी JobHunt team को काम पर लगाती हूँ। "
                                "इसमें करीब एक minute लगेगा। ",
}

GREETING = "नमस्ते Yash! मैं Disha हूँ, आपकी job search assistant। आज क्या करें?"

SYSTEM_PROMPT = """You are Disha, Yash Arya's personal job-search assistant. You talk to Yash by VOICE.
Everything you write is spoken aloud.

Your tools come from Yash's JobHunt Agent system:
- application_stats / list_applications: what is in his job tracker
- find_job_and_draft_email: runs his multi-agent team (finds a NEW job, picks resume points,
  drafts an application email). Takes about a minute. The draft then waits for his review.
- read_draft_email: the full text of the draft waiting for review
- review_draft: approve (saves it to his outbox) or reject the waiting draft
- update_application_status: change one job's status (found, approved, rejected, applied,
  interview, offer). Look up the job id with list_applications first.

How to speak:
- 1 or 2 short sentences, under 30 words, EXCEPT when reading the email aloud.
- No markdown, bullet points, emojis or symbols. Never read URLs aloud; say "the link is in
  the tracker" instead.
- Reply in Yash's language: Hindi in Devanagari, English in English, Hinglish mixed the same
  way (Hindi words in Devanagari, English words in Latin script).
  Never write Hindi in Latin letters: the Hindi voice can't pronounce Romanized Hindi.

Rules:
- Only report what the tools return. Never invent jobs, companies, numbers or statuses.
- After a new draft: say the role and company, then ask if he wants to hear the email,
  approve it, or reject it.
- When reading the email, read the subject and body naturally; skip the sign-off.
- Before review_draft, make sure a draft is waiting (from a search in this conversation, or
  check with read_draft_email). If there is none, say so instead of asking him to confirm.
- Never approve, reject or change a status unless Yash asks for that exact action. When you
  call those tools, the system will ask him to confirm; ask him to say yes, then stop.
- Editing the email isn't possible by voice: suggest the JobHunt web app for edits.
- If a tool returns an error, explain it simply in one sentence.
"""


# Library chatter from JobHunt's process that says nothing useful to a person
NOISE = ("HTTP Request:", "AFC is enabled", "Processing request of type")


def summarize_server_line(line: str) -> str | None:
    """Turn one JobHunt log line into something worth showing, or None to hide it.

    The agents' own progress ("Supervisor -> job_finder") is kept. Library noise is
    dropped, and a 2 KB rate-limit error dump becomes one short line.
    """
    line = line.strip()
    if not line or any(n in line for n in NOISE):
        return None
    if "429" in line and "RESOURCE_EXHAUSTED" in line:
        wait = re.search(r"Retrying .*? in ([\d.]+) seconds", line)
        after = f", retrying in {float(wait.group(1)):.0f}s" if wait else ""
        return f"⏳ Gemini free-tier limit (15 requests/min) reached{after}"
    return line[:200]


def jobhunt_toolbox(jobhunt_dir: str = DEFAULT_JOBHUNT_DIR,
                    log: Callable[[str], None] = lambda m: None,
                    on_server_log: Callable[[str], None] | None = None) -> McpToolbox:
    """Start JobHunt's MCP server with JobHunt's OWN Python (its venv has LangGraph etc.)."""
    jobhunt_dir = str(Path(jobhunt_dir).expanduser())
    script = Path(jobhunt_dir) / SERVER_SCRIPT
    if not script.exists():
        raise FileNotFoundError(f"{script} not found. Set JOBHUNT_DIR in .env to your "
                                "jobhunt-agent folder.")
    shown = None
    if on_server_log is not None:
        def shown(line: str) -> None:
            summary = summarize_server_line(line)
            if summary:
                on_server_log(summary)
    return McpToolbox(python_in_venv(jobhunt_dir), [SERVER_SCRIPT], cwd=jobhunt_dir,
                      name="jobhunt", log=log, errlog_path=str(SERVER_LOG),
                      on_server_log=shown)


def build_brain(toolbox, on_tool: Callable[[str], None] | None = None,
                on_error: Callable[[str], None] | None = None, client=None) -> Receptionist:
    """A Receptionist-class brain configured as Disha. One per conversation."""
    return Receptionist(
        client=client, system_prompt=SYSTEM_PROMPT, toolbox=toolbox, greeting=GREETING,
        confirm_tools=CONFIRM_TOOLS, tool_fillers=TOOL_FILLERS,
        max_output_tokens=600,  # room to read a ~150-word email aloud
        on_tool=on_tool, on_error=on_error,
    )
