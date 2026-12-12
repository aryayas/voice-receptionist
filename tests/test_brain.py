"""Tests for the receptionist brain with a FAKE Gemini client."""

from types import SimpleNamespace

import pytest

from voice import brain


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(text=self.replies.pop(0))


def roles_and_texts(contents):
    return [(c.role, c.parts[0].text) for c in contents]


def test_reply_sends_system_prompt_and_history():
    client = FakeClient(["जी, कल शाम 5 बजे का slot note कर लिया है।"])
    r = brain.Receptionist(model="m", client=client)
    reply = r.reply("Kal shaam 5 baje appointment chahiye")
    req = client.requests[0]
    assert req["config"].system_instruction == brain.SYSTEM_PROMPT
    assert roles_and_texts(req["contents"]) == [("user", "Kal shaam 5 baje appointment chahiye")]
    assert reply.text.startswith("जी")
    assert r.history[-1] == {"role": "model", "text": reply.text}


def test_memory_second_turn_includes_first():
    client = FakeClient(["Sure, what's your name?", "Thanks Yash, noted."])
    r = brain.Receptionist(client=client)
    r.reply("I want a cleaning")
    r.reply("My name is Yash")
    sent = roles_and_texts(client.requests[1]["contents"])
    assert sent == [("user", "I want a cleaning"), ("model", "Sure, what's your name?"),
                    ("user", "My name is Yash")]


def test_greeting_is_kept_with_placeholder_user_turn():
    client = FakeClient(["Hello!"])
    r = brain.Receptionist(client=client)
    assert r.greeting() == brain.GREETING
    r.reply("Hi")
    sent = roles_and_texts(client.requests[0]["contents"])
    assert sent[0] == ("user", brain.CALL_CONNECTED)
    assert sent[1] == ("model", brain.GREETING)
    assert sent[2] == ("user", "Hi")


def test_history_is_trimmed():
    client = FakeClient([f"reply {i}" for i in range(6)])
    r = brain.Receptionist(client=client, max_turns=2)
    for i in range(6):
        r.reply(f"msg {i}")
    sent = client.requests[-1]["contents"]
    # last 4 messages start with an orphan model reply, which is dropped:
    # [user msg 4, model reply 4, user msg 5]
    assert len(sent) == 3
    assert sent[-1].parts[0].text == "msg 5"
    assert all("msg 0" != c.parts[0].text for c in sent)


def test_empty_model_reply_uses_fallback():
    r = brain.Receptionist(client=FakeClient([""]))
    assert r.reply("hello").text == brain.FALLBACK_REPLY


def test_empty_user_text_raises_without_calling_api():
    client = FakeClient([])
    with pytest.raises(ValueError):
        brain.Receptionist(client=client).reply("   ")
    assert client.requests == []


def test_markdown_is_removed_from_replies():
    r = brain.Receptionist(client=FakeClient(["**Cleaning** costs\n- 1200 rupees #best"]))
    assert r.reply("price?").text == "Cleaning costs 1200 rupees best"


@pytest.mark.parametrize("raw, clean", [
    ("Hello *there*", "Hello there"),
    ("- one\n- two", "one two"),
    ("  lots   of\n\nspace ", "lots of space"),
    (None, ""),
])
def test_clean_for_speech(raw, clean):
    assert brain.clean_for_speech(raw) == clean


def test_reset_clears_memory():
    r = brain.Receptionist(client=FakeClient(["ok"]))
    r.reply("hi")
    r.reset()
    assert r.history == []


# ------------------------------------------------------------ streaming (B3)
class FakeStreamClient(FakeClient):
    def generate_content_stream(self, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        for piece in self.replies.pop(0):
            yield SimpleNamespace(text=piece)


def test_reply_stream_yields_chunks_and_saves_history():
    client = FakeStreamClient([["Ji, ", "**kal** 5 baje ", "note kar liya."]])
    r = brain.Receptionist(client=client)
    chunks = list(r.reply_stream("Kal 5 baje"))
    assert chunks == ["Ji, ", "**kal** 5 baje ", "note kar liya."]
    assert r.history[-1] == {"role": "model", "text": "Ji, kal 5 baje note kar liya."}
    assert client.requests[0]["config"].system_instruction == brain.SYSTEM_PROMPT


def test_reply_stream_empty_gives_fallback():
    r = brain.Receptionist(client=FakeStreamClient([[]]))
    assert list(r.reply_stream("hello")) == [brain.FALLBACK_REPLY]
    assert r.history[-1]["text"] == brain.FALLBACK_REPLY


def test_reply_stream_saves_partial_reply_if_stopped_early():
    r = brain.Receptionist(client=FakeStreamClient([["First part. ", "Second part."]]))
    stream = r.reply_stream("hi")
    next(stream)
    stream.close()  # e.g. playback crashed
    assert r.history[-1] == {"role": "model", "text": "First part."}


def test_mark_interrupted_annotates_last_reply():
    r = brain.Receptionist(client=FakeClient(["Root canal costs six thousand rupees."]))
    r.reply("price?")
    r.mark_interrupted()
    assert r.history[-1]["text"].endswith("[caller interrupted me here]")
    r.history.append({"role": "user", "text": "ok"})
    r.mark_interrupted()  # last message is the user's: nothing changes
    assert r.history[-1]["text"] == "ok"
