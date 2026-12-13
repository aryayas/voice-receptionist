"""Tests for phone audio (G.711 mu-law, 8 kHz) and Twilio message helpers."""

import base64
import json

import numpy as np
import pytest

from voice import telephony as tel


def tone(freq, seconds=1.0, rate=8000, amp=0.5):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ------------------------------------------------------------ mu-law
def test_mulaw_standard_values():
    # G.711: silence = 0xFF, full positive = 0x80, full negative = 0x00
    assert tel.mulaw_encode(np.array([0.0, 1.0, -1.0], np.float32)) == bytes([0xFF, 0x80, 0x00])


def test_mulaw_roundtrip_quality():
    x = tone(440)
    y = tel.mulaw_decode(tel.mulaw_encode(x))
    snr_db = 10 * np.log10(np.sum(x ** 2) / np.sum((x - y) ** 2))
    assert len(tel.mulaw_encode(x)) == len(x)      # 1 byte per sample
    assert snr_db > 30                             # telephone quality


def test_mulaw_keeps_quiet_sounds_relatively_precise():
    """The point of the log scale: small signals get small absolute errors."""
    quiet, loud = tone(300, amp=0.01), tone(300, amp=0.9)
    err_quiet = np.max(np.abs(quiet - tel.mulaw_decode(tel.mulaw_encode(quiet))))
    err_loud = np.max(np.abs(loud - tel.mulaw_decode(tel.mulaw_encode(loud))))
    assert err_quiet < err_loud / 10


# ------------------------------------------------------------ resampling
def test_downsampling_filters_out_aliasing():
    hi = tone(6000, rate=24000)          # can't exist at 8 kHz: must be removed
    lo = tone(1000, rate=24000)          # speech band: must survive
    assert np.std(tel.resample(hi, 24000, 8000)) < 0.02
    assert np.std(tel.resample(lo, 24000, 8000)) > 0.3


def test_resample_lengths():
    assert len(tel.resample(tone(300, rate=24000), 24000, 8000)) == 8000
    assert len(tel.resample(tone(300, rate=8000), 8000, 16000)) == 16000


def test_to_and_from_phone():
    data = tel.to_phone(tone(500, rate=24000), 24000)
    assert len(data) == 8000
    back = tel.from_phone(data, to_rate=16000)
    assert len(back) == 16000 and back.dtype == np.float32


def test_frames_are_20ms_and_padded_with_silence():
    out = tel.frames(b"\x10" * 400)
    assert [len(f) for f in out] == [160, 160, 160]
    assert out[-1][-1] == 0xFF
    assert tel.frames(b"") == []


# ------------------------------------------------------------ Twilio messages
def test_outbound_messages():
    media = json.loads(tel.media_message("MZ1", b"\x01\x02"))
    assert media == {"event": "media", "streamSid": "MZ1",
                     "media": {"payload": base64.b64encode(b"\x01\x02").decode()}}
    assert json.loads(tel.mark_message("MZ1", "say-1"))["mark"] == {"name": "say-1"}
    assert json.loads(tel.clear_message("MZ1")) == {"event": "clear", "streamSid": "MZ1"}


def test_parse_twilio_start():
    msg = json.dumps({"event": "start", "streamSid": "MZ9", "start": {
        "streamSid": "MZ9", "callSid": "CA1", "customParameters": {"token": "abc"},
        "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}}})
    parsed = tel.parse_message(msg)
    assert parsed["stream_sid"] == "MZ9" and parsed["params"] == {"token": "abc"}
    assert parsed["format"]["sampleRate"] == 8000


@pytest.mark.parametrize("raw, expected", [
    ({"event": "media", "media": {"track": "inbound", "payload": base64.b64encode(b"hi").decode()}},
     {"event": "media", "audio": b"hi"}),
    ({"event": "media", "media": {"track": "outbound", "payload": ""}}, {"event": "ignored"}),
    ({"event": "mark", "mark": {"name": "say-3"}}, {"event": "mark", "name": "say-3"}),
    ({"event": "dtmf", "dtmf": {"digit": "5"}}, {"event": "dtmf", "digit": "5"}),
    ({"event": "stop"}, {"event": "stop"}),
    ({}, {"event": "unknown"}),
])
def test_parse_other_messages(raw, expected):
    assert tel.parse_message(json.dumps(raw)) == expected


def test_twiml_escapes_values():
    xml = tel.twiml_connect_stream("wss://x.example/media", token='a"b', caller="<1>")
    assert '<Stream url="wss://x.example/media">' in xml
    assert "&lt;1&gt;" in xml and "<Connect>" in xml
