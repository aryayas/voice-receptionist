"""Telephone audio: the format phone networks use, and Twilio's message protocol.

Phone calls do NOT carry the 16 kHz float audio we've used so far. They carry:

    G.711 mu-law, 8000 samples/second, mono, 1 byte per sample

- 8 kHz: phone lines only carry roughly 300-3400 Hz (that's why calls sound
  "tinny"). 8000 samples/s is enough to capture up to 4000 Hz.
- mu-law: 8 bits per sample instead of 16, using a LOGARITHMIC scale. Quiet
  sounds get fine steps, loud sounds get coarse steps, which matches how
  human hearing works. Same quality as ~12-bit audio in half the bytes.

Twilio sends this audio over a WebSocket as JSON messages, 20 ms per message
(160 bytes), base64-encoded. We send our audio back the same way.

(Python's old `audioop` module did mu-law, but it was removed in Python 3.13,
so we implement the G.711 formula with numpy. It's about 20 lines.)
"""

import base64
import json

import numpy as np

PHONE_RATE = 8000
FRAME_MS = 20
FRAME_BYTES = PHONE_RATE * FRAME_MS // 1000  # 160 samples = 160 bytes per 20 ms

_BIAS = 0x84   # 132: added before encoding so small values land on the log curve
_CLIP = 32635


# ------------------------------------------------------------------ G.711 mu-law
def mulaw_encode(audio: np.ndarray) -> bytes:
    """float32 samples in [-1, 1] -> mu-law bytes (G.711)."""
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0
    pcm = pcm.astype(np.int32)
    sign = np.where(pcm < 0, 0x80, 0x00)
    magnitude = np.minimum(np.abs(pcm), _CLIP) + _BIAS
    # exponent = position of the highest set bit above bit 7 (0..7)
    exponent = np.floor(np.log2(magnitude)).astype(np.int32) - 7
    exponent = np.clip(exponent, 0, 7)
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    encoded = ~(sign | (exponent << 4) | mantissa) & 0xFF
    return encoded.astype(np.uint8).tobytes()


def mulaw_decode(data: bytes) -> np.ndarray:
    """mu-law bytes -> float32 samples in [-1, 1]."""
    u = ~np.frombuffer(data, dtype=np.uint8).astype(np.int32) & 0xFF
    sign = u & 0x80
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    magnitude = (((mantissa << 3) + _BIAS) << exponent) - _BIAS
    pcm = np.where(sign != 0, -magnitude, magnitude)
    return (pcm / 32768.0).astype(np.float32)


# ------------------------------------------------------------------ resampling
def _lowpass(audio: np.ndarray, cutoff: float, taps: int = 63) -> np.ndarray:
    """Windowed-sinc low-pass filter. cutoff is a fraction of the sample rate (0-0.5)."""
    n = np.arange(taps) - (taps - 1) / 2
    kernel = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
    kernel /= kernel.sum()
    return np.convolve(audio, kernel, mode="same").astype(np.float32)


def resample(audio: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Resample, low-pass filtering first when going DOWN in rate.

    Without the filter, sounds above the new limit (e.g. 6 kHz in 24 kHz TTS
    audio, going to 8 kHz phone audio) fold back as harsh noise: "aliasing".
    """
    audio = np.asarray(audio, dtype=np.float32)
    if from_rate == to_rate or len(audio) == 0:
        return audio
    if to_rate < from_rate:
        audio = _lowpass(audio, cutoff=0.45 * to_rate / from_rate)
    duration = len(audio) / from_rate
    n_out = int(round(duration * to_rate))
    old_t = np.arange(len(audio)) / from_rate
    new_t = np.arange(n_out) / to_rate
    return np.interp(new_t, old_t, audio).astype(np.float32)


def to_phone(audio: np.ndarray, sample_rate: int) -> bytes:
    """Any float audio -> 8 kHz mu-law bytes, ready for the phone line."""
    return mulaw_encode(resample(audio, sample_rate, PHONE_RATE))


def from_phone(data: bytes, to_rate: int = 16000) -> np.ndarray:
    """8 kHz mu-law bytes from the phone line -> float audio at `to_rate`."""
    return resample(mulaw_decode(data), PHONE_RATE, to_rate)


def frames(data: bytes, size: int = FRAME_BYTES) -> list[bytes]:
    """Split mu-law bytes into 20 ms frames (the last one is padded with silence)."""
    out = [data[i:i + size] for i in range(0, len(data), size)]
    if out and len(out[-1]) < size:
        out[-1] = out[-1] + bytes([0xFF]) * (size - len(out[-1]))  # 0xFF = mu-law silence
    return out


# ------------------------------------------------------- Twilio Media Streams
def media_message(stream_sid: str, payload: bytes) -> str:
    """Audio for Twilio to play to the caller."""
    return json.dumps({"event": "media", "streamSid": stream_sid,
                       "media": {"payload": base64.b64encode(payload).decode("ascii")}})


def mark_message(stream_sid: str, name: str) -> str:
    """A bookmark: Twilio echoes it back once the audio sent before it has PLAYED."""
    return json.dumps({"event": "mark", "streamSid": stream_sid, "mark": {"name": name}})


def clear_message(stream_sid: str) -> str:
    """Throw away audio Twilio has buffered but not played yet (used for barge-in)."""
    return json.dumps({"event": "clear", "streamSid": stream_sid})


def parse_message(text: str) -> dict:
    """Parse one message from Twilio into a simple dict.

    {"event": "start", "stream_sid": ..., "call_sid": ..., "params": {...}}
    {"event": "media", "audio": b"..."}          (inbound track only)
    {"event": "mark", "name": ...}
    {"event": "stop"} / {"event": "connected"} / {"event": "dtmf", "digit": ...}
    """
    msg = json.loads(text)
    event = msg.get("event", "")
    if event == "start":
        start = msg.get("start", {})
        return {"event": "start", "stream_sid": msg.get("streamSid") or start.get("streamSid"),
                "call_sid": start.get("callSid", ""), "params": start.get("customParameters", {}),
                "format": start.get("mediaFormat", {})}
    if event == "media":
        media = msg.get("media", {})
        if media.get("track", "inbound") != "inbound":
            return {"event": "ignored"}
        return {"event": "media", "audio": base64.b64decode(media.get("payload", ""))}
    if event == "mark":
        return {"event": "mark", "name": msg.get("mark", {}).get("name", "")}
    if event == "dtmf":
        return {"event": "dtmf", "digit": msg.get("dtmf", {}).get("digit", "")}
    return {"event": event or "unknown"}


def twiml_connect_stream(ws_url: str, **params: str) -> str:
    """TwiML that tells Twilio: connect this call's audio to our WebSocket, both ways."""
    from xml.sax.saxutils import quoteattr  # escapes quotes, <, & safely
    param_xml = "".join(f"<Parameter name={quoteattr(k)} value={quoteattr(str(v))}/>"
                        for k, v in params.items())
    return ('<?xml version="1.0" encoding="UTF-8"?>'
            f"<Response><Connect><Stream url={quoteattr(ws_url)}>{param_xml}</Stream></Connect></Response>")
