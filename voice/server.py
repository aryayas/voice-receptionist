"""The phone server: Twilio (or the browser dialer) connects here.

    POST /twilio/voice   Twilio asks "a call came in, what do I do?"
                         We answer with TwiML: "stream the audio to wss://.../media"
    WS   /media          The call's audio, both ways, in Twilio's message format
    GET  /               The browser dialer: call Priya from any phone or laptop browser
    GET  /health         Is the server up, and how many calls are active?

Security (the server is on the public internet!):
- Browser calls must send the PHONE_PIN from .env.
- Twilio calls are proven genuine with Twilio's request signature (HMAC-SHA1
  of the URL + form fields, keyed with your auth token). Our TwiML then hands
  the stream a ONE-TIME token, so the WebSocket can't be used without a real call.
"""

import asyncio
import base64
import html
import hashlib
import hmac
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qsl

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response

from voice import telephony
from voice.phone import PhoneLine

STATIC_DIR = Path(__file__).resolve().parent / "static"
PRIYA_BRANDING = {"NAME": "Priya", "ORG": "Sharma Dental Clinic",
                  "TAGLINE": "Talk to Priya, the AI receptionist. Hindi, English or Hinglish."}
TOKEN_TTL_SECONDS = 60


@dataclass
class Settings:
    pin: str = field(default_factory=lambda: os.getenv("PHONE_PIN", ""))
    twilio_auth_token: str = field(default_factory=lambda: os.getenv("TWILIO_AUTH_TOKEN", ""))
    public_url: str = field(default_factory=lambda: os.getenv("PUBLIC_URL", "").rstrip("/"))
    max_calls: int = field(default_factory=lambda: int(os.getenv("MAX_CALLS", "2")))


# ---------------------------------------------------------- Twilio signatures
def twilio_signature(auth_token: str, url: str, params: dict) -> str:
    """Twilio's algorithm: URL + each POST field (sorted by name) as name+value, HMAC-SHA1, base64."""
    payload = url + "".join(f"{k}{params[k]}" for k in sorted(params))
    digest = hmac.new(auth_token.encode(), payload.encode("utf-8"), hashlib.sha1).digest()
    return base64.b64encode(digest).decode()


def is_valid_twilio_request(auth_token: str, url: str, params: dict, signature: str) -> bool:
    expected = twilio_signature(auth_token, url, params)
    return hmac.compare_digest(expected, signature or "")  # constant time: no timing leaks


class CallTokens:
    """One-time tokens: handed out in TwiML, accepted once by the WebSocket."""

    def __init__(self, ttl: float = TOKEN_TTL_SECONDS):
        self.ttl = ttl
        self._tokens: dict[str, float] = {}
        self._lock = threading.Lock()

    def issue(self) -> str:
        token = secrets.token_urlsafe(16)
        with self._lock:
            now = time.monotonic()
            self._tokens = {t: exp for t, exp in self._tokens.items() if exp > now}
            self._tokens[token] = now + self.ttl
        return token

    def redeem(self, token: str) -> bool:
        with self._lock:
            expiry = self._tokens.pop(token or "", None)
        return expiry is not None and expiry > time.monotonic()


# ---------------------------------------------------------------- the app
def create_app(run_call: Callable[[PhoneLine], None], settings: Settings | None = None,
               log: Callable[[str], None] = print, branding: dict | None = None) -> FastAPI:
    """run_call(line) runs one whole call in a background thread (blocking is fine there)."""
    settings = settings or Settings()
    tokens = CallTokens()
    state = {"active": 0, "total": 0}
    state_lock = threading.Lock()
    app = FastAPI(title="Priya - AI Voice Receptionist")

    def public_base(request: Request) -> str:
        if settings.public_url:
            return settings.public_url
        # Behind a tunnel, the original host/scheme arrive in X-Forwarded-* headers
        host = request.headers.get("x-forwarded-host") or request.headers.get("host", "localhost")
        scheme = request.headers.get("x-forwarded-proto") or request.url.scheme
        return f"{scheme}://{host}"

    @app.get("/health")
    def health():
        return {"status": "ok", "active_calls": state["active"], "total_calls": state["total"],
                "pin_required": bool(settings.pin), "twilio_verified": bool(settings.twilio_auth_token)}

    @app.get("/", response_class=HTMLResponse)
    def dialer():
        page = (STATIC_DIR / "phone.html").read_text(encoding="utf-8")
        for key, value in (branding or PRIYA_BRANDING).items():
            page = page.replace("{{" + key + "}}", html.escape(value))
        return page

    @app.post("/twilio/voice")
    async def twilio_voice(request: Request):
        # Twilio posts application/x-www-form-urlencoded ("From=%2B91...&CallSid=CA...").
        # Parsed with the standard library, so no python-multipart dependency is needed.
        body = (await request.body()).decode("utf-8")
        form = dict(parse_qsl(body, keep_blank_values=True))
        base = public_base(request)
        if settings.twilio_auth_token:
            url = base + request.url.path
            if not is_valid_twilio_request(settings.twilio_auth_token, url, form,
                                           request.headers.get("x-twilio-signature", "")):
                log("rejected /twilio/voice: bad signature")
                return Response("Forbidden", status_code=403)
        else:
            log("WARNING: TWILIO_AUTH_TOKEN not set - accepting unsigned webhook (dev only)")
        ws_url = base.replace("https://", "wss://").replace("http://", "ws://") + "/media"
        twiml = telephony.twiml_connect_stream(ws_url, token=tokens.issue(),
                                               caller=str(form.get("From", "")))
        return Response(twiml, media_type="application/xml")

    @app.websocket("/media")
    async def media(ws: WebSocket):
        await ws.accept()
        loop = asyncio.get_running_loop()
        outbox: asyncio.Queue = asyncio.Queue()

        def send(text: str | None) -> None:  # called from the call's thread
            loop.call_soon_threadsafe(outbox.put_nowait, text)

        async def sender():
            while (text := await outbox.get()) is not None:
                await ws.send_text(text)
            await ws.close()  # None = we hung up

        sender_task = asyncio.create_task(sender())
        line: PhoneLine | None = None
        counted = False
        try:
            while True:
                msg = telephony.parse_message(await ws.receive_text())
                event = msg["event"]
                if event == "start" and line is None:
                    params = msg["params"]
                    is_web = msg["stream_sid"].startswith("web-")
                    allowed = (tokens.redeem(params.get("token", "")) if not is_web
                               else (not settings.pin or params.get("pin") == settings.pin))
                    if not allowed:
                        log(f"rejected call {msg['stream_sid']}: bad {'pin' if is_web else 'token'}")
                        if is_web:
                            await ws.send_text('{"event": "error", "message": "Wrong PIN"}')
                        break
                    with state_lock:
                        if state["active"] >= settings.max_calls:
                            busy = True
                        else:
                            busy = False
                            state["active"] += 1
                            state["total"] += 1
                            counted = True
                    if busy:
                        log("rejected call: all lines busy")
                        if is_web:
                            await ws.send_text('{"event": "error", "message": "All lines busy"}')
                        break
                    line = PhoneLine(send, msg["stream_sid"], end_call=lambda: send(None),
                                     is_web=is_web)
                    log(f"call started {msg['stream_sid']} ({'browser' if is_web else 'phone'})")
                    threading.Thread(target=run_call, args=(line,), daemon=True).start()
                elif event == "media" and line is not None:
                    line.receive_audio(msg["audio"])
                elif event == "mark" and line is not None:
                    line.receive_mark(msg["name"])
                elif event == "stop":
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass  # caller hung up, or we closed the socket after goodbye
        finally:
            if line is not None:
                line.hang_up()
                log(f"call ended {line.stream_sid}")
            if counted:
                with state_lock:
                    state["active"] -= 1
            sender_task.cancel()

    return app
