"""B1 setup check: proves every piece of the toolchain works on YOUR machine.

Run:
    python check_setup.py                 # everything (speaker + mic + Gemini)
    python check_setup.py --skip-audio    # no beep / no recording
    python check_setup.py --skip-gemini   # no API call
"""

import argparse
import importlib
import sys
import time

from voice import config

results: list[tuple[str, str, str]] = []  # (status, check, detail)


def record(status: str, check: str, detail: str = "") -> None:
    results.append((status, check, detail))
    print(f"  [{status}] {check}" + (f" -> {detail}" if detail else ""))


# ---------------------------------------------------------------- 1. Python
def check_python() -> None:
    print("\n1) Python")
    v = sys.version_info
    version = f"{v.major}.{v.minor}.{v.micro}"
    in_venv = sys.prefix != sys.base_prefix
    record("OK" if v >= (3, 11) else "FAIL", "Python version", version)
    record("OK" if in_venv else "WARN", "Running inside venv",
           sys.prefix if in_venv else "activate .venv first!")


# -------------------------------------------------------------- 2. Packages
PACKAGES = [
    ("google.genai", "google-genai"),
    ("dotenv", "python-dotenv"),
    ("numpy", "numpy"),
    ("sounddevice", "sounddevice"),
    ("soundfile", "soundfile"),
    ("faster_whisper", "faster-whisper"),
    ("edge_tts", "edge-tts"),
]


def check_packages() -> None:
    print("\n2) Packages")
    from importlib.metadata import PackageNotFoundError, version

    for module, dist in PACKAGES:
        try:
            importlib.import_module(module)
            try:
                ver = version(dist)
            except PackageNotFoundError:
                ver = "?"
            record("OK", dist, ver)
        except Exception as e:  # ImportError or a missing DLL (OSError)
            record("FAIL", dist, f"{type(e).__name__}: {e}")

    try:
        import soundfile as sf
        has_mp3 = "MP3" in sf.available_formats()
        record("OK" if has_mp3 else "WARN", "soundfile can read MP3",
               f"libsndfile {sf.__libsndfile_version__}")
    except Exception as e:
        record("FAIL", "soundfile can read MP3", str(e))


# ------------------------------------------------------------------ 3. .env
def check_env() -> None:
    print("\n3) Settings (.env)")
    env_file = config.ROOT_DIR / ".env"
    record("OK" if env_file.exists() else "FAIL", ".env file exists", str(env_file))
    try:
        key = config.get_gemini_key()
        record("OK", "GEMINI_API_KEY", config.mask(key))
    except config.ConfigError as e:
        record("FAIL", "GEMINI_API_KEY", str(e))
    record("OK", "GEMINI_MODEL", config.GEMINI_MODEL)
    record("OK", "Audio format", f"{config.SAMPLE_RATE} Hz, {config.CHANNELS} channel(s)")
    config.ensure_dirs()
    record("OK", "Audio folders", str(config.AUDIO_DIR))


# ----------------------------------------------------------------- 4. Audio
def check_audio() -> None:
    print("\n4) Audio hardware")
    try:
        import numpy as np
        import sounddevice as sd
        import soundfile as sf
    except Exception as e:
        record("FAIL", "Audio libraries", str(e))
        return

    # 4a. Devices
    try:
        in_idx, out_idx = sd.default.device
        in_name = sd.query_devices(in_idx)["name"]
        out_name = sd.query_devices(out_idx)["name"]
        record("OK", "Default microphone", f"#{in_idx} {in_name}")
        record("OK", "Default speaker", f"#{out_idx} {out_name}")
    except Exception as e:
        record("FAIL", "Audio devices", f"{e} (is a mic/speaker connected?)")
        return

    sr = config.SAMPLE_RATE

    # 4b. Speaker: generate a 440 Hz sine wave (the note A) and play it
    try:
        input("\n  Press Enter to play a 1-second beep...")
        t = np.linspace(0, 1.0, sr, endpoint=False)
        beep = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        sd.play(beep, sr)
        sd.wait()
        heard = input("  Did you hear the beep? [y/n]: ").strip().lower()
        record("OK" if heard.startswith("y") else "FAIL", "Speaker playback",
               "heard" if heard.startswith("y") else "check volume / output device")
    except Exception as e:
        record("FAIL", "Speaker playback", str(e))

    # 4c. Microphone: record 3 s, measure loudness, save, play back
    try:
        seconds = 3
        input(f"\n  Press Enter, then say 'Namaste, testing one two three' ({seconds}s)...")
        print("  Recording...")
        audio = sd.rec(int(seconds * sr), samplerate=sr, channels=config.CHANNELS,
                       dtype="float32")
        sd.wait()
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio ** 2)))
        out_file = config.SAMPLES_DIR / "mic_test.wav"
        sf.write(out_file, audio, sr)

        if peak < 0.01:
            record("FAIL", "Microphone level", f"peak={peak:.4f} — silent. Mic muted or wrong device?")
        else:
            record("OK", "Microphone level", f"peak={peak:.2f}, rms={rms:.3f}")
        record("OK", "Saved recording", str(out_file))

        print("  Playing your recording back...")
        time.sleep(0.3)
        sd.play(audio, sr)
        sd.wait()
    except Exception as e:
        record("FAIL", "Microphone recording", str(e))


# ---------------------------------------------------------------- 5. Gemini
def check_gemini() -> None:
    print("\n5) Gemini API")
    try:
        from google import genai

        client = genai.Client(api_key=config.get_gemini_key())
        start = time.perf_counter()
        resp = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents="Reply with exactly one word: READY",
        )
        ms = (time.perf_counter() - start) * 1000
        record("OK", "Gemini reply", f"'{(resp.text or '').strip()}' in {ms:.0f} ms")
    except Exception as e:
        record("FAIL", "Gemini call", f"{type(e).__name__}: {e}")


# ------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description="Check the voice project setup.")
    parser.add_argument("--skip-audio", action="store_true", help="skip speaker/mic tests")
    parser.add_argument("--skip-gemini", action="store_true", help="skip the Gemini API call")
    args = parser.parse_args()

    print("=" * 60)
    print(" Voice Receptionist - B1 setup check")
    print("=" * 60)

    check_python()
    check_packages()
    check_env()
    if not args.skip_audio:
        check_audio()
    if not args.skip_gemini:
        check_gemini()

    fails = [r for r in results if r[0] == "FAIL"]
    warns = [r for r in results if r[0] == "WARN"]
    print("\n" + "=" * 60)
    print(f" {len(results)} checks | {len(fails)} failed | {len(warns)} warnings")
    print("=" * 60)
    if fails:
        print(" Fix these first:")
        for _, check, detail in fails:
            print(f"  - {check}: {detail}")
        return 1
    print(" All good. Ready for B1 step 2 (speech-to-text).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
