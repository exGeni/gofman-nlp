"""Speech-to-text worker for the private chat: the owner's spoken question becomes the text of his message.

Started by chat_colab.py with the python of its own venv (/content/asrenv, on top of Colab's torch), so GigaAM's
pins (numpy 2, onnx, hydra) never touch the unsloth env. Same JSON-lines protocol as tts_worker.py:
  out: {"ready": true, "load_s": ..., "model": ..., "device": ...}  once loaded (or {"fatal": "..."} and exit 1)
  in:  {"id": "a3", "path": "/tmp/gradio/.../audio.wav"}
  out: {"id": "a3", "text": "...", "seconds": ..., "compute_s": ...}  or {"id": ..., "error": ...}
GigaAM's short-form transcribe() takes at most 30 s, so a longer recording is cut into pieces of at most PIECE_S
seconds, each cut at the quietest moment of its last CUT_WINDOW_S seconds. Nothing is kept: the recording is
read once, the pieces live in a temp dir that is removed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SR = 16000
PIECE_S = 25.0
CUT_WINDOW_S = 6.0
FRAME_S = 0.05


def say(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def read_pcm(path: str):
    """Mono float32 at 16 kHz through ffmpeg (Gradio records webm/ogg or wav, depending on the browser)."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                          "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def cut_points(pcm, piece_s: float = PIECE_S, window_s: float = CUT_WINDOW_S, frame_s: float = FRAME_S) -> list[int]:
    """Sample offsets where the recording is cut: each piece at most piece_s, cut at the quietest frame of the
    last window_s of the piece. Returns the ends of all pieces (the last one is len(pcm))."""
    import numpy as np
    n, piece, win, frame = len(pcm), int(piece_s * SR), int(window_s * SR), max(int(frame_s * SR), 1)
    ends, start = [], 0
    while n - start > piece:
        lo, hi = start + piece - win, start + piece
        seg = pcm[lo:hi]
        k = len(seg) // frame
        energy = (seg[:k * frame].reshape(k, frame) ** 2).mean(axis=1) if k else np.zeros(1)
        end = lo + int(np.argmin(energy)) * frame + frame // 2
        end = min(max(end, start + frame), hi)
        ends.append(end)
        start = end
    ends.append(n)
    return ends


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="v3_e2e_rnnt")
    ap.add_argument("--device", default="cpu", help="cpu keeps the GPU for the text model and the voice")
    ap.add_argument("--max-s", type=float, default=120.0, help="longer recordings are refused")
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    try:
        import numpy as np
        import soundfile as sf
        import gigaam
        model = gigaam.load_model(a.model, device=a.device, fp16_encoder=a.device != "cpu")
    except Exception as e:  # noqa: BLE001 - reported to the chat, which goes on without the microphone
        say({"fatal": f"{type(e).__name__}: {e}"[:300]})
        return 1
    say({"ready": True, "load_s": round(time.monotonic() - t0, 1), "model": a.model, "device": a.device})
    for line in sys.stdin:
        try:
            req = json.loads(line.lstrip("﻿"))
        except ValueError:
            continue
        rid = str(req.get("id"))
        try:
            t = time.monotonic()
            pcm = read_pcm(str(req["path"]))
            secs = len(pcm) / SR
            if secs < 0.3 or float(np.abs(pcm).max(initial=0.0)) < 1e-4:
                say({"id": rid, "error": "запись пустая или беззвучная", "seconds": round(secs, 1)})
                continue
            if secs > a.max_s:
                say({"id": rid, "error": f"запись длиннее {int(a.max_s)} с", "seconds": round(secs, 1)})
                continue
            texts, start = [], 0
            with tempfile.TemporaryDirectory() as d:
                for i, end in enumerate(cut_points(pcm)):
                    p = Path(d) / f"{i}.wav"
                    sf.write(str(p), pcm[start:end], SR, subtype="PCM_16")
                    res = model.transcribe(str(p))
                    texts.append((getattr(res, "text", res) or "").strip())
                    start = end
            text = " ".join(x for x in texts if x)
            say({"id": rid, "text": text, "seconds": round(secs, 1), "compute_s": round(time.monotonic() - t, 1),
                 "pieces": len(texts)})
        except Exception as e:  # noqa: BLE001 - one bad recording must not end the worker
            say({"id": rid, "error": f"{type(e).__name__}: {e}"[:300]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
