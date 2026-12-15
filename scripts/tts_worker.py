"""Voice worker for the private chat: the fine-tuned Qwen3-TTS (run 3) in its own process.

Started by chat_colab.py with the venv's python (qwen-tts pins its own transformers; unsloth pins another).
Protocol, one JSON object per line:
  out: {"ready": true, "load_s": ..., "attn": ...}  once the model is loaded (or {"fatal": "..."} and exit 1)
  in:  {"id": "t3", "sentences": ["...", "..."], "batch": 8}
  out: {"id": "t3", "path": "/content/tts/t3.wav", "seconds": ..., "compute_s": ...}  or {"id": ..., "error": ...}
Sentences of one request are voiced in batches (one generate_custom_voice call per batch) and joined with a
short pause. Every wav carries the synthetic label in its INFO comment.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

LANGUAGE = "Russian"
TOKENS_PER_S = 12.5       # the 12 Hz codec
CHARS_PER_S = 14.0        # the author's speaking rate, about (voice run 3 clips)
PAUSE_S = 0.25
LABEL = "SYNTHETIC: generated voice, not a recording (private, gofman-nlp)"


def token_cap(texts: list[str]) -> int:
    """max_new_tokens for a batch: twice the longest text's expected length plus 2 s (as in voice_colab.py)."""
    expected = max(len(t) for t in texts) / CHARS_PER_S
    return int(TOKENS_PER_S * (2 * expected + 2))


def attn() -> str:
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except ImportError:
        return "sdpa"


def say(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", type=Path, default=Path("/content/tts"))
    ap.add_argument("--speaker", default="author")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        import numpy as np
        import soundfile as sf
        import torch
        from qwen_tts import Qwen3TTSModel
        impl = attn()
        model = Qwen3TTSModel.from_pretrained(a.ckpt, device_map="cuda:0", dtype=torch.bfloat16,
                                              attn_implementation=impl)
    except Exception as e:  # noqa: BLE001 - reported to the chat, which goes on without voice
        say({"fatal": f"{type(e).__name__}: {e}"[:300]})
        return 1
    say({"ready": True, "load_s": round(time.monotonic() - t0, 1), "attn": impl})
    for line in sys.stdin:
        try:
            req = json.loads(line)
        except ValueError:
            continue
        rid, sents, batch = str(req.get("id")), [s for s in req.get("sentences", []) if s.strip()], int(req.get("batch", 8))
        try:
            t = time.monotonic()
            pieces, sr = [], 24000
            for i in range(0, len(sents), max(batch, 1)):
                chunk = sents[i:i + max(batch, 1)]
                wavs, sr = model.generate_custom_voice(text=chunk, speaker=a.speaker, language=LANGUAGE,
                                                       max_new_tokens=token_cap(chunk))
                pieces += [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs]
            gap = np.zeros(int(sr * PAUSE_S), dtype=np.float32)
            wav = np.concatenate([x for p in pieces for x in (p, gap)]) if pieces else gap
            path = a.out / f"{rid}.wav"
            tmp = path.with_suffix(".tmp.wav")
            with sf.SoundFile(str(tmp), "w", samplerate=sr, channels=1, subtype="PCM_16", format="WAV") as f:
                f.comment = LABEL
                f.write(wav)
            os.replace(tmp, path)
            say({"id": rid, "path": str(path), "seconds": round(len(wav) / sr, 1),
                 "compute_s": round(time.monotonic() - t, 1), "sentences": len(sents), "batch": batch})
        except Exception as e:  # noqa: BLE001 - one bad answer must not end the worker
            say({"id": rid, "error": f"{type(e).__name__}: {e}"[:300]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
