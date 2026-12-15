"""Voice a ready text with the fine-tuned voice (Qwen3-TTS run 3) on Colab, outside the chat.

  %run /content/drive/MyDrive/gofman-chat-run/speak_colab.py --drive /content/drive/MyDrive/gofman-chat \
       --text /content/drive/MyDrive/gofman-chat-run/9.1-Y.txt

Uses the chat's own voice setup (chat_colab.setup_voice, tts_worker.py next to it). The text is voiced whole, in
parts of about 1500 characters with progress lines; the parts are joined into one mp3 next to the text file on
Drive and shown in a player in the cell. The result is synthetic: generated voice, not a recording.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_colab import WORK, Voice, sentences_for, setup_voice  # noqa: E402

PART_CHARS = 1500


def parts(text: str, size: int = PART_CHARS) -> list[str]:
    out, cur = [], ""
    for s in sentences_for(text, max_chars=10 ** 9):
        if cur and len(cur) + len(s) + 1 > size:
            out.append(cur)
            cur = ""
        cur = f"{cur} {s}".strip()
    return out + ([cur] if cur else [])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", type=Path, required=True)
    ap.add_argument("--text", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = json.loads((a.drive / "chat_config.json").read_text(encoding="utf-8"))
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print("ставлю голос (3–5 минут)…", flush=True)
    err, cmd = setup_voice(a.drive, cfg["voice"], WORK / "tts-setup.log")
    if err:
        print("ОШИБКА:", err)
        return 1
    v = Voice(timeout_s=900)
    v.start(cmd)
    if v.state != "ready":
        print("ОШИБКА:", v.reason)
        return 1
    print(f"голос готов за {time.monotonic() - t0:.0f} с", flush=True)
    ps = parts(a.text.read_text(encoding="utf-8"))
    wavs = []
    for i, p in enumerate(ps, 1):
        r = v.speak(p, max_chars=10 ** 9)
        if r.get("error"):
            print(f"часть {i}/{len(ps)}: ошибка {r['error']}", flush=True)
            continue
        wavs.append(r["path"])
        print(f"часть {i}/{len(ps)}: {r['seconds']} с звука за {r['compute_s']} с", flush=True)
    if not wavs:
        return 1
    lst = WORK / "speak-list.txt"
    lst.write_text("".join(f"file '{w}'\n" for w in wavs), encoding="utf-8")
    mp3 = WORK / (a.text.stem + ".mp3")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-ac", "1",
                    "-b:a", "64k", "-metadata", "comment=SYNTHETIC: generated voice, not a recording", str(mp3)],
                   check=True)
    dst = a.text.with_suffix(".mp3")
    shutil.copyfile(mp3, dst)
    print(f"готово: {dst} (синтетический голос)", flush=True)
    try:
        from IPython.display import Audio, display
        display(Audio(str(mp3)))
    except ImportError:
        pass
    return 0


if __name__ == "__main__":
    main()
