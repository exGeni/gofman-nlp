"""Fetch YouTube auto-captions (track `ru`) for every video of the channel.

The `ru` auto-caption track of this channel is the original Russian speech
recognition (YouTube mislabels the original as English; the English track is a
translation). Each video becomes data/transcripts/<date>_<id>.md with frontmatter
and `[h:mm:ss]`-prefixed lines.

Idempotent: videos whose .md already exists are skipped. Exit codes: 0 all done,
2 stopped early on repeated failures (likely a YouTube block), 1 bad usage.

Usage:
    python scripts/fetch_captions.py                # whole channel
    python scripts/fetch_captions.py --limit 5      # first 5 pending videos
    python scripts/fetch_captions.py --ids a,b,c    # only these ids
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CHANNEL = "https://www.youtube.com/@gofman39/videos"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "transcripts"
LISTING = DATA / "listing.tsv"
QUEUE = DATA / "whisper_queue.txt"
CHECKS = DATA / "caption_checks.tsv"
MAX_CONSECUTIVE_FAILS = 6
BACKOFF_MIN = [2, 5, 10, 20, 30, 30]

TIME_RE = re.compile(r"^\[(\d+):(\d{2}):(\d{2})\] ")


def hms(ms: int) -> str:
    s = ms // 1000
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def parse_json3(raw: dict) -> list[tuple[int, str]]:
    """Return (start_ms, text) lines from a json3 caption file.

    Auto-captions in json3 come as events with word segments; `aAppend` events
    only carry a newline and are skipped. Consecutive duplicate lines (rolling
    cues) are dropped.
    """
    lines: list[tuple[int, str]] = []
    for ev in raw.get("events", []):
        segs = ev.get("segs")
        if not segs or ev.get("aAppend"):
            continue
        text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        text = re.sub(r"\s+", " ", text)
        if not text:
            continue
        if lines and lines[-1][1] == text:
            continue
        lines.append((int(ev.get("tStartMs", 0)), text))
    return lines


FILLERS = re.compile(r"\b(э-э|ээ|э|м-м|ну|вот|значит)\b", re.IGNORECASE)


def verbatim_signals(text: str) -> dict:
    words = re.findall(r"\w+(?:-\w+)?", text)
    letters = re.findall(r"[A-Za-zА-Яа-яЁё]", text)
    cyr = re.findall(r"[А-Яа-яЁё]", text)
    n = max(len(words), 1)
    return {
        "words": len(words),
        "cyr_share": round(len(cyr) / max(len(letters), 1), 3),
        "fillers_per_100": round(100 * len(FILLERS.findall(text)) / n, 2),
    }


def list_channel() -> list[dict]:
    if LISTING.exists():
        rows = [l.split("\t") for l in LISTING.read_text(encoding="utf-8").splitlines() if l]
        return [{"id": r[0], "duration": r[1], "title": r[2] if len(r) > 2 else ""} for r in rows]
    out = subprocess.run(
        ["yt-dlp", "--no-update", "--encoding", "utf-8", "--flat-playlist", "--print", "%(id)s\t%(duration)s\t%(title)s", CHANNEL],
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    LISTING.parent.mkdir(parents=True, exist_ok=True)
    LISTING.write_text(out, encoding="utf-8")
    return list_channel()


def fetch_one(vid: str, tmp: Path) -> tuple[dict | None, list[tuple[int, str]] | None, str]:
    """Download metadata + ru auto-captions. Returns (meta, lines, error)."""
    proc = subprocess.run(
        [
            "yt-dlp", "--no-update", "--encoding", "utf-8", "--skip-download", "--no-simulate",
            "--write-auto-subs", "--sub-langs", "ru", "--sub-format", "json3",
            "--sleep-subtitles", "2",
            "--print", "%(id)s\t%(upload_date)s\t%(duration)s\t%(automatic_captions.ru.0.ext|NONE)s\t%(title)s",
            "-o", str(tmp / "%(id)s.%(ext)s"),
            f"https://www.youtube.com/watch?v={vid}",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        err = (proc.stderr.strip().splitlines() or ["unknown error"])[-1]
        return None, None, err
    first = (proc.stdout.strip().splitlines() or [""])[0].split("\t", 4)
    meta = {
        "id": vid,
        "upload_date": first[1] if len(first) > 1 else "NA",
        "duration": first[2] if len(first) > 2 else "NA",
        "title": first[4] if len(first) > 4 else "",
    }
    ru_listed = len(first) > 3 and first[3] != "NONE"
    sub = tmp / f"{vid}.ru.json3"
    if not sub.exists():
        if ru_listed:
            # the ru track exists but its file did not arrive (e.g. a subtitle-only 429): retryable
            last = (proc.stderr.strip().splitlines() or [""])[-1]
            return None, None, f"ru listed but not downloaded: {last}"
        return meta, None, "no ru auto-captions"
    lines = parse_json3(json.loads(sub.read_text(encoding="utf-8")))
    return meta, lines, ""


def write_md(meta: dict, lines: list[tuple[int, str]], signals: dict) -> Path:
    d = meta["upload_date"]
    date = f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else d
    path = OUT / f"{d}_{meta['id']}.md"
    title = meta["title"].replace('"', "'")
    head = [
        "---",
        f"video_id: {meta['id']}",
        f"url: https://www.youtube.com/watch?v={meta['id']}",
        f"date: {date}",
        f'title: "{title}"',
        f"duration_s: {meta['duration']}",
        "source: youtube-auto-captions-ru",
        f"words: {signals['words']}",
        f"cyr_share: {signals['cyr_share']}",
        f"fillers_per_100: {signals['fillers_per_100']}",
        "---",
        "",
    ]
    body = [f"[{hms(ms)}] {t}" for ms, t in lines]
    path.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--pause", type=float, default=40.0, help="seconds between videos (YouTube 429s below ~30)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    videos = list_channel()
    done = {p.stem.split("_", 1)[1] for p in OUT.glob("*.md")}
    queued = set()
    if QUEUE.exists():
        queued = {l.split("\t")[0] for l in QUEUE.read_text(encoding="utf-8").splitlines() if l}
    ids = [v["id"] for v in videos]
    if args.ids:
        ids = [i for i in args.ids.split(",") if i]
    pending = [i for i in ids if i not in done and i not in queued]
    if args.limit:
        pending = pending[: args.limit]

    fetched = skipped = failed = 0
    consecutive = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for n, vid in enumerate(pending, 1):
            while True:
                meta, lines, err = fetch_one(vid, tmp)
                if meta is not None:
                    break
                failed += 1
                consecutive += 1
                print(f"[{n}/{len(pending)}] {vid} FAIL {err}", flush=True)
                if consecutive >= MAX_CONSECUTIVE_FAILS:
                    print(f"STOP: {consecutive} failures in a row, probably blocked", flush=True)
                    print(f"SUMMARY fetched={fetched} queued={skipped} failed={failed} pending_left={len(pending) - n + 1}")
                    return 2
                wait = BACKOFF_MIN[consecutive - 1] * 60
                print(f"  backoff {wait // 60} min, then retry {vid}", flush=True)
                time.sleep(wait)
            consecutive = 0
            if not lines:
                with QUEUE.open("a", encoding="utf-8") as q:
                    q.write(f"{vid}\t{err or 'empty captions'}\n")
                skipped += 1
                print(f"[{n}/{len(pending)}] {vid} QUEUE {err}", flush=True)
                time.sleep(args.pause)
                continue
            sig = verbatim_signals(" ".join(t for _, t in lines))
            write_md(meta, lines, sig)
            with CHECKS.open("a", encoding="utf-8") as c:
                c.write(f"{vid}\t{meta['upload_date']}\t{sig['words']}\t{sig['cyr_share']}\t{sig['fillers_per_100']}\n")
            fetched += 1
            print(f"[{n}/{len(pending)}] {vid} ok words={sig['words']} cyr={sig['cyr_share']} fill={sig['fillers_per_100']}", flush=True)
            time.sleep(args.pause + random.uniform(0, args.pause / 2))
    print(f"SUMMARY fetched={fetched} queued={skipped} failed={failed} pending_left=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
