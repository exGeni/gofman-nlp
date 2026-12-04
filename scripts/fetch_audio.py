"""Download audio of the channel's videos for ASR, and the original track of auto-dubbed videos.

YouTube adds machine-dubbed tracks (English and others) to some videos; the default best-audio
pick can be the dub. Each video's formats are read first (yt-dlp -J); a video with more than one
audio language gets the track whose format_note says "original".

Modes:
  default       data/audio/<date>_<id>.<ext>, format 250/249/251/ba, archive data/audio_archive.txt
  --orig-only   only videos with an original track, into data/audio_orig/, archive
                data/audio_orig_archive.txt
  --backfill    no download: record sha256 of files already in data/audio_orig/ (track note
                "original (backfill)", provenance=backfill: not proof by itself)
  --verify-orig no download: for every backfilled file, take the format id its download log line
                names ("[info] <id>: Downloading 1 format(s): <fid>" in data/audio_orig_*.log),
                read the video's formats (yt-dlp -J) and record that format's real note with
                provenance=verified; a file with no log line or no such format stays unverified.
Every file taken is recorded in data/audio_tracks.tsv: id, dir, format_id, format_note, sha256,
provenance (download|backfill|verified), yt-dlp version. The last row per (id, dir) wins.
Ids YouTube refused to show (rate limit) go to data/audio_orig_unchecked.txt; rerun with
--ids-file data/audio_orig_unchecked.txt after an hour.

Usage: python scripts/fetch_audio.py --orig-only --ids-file data/audio_orig_unchecked.txt
Prints `SUMMARY fetched= skipped= no_original= failed= unchecked=`; exit 0 ok, 1 every attempt
failed, 2 partial (some failed or left unchecked: rerun later).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LISTING = DATA / "listing.tsv"
TRACKS = DATA / "audio_tracks.tsv"
UNCHECKED = DATA / "audio_orig_unchecked.txt"
HEADER = "video_id\tdir\tformat_id\tformat_note\tsha256\tprovenance\tytdlp\n"
LOG_FMT = re.compile(r"^\[info\] ([\w-]{11}): Downloading 1 format\(s\): (\S+)", re.M)
LOG_DONE = re.compile(r"^([\w-]{11}) (\S+) (.+)$", re.M)  # this script's own line: id format_id format_note
SLEEP = ["--sleep-requests", "3", "--sleep-interval", "10", "--max-sleep-interval", "30"]
RATE_LIMIT = ("rate-limited", "try again later", "HTTP Error 429")


def file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_VERSION = None


def ytdlp_version() -> str:
    global _VERSION
    if _VERSION is None:
        try:
            _VERSION = run(["--version"]).stdout.strip()
        except OSError:
            _VERSION = ""
    return _VERSION


def record(vid: str, d: str, fid: str, note: str, sha: str, prov: str = "download") -> None:
    if not TRACKS.exists():
        TRACKS.write_text(HEADER, encoding="utf-8")
    with TRACKS.open("a", encoding="utf-8") as f:
        f.write(f"{vid}\t{d}\t{fid}\t{note}\t{sha}\t{prov}\t{ytdlp_version() if prov != 'backfill' else ''}\n")


def log_formats(logs: list[Path]) -> dict[str, tuple[str, str]]:
    """video id -> (format id, note or "") from download logs (the last line wins). A note comes from
    this script's own "id format_id format_note" line, printed from yt-dlp's after-move fields."""
    out = {}
    for p in logs:
        if p.exists():
            t = p.read_text(encoding="utf-8", errors="replace")
            for vid, fid in LOG_FMT.findall(t):
                out[vid] = (fid, out.get(vid, ("", ""))[1])
            for vid, fid, note in LOG_DONE.findall(t):
                out[vid] = (fid, note.strip())
    return out


def note_of(info: dict, fid: str) -> str | None:
    return next((f.get("format_note") or "" for f in info.get("formats", []) if f.get("format_id") == fid), None)


def latest_rows() -> dict[tuple[str, str], list[str]]:
    out = {}
    if TRACKS.exists():
        for l in TRACKS.read_text(encoding="utf-8").splitlines()[1:]:
            r = l.split("\t")
            if len(r) >= 5:
                out[(r[0], r[1])] = r
    return out


def pick_original(info: dict) -> dict | None:
    """The original audio format when the video has more than one audio language, else None."""
    audio = [f for f in info.get("formats", []) if f.get("vcodec") == "none" and f.get("acodec") not in (None, "none")]
    langs = {f.get("language") for f in audio if f.get("language")}
    orig = [f for f in audio if "original" in (f.get("format_note") or "")]
    if len(langs) < 2 or not orig:
        return None
    return max(orig, key=lambda f: f.get("abr") or 0)


def run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["yt-dlp", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-only", action="store_true")
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--verify-orig", action="store_true")
    ap.add_argument("--ids-file", type=Path)
    a = ap.parse_args(argv)
    st = {"fetched": 0, "skipped": 0, "no_original": 0, "failed": 0, "unchecked": 0}
    d = "audio_orig" if (a.orig_only or a.backfill or a.verify_orig) else "audio"
    out_dir = DATA / d
    out_dir.mkdir(exist_ok=True)
    known = {tuple(l.split("\t")[:2]) for l in TRACKS.read_text(encoding="utf-8").splitlines()[1:]} \
        if TRACKS.exists() else set()
    if a.backfill:
        for p in sorted(out_dir.glob("*_*.*")):
            vid = p.stem.split("_", 1)[1]
            if (vid, d) in known:
                st["skipped"] += 1
                continue
            record(vid, d, "", "original (backfill)", file_sha(p), "backfill")
            st["fetched"] += 1
        print("SUMMARY " + " ".join(f"{k}={v}" for k, v in st.items()))
        return 0
    if a.verify_orig:
        fids = log_formats(sorted(DATA.glob("audio_orig_*.log")))
        rows = latest_rows()
        todo = [(vid, r) for (vid, dd), r in sorted(rows.items())
                if dd == d and (r[5] if len(r) > 5 else "backfill") == "backfill" or
                (dd == d and len(r) <= 5)]
        for n, (vid, r) in enumerate(todo):
            fid, logged_note = fids.get(vid, ("", ""))
            if not fid:
                print(f"{vid} no download log line: stays unverified", flush=True)
                st["failed"] += 1
                continue
            if logged_note:
                record(vid, d, fid, logged_note, r[4], "verified")
                st["fetched"] += 1
                print(f"{vid} {fid} {logged_note} (from the download log)", flush=True)
                continue
            res = run(["-J", "--no-warnings", *SLEEP[:2], f"https://www.youtube.com/watch?v={vid}"])
            if res.returncode != 0:
                if any(x in res.stderr for x in RATE_LIMIT):
                    st["unchecked"] = len(todo) - n
                    print(f"rate-limited at {vid}: {st['unchecked']} left; rerun --verify-orig later", flush=True)
                    break
                print(f"{vid} FAILED info: {res.stderr.strip()[-200:]}", flush=True)
                st["failed"] += 1
                continue
            note = note_of(json.loads(res.stdout), fid)
            if note is None:
                print(f"{vid} format {fid} no longer listed: stays unverified", flush=True)
                st["failed"] += 1
                continue
            record(vid, d, fid, note, r[4], "verified")
            st["fetched"] += 1
            print(f"{vid} {fid} {note}", flush=True)
            time.sleep(2)
        print("SUMMARY " + " ".join(f"{k}={v}" for k, v in st.items()))
        tried = st["fetched"] + st["failed"] + st["unchecked"]
        return 0 if not (st["failed"] or st["unchecked"]) else 1 if tried and not st["fetched"] else 2
    ids = a.ids_file.read_text(encoding="utf-8").split() if a.ids_file else \
        [l.split("\t")[0] for l in LISTING.read_text(encoding="utf-8").splitlines() if l.strip()]
    unchecked = []
    for n, vid in enumerate(ids):
        if (vid, d) in known or list(out_dir.glob(f"*_{vid}.*")):
            st["skipped"] += 1
            continue
        url = f"https://www.youtube.com/watch?v={vid}"
        r = run(["-J", "--no-warnings", *SLEEP[:2], url])
        if r.returncode != 0:
            if any(x in r.stderr for x in RATE_LIMIT):
                unchecked = ids[n:]
                print(f"rate-limited at {vid}: {len(unchecked)} ids left unchecked", flush=True)
                break
            print(f"{vid} FAILED info: {r.stderr.strip()[-200:]}", flush=True)
            st["failed"] += 1
            continue
        info = json.loads(r.stdout)
        if a.orig_only:
            f = pick_original(info)
            if f is None:
                st["no_original"] += 1
                continue
            fmt = f["format_id"]
        else:
            fmt = "250/249/251/ba"
        tmpl = str(out_dir / "%(upload_date)s_%(id)s.%(ext)s")
        r = run(["-f", fmt, "-o", tmpl, "--no-warnings", "--print", "after_move:%(filepath)s\t%(format_id)s\t%(format_note)s",
                 "--download-archive", str(DATA / f"{d}_archive.txt"), *SLEEP, url])
        if r.returncode != 0 or not r.stdout.strip():
            if any(x in r.stderr for x in RATE_LIMIT):
                unchecked = ids[n:]
                print(f"rate-limited at {vid}: {len(unchecked)} ids left unchecked", flush=True)
                break
            print(f"{vid} FAILED download: {r.stderr.strip()[-200:]}", flush=True)
            st["failed"] += 1
            continue
        path, fid, note = (r.stdout.strip().splitlines()[-1].split("\t") + ["", ""])[:3]
        record(vid, d, fid, note, file_sha(Path(path)), "download")
        st["fetched"] += 1
        print(f"{vid} {fid} {note}", flush=True)
        time.sleep(2)
    if a.orig_only or unchecked:
        UNCHECKED.write_text("".join(f"{v}\n" for v in unchecked), encoding="utf-8")
    st["unchecked"] = len(unchecked)
    print("SUMMARY " + " ".join(f"{k}={v}" for k, v in st.items()))
    if not (st["failed"] or unchecked):
        return 0
    return 1 if st["failed"] and not (st["fetched"] or st["skipped"] or st["no_original"]) else 2


if __name__ == "__main__":
    sys.exit(main())
