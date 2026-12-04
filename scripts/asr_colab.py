"""Transcribe channel audio on a Colab GPU with Whisper large-v3 and/or GigaAM-v3.

Runs on the Colab VM (Linux + CUDA). Input: /content/audio/<date>_<id>.<ext> and
/content/listing.tsv. Output: /content/out/<engine>/<date>_<id>.md in the same
format as data/transcripts/*.md (frontmatter + `[h:mm:ss] text` lines).

Idempotent: a transcript whose generation id matches its sidecars is skipped (unless --force for the
given --ids). One generation = the .md, <stem>.lines.tsv and <stem>.dropped.tsv, written to temp names
and committed together, each carrying `generation: <id>`; a rerun without drops removes the old
dropped file. Rerun to resume.

<stem>.lines.tsv: line_id, start_ms, end_ms, m|i (end measured by the recogniser, or inferred from the
next line's start) for every kept line (line_id = order of the `[h:mm:ss]` lines in the .md).
Frontmatter carries audio_track (--audio-track; guessed from the folder name with a warning when absent)
and audio_sha256 of the audio file. /content/out/asr_status.tsv gets one row per attempt:
id, status, audio_dir, engine, utc, probes, versions (engine package versions).
Failures: a compact trace in /content/out/failed.log; SUMMARY prints the rerun line for failed ids.

Usage (on the VM):
    python asr_colab.py --audio-track default      # production: --engines auto (default), uk skipped
    python asr_colab.py --audio-track original --audio-dir /content/audio_orig --force --ids a,b   # dub rerun
    python asr_colab.py --engines giga4,giga3,whisper [--ids a,b]   # side-by-side comparison
Pip line (Colab, pinned): faster-whisper==1.2.1, "gigaam @ git+https://github.com/salute-developers/GigaAM@e9bbf2e773eedd217c6f0d3b89b9728c41332b7d",
nvidia-cublas-cu12, nvidia-cudnn-cu12==9.*; the versions in use are written to asr_status.tsv.
Prints one line per file and `SUMMARY done= failed= skipped=`; exit 0 ok, 1 all failed, 2 some failed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import traceback
import re
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

AUDIO = Path("/content/audio")
OUT = Path("/content/out")
LISTING = Path("/content/listing.tsv")
SR = 16000
ENGINES = ("auto", "whisper", "giga4", "giga3")
SHORT_S = 90  # below: one language probe of the whole clip
SKIP_CONF = 0.9  # a single probe skips a short clip as uk only when this sure

# Known Whisper hallucinations on silence/music (Russian), dropped as whole lines.
HALLU = re.compile(
    r"(субтитр\w* (сделал|создавал|подготовил)|продолжение следует|редактор субтитров|"
    r"спасибо за просмотр|подписывайтесь на канал|корректор)", re.IGNORECASE)


def hms(sec: float) -> str:
    s = int(sec)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def load_pcm(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
                          "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16)


def clean(lines):
    """Drop known hallucination lines and the 3rd+ repeat of an identical line.
    Returns kept lines and the dropped ones with a reason (written to a sidecar for review)."""
    out, dropped, prev, rep = [], [], None, 0
    for row in lines:
        t, text = row[0], row[1]
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        if HALLU.search(text):
            dropped.append((t, "hallucination_pattern", text))
            continue
        rep = rep + 1 if text == prev else 0
        prev = text
        if rep >= 2:
            dropped.append((t, "repeat", text))
            continue
        out.append((t, text, row[2] if len(row) > 2 else None))
    return out, dropped


def signals(text: str) -> dict:
    words = re.findall(r"\w+(?:-\w+)?", text)
    letters = re.findall(r"[A-Za-zА-Яа-яЁёІіЇїЄєҐґ]", text)
    cyr = re.findall(r"[А-Яа-яЁёІіЇїЄєҐґ]", text)
    fill = re.findall(r"\b(э-э|ээ|э|м-м|ну|вот|значит)\b", text, re.IGNORECASE)
    n = max(len(words), 1)
    return {"words": len(words), "cyr_share": round(len(cyr) / max(len(letters), 1), 3),
            "fillers_per_100": round(100 * len(fill) / n, 2)}


class Whisper:
    name = "whisper-large-v3"

    def __init__(self):
        from faster_whisper import WhisperModel
        self.m = WhisperModel("large-v3", device="cuda", compute_type="float16")

    def run(self, pcm):
        audio = pcm.astype(np.float32) / 32768
        mid = len(audio) // 2
        probe = audio[mid:mid + 30 * SR] if len(audio) > 60 * SR else audio
        lang, _, _ = self.m.detect_language(probe)
        lang = lang if lang in ("ru", "uk") else "ru"
        segs, _ = self.m.transcribe(audio, language=lang, vad_filter=True,
                                    vad_parameters={"min_silence_duration_ms": 500},
                                    condition_on_previous_text=False, beam_size=5,
                                    compression_ratio_threshold=2.4, no_speech_threshold=0.6)
        return [(s.start, s.text, s.end) for s in segs], lang


class Giga:
    """GigaAM with its own long-form path (its own VAD, segments up to 30 s cut at pauses)."""

    def __init__(self, model: str = "v4_rnnt"):
        import gigaam
        self.name = f"gigaam-{model}-longform"
        self.m = gigaam.load_model(model, device="cuda")

    def run(self, pcm):
        out = []
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "a.wav")
            with wave.open(p, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes(pcm.tobytes())
            res = self.m.transcribe_longform(p)
        if isinstance(res, dict):  # dual-head models: "e2e" is punctuated text, "raw" is not
            res = res["e2e"]
        for s in getattr(res, "segments", res):
            end = getattr(s, "end", None)
            if end is None and getattr(s, "boundaries", None):
                end = s.boundaries[1]
            out.append((s.start, s.text, end))
        return out, "ru"


class Auto:
    """Whisper detects the language; Russian goes to GigaAM. Ukrainian videos (2012 local
    TV) are not transcribed: the owner wants only Gofman's own words, and they are listed
    for him to check by eye (owner, 2026-12-04)."""
    name = "auto"

    def __init__(self):
        self.w = Whisper()
        self.g = Giga()

    def run(self, pcm):
        """Probe 30 s at 20/50/80 % of the video. Skip only when every probe is Ukrainian, so
        Russian speech anywhere in a TV clip is still transcribed (other voices are found later
        by speakers_colab.py)."""
        audio = pcm.astype(np.float32) / 32768
        short = len(audio) <= SHORT_S * SR
        if not short:
            probes = [audio[int(len(audio) * f):int(len(audio) * f) + 30 * SR] for f in (0.2, 0.5, 0.8)]
        else:
            probes = [audio]
        det = [self.w.m.detect_language(p)[:2] for p in probes]
        langs = [l for l, _ in det]
        self.probe = ",".join(f"{l}:{c:.2f}" for l, c in det)
        if skip_as_uk(det, short):
            self.name = "skipped (detected uk)"
            return [], "uk"
        self.name = self.g.name
        lines, _ = self.g.run(pcm)
        return lines, "ru" if "ru" in langs else "+".join(sorted(set(langs)))


def skip_as_uk(det: list[tuple[str, float]], short: bool) -> bool:
    """Skip only when every probe is Ukrainian; a short clip's single probe must also be sure."""
    return bool(det) and all(l == "uk" for l, _ in det) and (not short or det[0][1] >= SKIP_CONF)


def guess_track(audio_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    t = "original" if audio_dir.name == "audio_orig" else "default"
    print(f"WARN --audio-track not given: guessed {t} from the folder name {audio_dir.name}", file=sys.stderr)
    return t


def bounds_rows(lines) -> list[str]:
    """line_id, start_ms, end_ms, m|i: a missing end is inferred as the next start (or start + 30 s)."""
    out = []
    for i, r in enumerate(lines):
        measured = len(r) > 2 and r[2] is not None
        end = r[2] if measured else (lines[i + 1][0] if i + 1 < len(lines) else r[0] + 30)
        out.append(f"{i}\t{int(r[0] * 1000)}\t{int(end * 1000)}\t{'m' if measured else 'i'}\n")
    return out


def generation_of(path: Path) -> str | None:
    """The generation id in a transcript's frontmatter or a sidecar's first line."""
    if not path.exists():
        return None
    for l in path.read_text(encoding="utf-8").splitlines()[:30]:
        m = re.match(r"^#?\s*generation:\s*(\S+)", l)
        if m:
            return m.group(1)
    return None


def complete(md: Path) -> bool:
    g = generation_of(md)
    return g is not None and generation_of(md.with_name(md.stem + ".lines.tsv")) == g


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_md(path, vid, date, meta, engine, lang, lines, dropped, probe="", track="default", audio_sha=""):
    """One generation: transcript, bounds and dropped lines, committed together."""
    dur, title = meta
    gen = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    sig = signals(" ".join(r[1] for r in lines))
    d = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    title = title.replace('"', "'")
    head = ["---", f"video_id: {vid}", f"url: https://www.youtube.com/watch?v={vid}",
            f"date: {d}", f'title: "{title}"', f"duration_s: {dur}",
            f"source: {engine}", f"language: {lang}", f"words: {sig['words']}",
            f"cyr_share: {sig['cyr_share']}", f"fillers_per_100: {sig['fillers_per_100']}",
            f"dropped_lines: {len(dropped)}", f"audio_track: {track}", f"audio_sha256: {audio_sha}",
            f"generation: {gen}"] + ([f"language_probes: {probe}"] if probe else []) + ["---", ""]
    body = [f"[{hms(r[0])}] {r[1]}" for r in lines]
    lines_p = path.with_name(path.stem + ".lines.tsv")
    drop_p = path.with_name(path.stem + ".dropped.tsv")
    tmp = {lines_p: f"# generation: {gen}\n" + "".join(bounds_rows(lines)),
           path: "\n".join(head + body) + "\n"}
    if dropped:  # nothing is thrown away: dropped lines go to a sidecar with time and reason
        tmp[drop_p] = f"# generation: {gen}\n" + "".join(f"{hms(t)}\t{why}\t{x}\n" for t, why, x in dropped)
    for p, text in tmp.items():
        p.with_name(p.name + ".tmp").write_text(text, encoding="utf-8")
    if not dropped and drop_p.exists():
        drop_p.unlink()  # a stale dropped file from an older generation
    for p in (drop_p, lines_p, path):  # the transcript last: it marks the generation complete
        t = p.with_name(p.name + ".tmp")
        if t.exists():
            t.replace(p)


def versions() -> str:
    out = []
    for mod in ("gigaam", "faster_whisper", "torch"):
        try:
            m = __import__(mod)
            out.append(f"{mod}={getattr(m, '__version__', '?')}")
        except Exception:  # noqa: BLE001
            pass
    return ",".join(out)


def log_status(vid, status, audio_dir, engine, probes):
    with (OUT / "asr_status.tsv").open("a", encoding="utf-8") as f:
        f.write(f"{vid}\t{status}\t{audio_dir}\t{engine}\t{datetime.now(timezone.utc).isoformat()}\t{probes}"
                f"\t{versions()}\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="auto", help=f"comma list of {', '.join(ENGINES)}")
    ap.add_argument("--ids", default="")
    ap.add_argument("--audio-dir", default=str(AUDIO))
    ap.add_argument("--audio-track", choices=("original", "default"))
    ap.add_argument("--force", action="store_true", help="overwrite outputs of the given --ids")
    a = ap.parse_args()
    bad = [e for e in a.engines.split(",") if e not in ENGINES]
    if bad:
        ap.error(f"unknown engine(s) {bad}; choose from {', '.join(ENGINES)}")
    if a.force and not a.ids:
        ap.error("--force needs --ids")
    audio_dir = Path(a.audio_dir)
    if not audio_dir.is_dir() or not any(audio_dir.iterdir()):
        ap.error(f"no audio in {audio_dir}: upload it first (docs/dataset.md, run order)")
    if not LISTING.exists():
        ap.error(f"{LISTING} missing: upload data/listing.tsv")
    track = guess_track(audio_dir, a.audio_track)
    meta = {}
    for line in LISTING.read_text(encoding="utf-8").splitlines():
        r = line.split("\t")
        if len(r) >= 3:
            meta[r[0]] = (r[1], r[2])
    files = sorted(p for p in audio_dir.iterdir() if p.suffix in (".m4a", ".webm", ".opus", ".mp3"))
    if a.ids:
        want = set(a.ids.split(","))
        files = [p for p in files if p.stem.split("_", 1)[1] in want]
    done = failed = skipped = 0
    failed_ids = []
    for key in a.engines.split(","):
        eng = {"whisper": Whisper, "auto": Auto, "giga4": Giga,
               "giga3": lambda: Giga("v3_e2e_rnnt")}[key]()
        od = OUT / key
        od.mkdir(parents=True, exist_ok=True)
        for p in files:
            date, vid = p.stem.split("_", 1)
            dst = od / f"{p.stem}.md"
            if complete(dst) and not a.force:
                skipped += 1
                continue
            for attempt in (1, 2):
                try:
                    t = time.time()
                    pcm = load_pcm(p)
                    lines, lang = eng.run(pcm)
                    lines, dropped = clean(lines)
                    write_md(dst, vid, date, meta.get(vid, ("NA", "")), eng.name, lang, lines, dropped,
                             getattr(eng, "probe", ""), track, file_sha(p))
                    status = "skipped_uk" if lang == "uk" and not lines else "ok"
                    log_status(vid, status, audio_dir, eng.name, getattr(eng, "probe", ""))
                    print(f"{key} {p.stem} ok audio={len(pcm) // SR}s took={time.time() - t:.0f}s "
                          f"lines={len(lines)} dropped={len(dropped)} lang={lang}", flush=True)
                    done += 1
                    break
                except Exception as e:  # noqa: BLE001 - logged, retried once, then listed
                    print(f"{key} {p.stem} FAIL attempt={attempt} {type(e).__name__}", file=sys.stderr, flush=True)
                    with (OUT / "failed.log").open("a", encoding="utf-8") as f:
                        f.write(f"{key}\t{p.stem}\tattempt={attempt}\n{traceback.format_exc(limit=5)}\n")
                    if attempt == 2:
                        failed += 1
                        failed_ids.append(vid)
                        log_status(vid, "failed", audio_dir, key, "")
        del eng
    print(f"SUMMARY done={done} failed={failed} skipped={skipped}")
    if failed_ids:
        print(f"rerun: python asr_colab.py --engines {a.engines} --audio-dir {audio_dir} --audio-track {track} "
              f"--force --ids {','.join(failed_ids)}")
    return 0 if not failed else 1 if not done else 2


if __name__ == "__main__":
    sys.exit(main())
