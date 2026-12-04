"""Build fine-tune dataset v1 from data/transcripts_asr/*.md.

Design (docs/dataset.md, reviews of 2026-12-04): raw pieces for continued pre-training, plus
answer segments of 40-400 words cut at pauses, which scripts/questions_api.py turns into scored
question->answer pairs and multi-turn dialogues. The speaker's words are never rewritten.

Nothing is deleted: every listed video gets a row in manifest.tsv with its flags; the default
set leaves excluded videos out; reports/flagged.local.md lists them with links (git-ignored).

Run order (docs/dataset.md): ASR -> `build_dataset.py --splits-only` (freezes splits, writes
train ids for the speaker centroid) -> speakers_colab.py -> build_dataset.py ->
questions_api.py -> build_dataset.py.

Splits are frozen in data/splits.tsv (outside the rebuilt folder; public video ids only, git-ignored
with data/). A build without it refuses unless --init-splits; later builds read it, new videos are
assigned, existing ones never move. Near-duplicate videos share one group and one split; a video
matching frozen groups in different splits is flagged split_conflict and left out. The newest groups
(5 % of videos) form test_recent; the rest hash into train/dev/test. Everything learned from the corpus
(boilerplate lines, dedup sets) comes from train only, so removing a held-out video never changes
the train files.

Paid state lives in exports/questions/ (scripts/questions_api.py) and is only read here.

Outputs (exports/ is git-ignored), in exports/dataset/v1/, built in a stage folder and swapped in:
  build_info.json (input hashes, thresholds, counts), manifest.tsv, raw{,_dev,_test,_test_recent}.jsonl,
  raw_core_train.jsonl, segments.jsonl, train_ids.txt, trial_ids.txt, trial_dev_ids.txt;
  once questions exist: sft{,_dev,_test,_test_recent}.jsonl each with a row-aligned .manifest.tsv,
  sft_trial.jsonl, sft_trial_dev.jsonl, trial_manifest.tsv, questions_gaps.tsv.
  Opt-in extras (--extras sft_rag,dialogs,tts,style): sft_rag*.jsonl, dialogs*.jsonl, tts_clips.tsv,
  style_profile.json.
Reports (reports/, git-ignored): flagged.local.md, speaker_spotcheck.local.md,
  questions_sample.local.md (+ _ids.local.tsv), owner_questions.local.md, style_profile.local.md.

Usage: python scripts/build_dataset.py [--splits-only] [--init-splits] [--extras sft_rag,dialogs,tts,style]
Prints `SUMMARY ...`. Exit 0 ok, 1 refused or failed (code on stderr: BUILD_NO_SPEAKERS,
BUILD_NO_SPLITS, BUILD_NO_NATASHA, BUILD_INCOMPLETE).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import questions_api as qa  # noqa: E402
from questions_api import VALID_V, input_digest, prev_map, read_records, sha, status_of  # noqa: E402

DATA = ROOT / "data"
SRC = DATA / "transcripts_asr"
SPLITS_FILE = DATA / "splits.tsv"
SOLO_OFF = DATA / "solo_off.local.txt"  # videos where the solo rule is turned off (owner's marks)
VOICE_SOURCES = DATA / "voice_sources.tsv"  # videos where only the author speaks (tts clips)
QFILE = qa.OUT  # exports/questions/questions.jsonl
LISTING = DATA / "listing.tsv"
SPEAKERS = DATA / "speakers.tsv"  # speakers_colab.py: stem, line_id, start_ms, end_ms, similarity, text
AUDIO_ORIG = DATA / "audio_orig"
AUDIO_TRACKS = DATA / "audio_tracks.tsv"  # fetch_audio.py: id, dir, format_id, format_note, sha256
ORIG_UNCHECKED = DATA / "audio_orig_unchecked.txt"  # ids whose tracks YouTube did not let us check
OUT = ROOT / "exports" / "dataset" / "v1"
REPORTS = ROOT / "reports"
SPK_THRESHOLD = 0.40  # below: another voice. Sample of 14 videos: author lines 0.5-0.8, songs/dubs/others < 0.3
# Solo videos (author share >= SOLO_SHARE at the global threshold): a low line is the author outdoors or
# shouting, not another voice (owner spot-check 2026-12-04), so only lines below SOLO_THRESHOLD go.
SOLO_SHARE, SOLO_THRESHOLD = 0.95, 0.15
# Core videos: to-camera monologues in clean sound, where his delivery is (owner 2026-12-04). Views
# correlate with these signals (Spearman 0.44-0.55), so the rule uses the signals, views are reported.
CORE_SHARE, CORE_MEDIAN_SIM, CORE_WORDS = 0.9, 0.6, 300
VIEWS = DATA / "views.tsv"  # yt-dlp --flat-playlist: id, view_count, like_count
MIN_AUTHOR_SHARE = 0.2  # below: informational flag no_author (the author's lines are still kept)
MIN_LINE_S = 1.5  # shorter lines carry no speaker score
TEST_SHARE, DEV_SHARE, RECENT_SHARE = 0.05, 0.05, 0.05
MIN_WORDS = 50
PIECE_WORDS = 900
SEG_MIN, SEG_MAX, SEG_GAP = 40, 400, 1.5  # answer segment: words, words (hard), pause in seconds
MIN_SCORE = 4  # Humpback-style quality score kept
TTS_MIN_S, TTS_MAX_S, TTS_MIN_SIM = 3.0, 15.0, 0.6
LINE_CAP_S = 30.0
SPLITS = ("train", "dev", "test", "test_recent")
EXCLUDING = {"no_speech", "tv_2012", "dub_not_rerun", "orig_unverified", "no_speaker_score", "missing",
             "orig_unchecked", "split_conflict"}  # plus every lang_<code>; no_author and little_speech are informational

Refused = qa.Refused  # code, message, fix

LINE_RE = re.compile(r"^\[(\d+):(\d{2}):(\d{2})\] (.*)$")
SENT_END = re.compile(r"(?<=[.!?…])\s+")
WORD_RE = re.compile(r"[А-Яа-яЁёA-Za-z]+(?:-[А-Яа-яЁёA-Za-z]+)?")


# ---------- parsing ----------

def norm_fillers(s: str) -> str:
    """One spelling for hesitations: э-э and м-м (keep them: they are part of the manner)."""
    s = re.sub(r"\b([Ээ])(?:-?э)+\b", lambda m: m.group(1) + "-э", s)
    s = re.sub(r"\b([Мм])(?:-?м)+\b", lambda m: m.group(1) + "-м", s)
    return s


def line_duration(starts: list[float], i: int, total: float | None) -> float:
    """Fallback length of line i when the recogniser's bounds are missing: up to the next line's
    start, capped at 30 s; the last line runs to the end of the audio (or 30 s)."""
    t = starts[i]
    end = starts[i + 1] if i + 1 < len(starts) else (min(total, t + LINE_CAP_S) if total else t + LINE_CAP_S)
    return max(0.0, min(end, t + LINE_CAP_S) - t)


def parse(path: Path) -> tuple[dict, list[tuple]]:
    """meta, rows of (line_id, start_s, end_s, text, exact_bounds). A sidecar row may carry a 4th
    column, m (measured by the recogniser) or i (inferred); only measured bounds count as exact."""
    text = path.read_text(encoding="utf-8")
    _, head, body = text.split("---", 2)
    meta = {}
    for line in head.strip().splitlines():
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip().strip('"')
    raw = []
    for l in body.splitlines():
        m = LINE_RE.match(l)
        if m:
            raw.append((int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]), norm_fillers(m[4].strip())))
    bounds = {}
    side = path.with_name(path.stem + ".lines.tsv")
    if side.exists():
        for l in side.read_text(encoding="utf-8").splitlines():
            if not l.strip() or l.startswith("#"):  # "# generation: <id>" header
                continue
            r = l.split("\t")
            bounds[int(r[0])] = (int(r[1]) / 1000, int(r[2]) / 1000, (r[3] if len(r) > 3 else "m") != "i")
    try:
        total = float(meta.get("duration_s", ""))
    except ValueError:
        total = None
    starts = [t for t, _ in raw]
    rows = []
    for i, (t, x) in enumerate(raw):
        if i in bounds:
            rows.append((i, bounds[i][0], bounds[i][1], x, bounds[i][2]))
        else:
            rows.append((i, float(t), t + line_duration(starts, i, total), x, False))
    return meta, rows


def load_listing() -> dict[str, tuple[str, str]]:
    out = {}
    for n, l in enumerate(LISTING.read_text(encoding="utf-8").splitlines(), 1):
        r = l.split("\t")
        if len(r) >= 3:
            out[r[0]] = (r[1], r[2])
        elif l.strip():
            print(f"MALFORMED listing line {n}: {l[:80]!r}")
    return out


def load_speakers() -> dict[str, dict[int, float]] | None:
    """stem -> {line_id: similarity}; None when no speaker pass has run."""
    if not SPEAKERS.exists():
        return None
    out = {}
    for l in SPEAKERS.read_text(encoding="utf-8").splitlines():
        r = l.split("\t")
        if len(r) >= 5 and r[1].isdigit():
            out.setdefault(r[0], {})[int(r[1])] = float(r[4])
    return out


# ---------- filters ----------

def filter_speaker_lines(rows: list[tuple], sims: dict[int, float], solo_allowed: bool = True
                         ) -> tuple[list[tuple], float, int]:
    """Keep the author's lines. A line of MIN_LINE_S or longer is kept when its similarity is at
    least SPK_THRESHOLD; without a score it is dropped and counted. A shorter line carries no score
    and follows the previous scored line; short lines before the first scored line follow that line.
    Solo video (author share >= SOLO_SHARE, solo rule not turned off for it): a line between
    SOLO_THRESHOLD and SPK_THRESHOLD is recovered only when its nearest scored neighbours on both
    sides (where they exist) are author lines >= SPK_THRESHOLD.
    Returns (kept, author word share, unscored long lines)."""
    kept, share, n_unscored = _filter(rows, sims, lambda i: sims[rows[i][0]] >= SPK_THRESHOLD)
    if solo_allowed and share >= SOLO_SHARE:
        scored = [i for i, r in enumerate(rows) if r[2] - r[1] >= MIN_LINE_S and r[0] in sims]
        pos = {i: k for k, i in enumerate(scored)}

        def solo_keep(i):
            s = sims[rows[i][0]]
            if s >= SPK_THRESHOLD:
                return True
            if s < SOLO_THRESHOLD:
                return False
            k = pos[i]
            neigh = [scored[j] for j in (k - 1, k + 1) if 0 <= j < len(scored)]
            return bool(neigh) and all(sims[rows[j][0]] >= SPK_THRESHOLD for j in neigh)
        kept, share, n_unscored = _filter(rows, sims, solo_keep)
    return kept, share, n_unscored


def _filter(rows, sims, keep_fn):
    kept, n_unscored, decision, pending = [], 0, None, []
    for i, r in enumerate(rows):
        if r[2] - r[1] >= MIN_LINE_S:
            if r[0] in sims:
                decision = keep_fn(i)
            else:
                n_unscored += 1
                decision = False
            if pending:
                kept += pending if decision else []
                pending = []
            if decision:
                kept.append(r)
        elif decision is None:
            pending.append(r)  # no decision yet: wait for the first scored line
        elif decision:
            kept.append(r)
    allw = sum(len(r[3].split()) for r in rows)
    return kept, (sum(len(r[3].split()) for r in kept) / allw if allw else 0.0), n_unscored


def is_core(share: float | None, sims: dict[int, float], words: int) -> bool:
    if share is None or not sims or words < CORE_WORDS:
        return False
    v = sorted(sims.values())
    return share >= CORE_SHARE and v[len(v) // 2] >= CORE_MEDIAN_SIM


def load_views() -> dict[str, int]:
    out = {}
    if VIEWS.exists():
        for l in VIEWS.read_text(encoding="utf-8").splitlines():
            r = l.split("\t")
            if len(r) >= 2 and r[1].isdigit():
                out[r[0]] = int(r[1])
    return out


def flags_of(meta: dict, title: str, words: int, duration: float) -> list[str]:
    f = []
    if words < MIN_WORDS:
        f.append("no_speech")
    lang = meta.get("language", "ru")
    if lang != "ru":
        f.append(f"lang_{lang}")
    if meta.get("date", "").startswith("2012") and (lang == "uk" or re.fullmatch(r"[\d\s.\-_]+", title or "")):
        f.append("tv_2012")
    if duration > 0 and words >= MIN_WORDS and words / (duration / 60) < 40:
        f.append("little_speech")
    return f


def probes_all_ru(meta: dict) -> bool:
    p = [x.split(":")[0] for x in meta.get("language_probes", "").split(",") if x]
    return bool(p) and all(x == "ru" for x in p)


def load_tracks() -> dict[str, tuple[str, str, str]]:
    """id -> (format_note, sha256, provenance) of the original-track file (the last row wins).
    Rows written before provenance was recorded count as backfill."""
    out = {}
    if AUDIO_TRACKS.exists():
        for l in AUDIO_TRACKS.read_text(encoding="utf-8").splitlines()[1:]:
            r = l.split("\t")
            if len(r) >= 5 and r[1] == "audio_orig":
                out[r[0]] = (r[3], r[4], r[5] if len(r) > 5 and r[5] else "backfill")
    return out


def orig_problem(vid: str, meta: dict, orig_ids: set, tracks: dict) -> str | None:
    """A video with an original track must have been recognised from it, with evidence:
    dub_not_rerun when the transcript is not from the original track; orig_unverified when the
    file's sha256 does not match a download or verified row whose note contains "original"."""
    if vid not in orig_ids:
        return None
    if meta.get("audio_track") != "original":
        return "dub_not_rerun"
    t = tracks.get(vid)
    sha_t = meta.get("audio_sha256", "")
    if not t or t[2] == "backfill" or "original" not in t[0] or not sha_t or t[1] != sha_t:
        return "orig_unverified"
    return None


def dub_not_rerun(vid: str, meta: dict, orig_ids: set, tracks: dict) -> bool:
    return orig_problem(vid, meta, orig_ids, tracks) is not None


# ---------- text units ----------

def key(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def shingles(s: str, k: int = 8) -> set[str]:
    w = key(s).split()
    return {hashlib.md5(" ".join(w[i:i + k]).encode()).hexdigest()[:12] for i in range(max(len(w) - k + 1, 1))}


def pieces(text: str, target: int) -> list[str]:
    sents = [s for s in SENT_END.split(text) if s]
    out, cur, n = [], [], 0
    for s in sents:
        w = len(s.split())
        if cur and n + w > target * 1.3:
            out.append(" ".join(cur)); cur, n = [], 0
        cur.append(s); n += w
        if n >= target:
            out.append(" ".join(cur)); cur, n = [], 0
    if cur:
        if out and n < target * 0.3:
            out[-1] += " " + " ".join(cur)
        else:
            out.append(" ".join(cur))
    return out


def _hard_cut(words: list[str], limit: int) -> list[str]:
    """Cut a word list into pieces of at most `limit`, at the last sentence end when there is one."""
    out = []
    while len(words) > limit:
        cut = max((i + 1 for i, w in enumerate(words[:limit]) if re.search(r"[.!?…]$", w)), default=limit)
        out.append(words[:cut])
        words = words[cut:]
    if words:
        out.append(words)
    if len(out) >= 2 and len(out[-1]) < SEG_MIN:
        # rebalance a short tail with the piece before it: cut the pair near its middle, at a sentence
        # end when one lies in the middle half, else at the middle word; both halves stay <= limit
        pair = out[-2] + out[-1]
        mid = len(pair) // 2
        ends = [i + 1 for i, w in enumerate(pair[:-1]) if re.search(r"[.!?…]$", w)
                and len(pair) // 4 <= i + 1 <= 3 * len(pair) // 4 and len(pair) - i - 1 <= limit and i + 1 <= limit]
        cut = min(ends, key=lambda c: abs(c - mid)) if ends else mid
        out[-2:] = [pair[:cut], pair[cut:]]
    return [" ".join(p) for p in out]


def answer_segments(rows: list[tuple]) -> list[tuple[float, int, str]]:
    """(start_s, first line_id, text): cut at a sentence end followed by a pause >= SEG_GAP once
    SEG_MIN words are in; never more than SEG_MAX words (a long unpunctuated run is cut at a word
    boundary); a short tail becomes its own segment only if it has SEG_MIN words, else it is
    joined to the previous one only while that stays within SEG_MAX."""
    out, cur, start, lid = [], [], None, None

    def flush():
        nonlocal cur, start, lid
        words = " ".join(cur).split()
        for i, p in enumerate(_hard_cut(words, SEG_MAX)):
            out.append((start, lid, p))
        cur, start, lid = [], None, None

    for i, r in enumerate(rows):
        if start is None:
            start, lid = r[1], r[0]
        cur.append(r[3])
        n = sum(len(x.split()) for x in cur)
        nxt = rows[i + 1][1] if i + 1 < len(rows) else None
        ends_sentence = bool(re.search(r"[.!?…]$", r[3]))
        pause = nxt is None or nxt - r[2] >= SEG_GAP
        if (ends_sentence and n >= SEG_MIN and pause) or n >= SEG_MAX:
            flush()
    if cur:
        tail = " ".join(cur)
        nt = len(tail.split())
        if nt >= SEG_MIN or not out:
            if nt >= SEG_MIN:
                flush()
        elif len(out[-1][2].split()) + nt <= SEG_MAX:
            out[-1] = (out[-1][0], out[-1][1], out[-1][2] + " " + tail)
    return out


def dup_groups(texts: dict[str, str]) -> dict[str, str]:
    """Videos sharing more than half of their 8-word shingles (re-uploads, cut versions) get one
    group id, the smallest video id, so they land in the same split."""
    sh = {v: shingles(t) for v, t in texts.items() if len(t.split()) >= MIN_WORDS}  # empty texts all look alike
    parent = {v: v for v in texts}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    index = defaultdict(list)
    for v, s in sh.items():
        for h in s:
            index[h].append(v)
    for v, s in sh.items():
        common = Counter(u for h in s for u in index[h] if u != v)
        for u, c in common.items():
            if c > 0.5 * min(len(s), len(sh[u])):
                a, b = find(v), find(u)
                parent[max(a, b)] = min(a, b)
    return {v: find(v) for v in texts}


def hash_split(group: str) -> str:
    h = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < TEST_SHARE else "dev" if h < TEST_SHARE + DEV_SHARE else "train"


def assign_splits(dates: dict[str, str], group: dict[str, str], frozen: dict[str, tuple[str, str]]
                  ) -> dict[str, tuple[str, str]]:
    """video -> (group, split). Frozen rows never move. On the first build the newest groups
    (RECENT_SHARE of videos) become test_recent; other videos hash their group into train/dev/test.
    A new video joining a frozen group takes that group's split."""
    out = dict(frozen)
    gsplit = {g: s for g, s in frozen.values()}
    new = [v for v in dates if v not in frozen]
    if not frozen:
        gdate = defaultdict(str)
        for v in new:
            gdate[group[v]] = max(gdate[group[v]], dates[v])
        target, taken = math.ceil(RECENT_SHARE * len(new)), 0
        members = defaultdict(list)
        for v in new:
            members[group[v]].append(v)
        for g in sorted(gdate, key=lambda g: (gdate[g], g), reverse=True):
            if taken >= target:
                break
            gsplit[g] = "test_recent"
            taken += len(members[g])
    for v in new:
        g = group[v]
        out[v] = (g, gsplit.setdefault(g, hash_split(g)))
    return out


# ---------- questions layer ----------

def join_questions(segs: list[dict], records: list[dict]) -> tuple[dict, list[tuple[str, str]]]:
    """Usable record per segment and the coverage of every segment, by the same rule as
    questions_api.readiness: the latest valid record wins when its text and context hashes match
    and its prompt version is current. Coverage kinds: ok, low, abstained (usable records),
    missing, stale, and the latest error reason for segments with only failed attempts."""
    latest_ok, latest_any = {}, {}
    for r in records:
        latest_any[r["id"]] = r
        if "error" not in r:
            latest_ok[r["id"]] = r
    prev = prev_map(segs)
    good, gaps = {}, []
    for s in segs:
        r = latest_ok.get(s["id"])
        if r and r.get("seg_sha") == sha(s["text"]) and r.get("prev_sha") == sha(prev.get(s["id"])) \
                and r.get("prompt_v") in VALID_V:
            good[s["id"]] = r
            gaps.append((s["id"], status_of(r)))
        elif s["id"] not in latest_any:
            gaps.append((s["id"], "missing"))
        elif r is not None or latest_any[s["id"]].get("seg_sha") != sha(s["text"]):
            gaps.append((s["id"], "stale"))
        else:
            gaps.append((s["id"], latest_any[s["id"]].get("error", "error")))
    return good, gaps


class BM25:
    """Okapi BM25 over passages (standard library)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [[w.lower() for w in WORD_RE.findall(d)] for d in docs]
        self.N, self.k1, self.b = len(docs), k1, b
        self.avg = sum(map(len, self.toks)) / max(self.N, 1)
        self.inv = defaultdict(list)
        for i, t in enumerate(self.toks):
            for w, c in Counter(t).items():
                self.inv[w].append((i, c))
        self.idf = {w: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.inv.items()}

    def top(self, query: str, k: int, allow) -> list[int]:
        sc = defaultdict(float)
        for w in {w.lower() for w in WORD_RE.findall(query)}:
            for i, c in self.inv.get(w, ()):
                dl = len(self.toks[i])
                sc[i] += self.idf[w] * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * dl / self.avg))
        return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1]) if allow(i)][:k]


def per_names(texts: list[str]) -> list[bool]:
    """True where a text mentions a person (Natasha NER, PER). The one name filter for questions and
    follow-ups; without natasha the build refuses the sft and dialog exports."""
    try:
        from natasha import Doc, NewsEmbedding, NewsNERTagger, Segmenter
    except ImportError:
        raise Refused("BUILD_NO_NATASHA", "natasha is not installed: questions cannot be checked for names",
                      "pip install -r requirements.txt")
    seg, ner = Segmenter(), NewsNERTagger(NewsEmbedding())
    out = []
    for t in texts:
        if not t:
            out.append(False)
            continue
        d = Doc(t)
        d.segment(seg)
        d.tag_ner(ner)
        out.append(any(s.type == "PER" for s in d.spans))
    return out


# ---------- experimental extras ----------

SECOND_PERSON = {"вы", "вас", "вам", "вами", "ты", "тебя", "тебе", "тобой", "понимаете", "представьте",
                 "смотрите", "знаете", "согласитесь", "заметьте"}
MARKERS = ["ну", "вот", "значит", "понимаете", "так сказать", "в общем", "как бы", "кстати", "собственно"]


def style_profile(units: dict[str, list[tuple[str, str]]]) -> dict:
    """Measurable markers of delivery per split and per era; a description of the corpus,
    never a training target."""
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        zipf_frequency = None

    def stats(texts: list[str]) -> dict:
        joined = " ".join(texts)
        words = [w.lower() for w in WORD_RE.findall(joined)]
        sents = [s for s in SENT_END.split(joined) if s.strip()]
        n = max(len(words), 1)
        low = " " + " ".join(words) + " "
        seg_len = sorted(len(t.split()) for t in texts) or [0]
        return {"words": len(words), "mean_sentence_words": round(n / max(len(sents), 1), 1),
                "markers_per_1000": {m: round(1000 * low.count(f" {m} ") / n, 2) for m in MARKERS},
                "second_person_per_1000": round(1000 * sum(w in SECOND_PERSON for w in words) / n, 2),
                "question_sentence_share": round(sum(s.rstrip().endswith("?") for s in sents) / max(len(sents), 1), 3),
                "segment_words_p10_p50_p90": [seg_len[int(q * (len(seg_len) - 1))] for q in (0.1, 0.5, 0.9)]}
    prof = {"by_split": {sp: stats([t for t, _ in u]) for sp, u in units.items() if u}, "by_era": {}}
    eras = defaultdict(list)
    for t, year in units.get("train", []):
        y = int(year or 0)
        eras["2010-13" if y <= 2013 else "2014-18" if y <= 2018 else "2019+"].append(t)
    prof["by_era"] = {e: stats(ts) for e, ts in sorted(eras.items())}
    if zipf_frequency:
        c = Counter(w.lower() for t, _ in units.get("train", []) for w in WORD_RE.findall(t) if len(w) >= 3)
        tot = sum(c.values()) or 1
        names = set()
        try:
            from natasha import MorphVocab  # noqa: F401  (PER lemmas: dropped below via capitalised forms)
        except ImportError:
            pass
        caps = Counter(w for t, _ in units.get("train", []) for w in WORD_RE.findall(t) if w[:1].isupper())
        names = {w.lower() for w, n in caps.items() if n >= 3 and c[w.lower()] and caps[w] / c[w.lower()] > 0.9}
        ratio = {w: (n / tot * 1e6) / (10 ** zipf_frequency(w, "ru") + 1) for w, n in c.items()
                 if n >= 20 and w not in names}
        prof["top_words_vs_wordfreq"] = [w for w, _ in sorted(ratio.items(), key=lambda x: -x[1])[:30]]
    return prof


# ---------- main ----------

def read_frozen(init: bool) -> dict[str, tuple[str, str]]:
    """video -> (group, split) from data/splits.tsv; refuses without it unless init."""
    if not SPLITS_FILE.exists():
        if not init:
            raise Refused("BUILD_NO_SPLITS", f"{SPLITS_FILE.relative_to(ROOT) if SPLITS_FILE.is_relative_to(ROOT) else SPLITS_FILE}"
                          " is missing; splits must never move", "restore data/splits.tsv, or pass --init-splits on a first build")
        return {}
    frozen = {}
    for l in SPLITS_FILE.read_text(encoding="utf-8").splitlines()[1:]:
        if l.strip():
            v, g, s = l.split("\t")
            frozen[v] = (g, s)
    return frozen


def frozen_matches(parsed: dict, frozen: dict) -> dict[str, set[str]]:
    """video -> ids of other frozen videos sharing more than half of their 8-word shingles."""
    sh = {}
    for v, (_, rows) in parsed.items():
        t = " ".join(r[3] for r in rows)
        if len(t.split()) >= MIN_WORDS:
            sh[v] = shingles(t)
    index = defaultdict(list)
    for u in frozen:
        for h in sh.get(u, ()):
            index[h].append(u)
    out = {}
    for v, s in sh.items():
        common = Counter(u for h in s for u in index.get(h, ()) if u != v)
        hits = {u for u, c in common.items() if c > 0.5 * min(len(s), len(sh[u]))}
        if hits:
            out[v] = hits
    return out


def split_plan(parsed: dict, listing: dict, frozen: dict, st: Counter) -> tuple[dict, set]:
    """(video -> (group, split), split_conflict ids). A video matching frozen groups in different
    splits (its own split counted for a frozen video) is a conflict and left out; a new video
    matching one frozen group joins it; other new videos are grouped among themselves."""
    matches = frozen_matches(parsed, frozen)
    conflicts, groups = set(), {v: g for v, (g, _) in frozen.items()}
    for v, hits in matches.items():
        splits_seen = {frozen[u][1] for u in hits} | ({frozen[v][1]} if v in frozen else set())
        if len(splits_seen) > 1:
            conflicts.add(v)
        elif v not in frozen:
            groups[v] = frozen[min(hits)][0]
    texts = {v: " ".join(r[3] for r in rows) for v, (_, rows) in parsed.items()
             if v not in frozen and v not in groups}
    if texts:
        groups.update(dup_groups(texts))
    dates = {v: parsed[v][0].get("date", "") if v in parsed else "" for v in listing}
    for v in listing:
        groups.setdefault(v, v)
    splits = assign_splits(dates, groups, frozen)
    st["split_new"] = len(splits) - len(frozen)
    st["split_conflict"] = len(conflicts)
    return splits, conflicts


def write_splits(splits: dict, frozen: dict) -> None:
    if splits == frozen and SPLITS_FILE.exists():
        return
    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SPLITS_FILE.with_suffix(".tmp")
    tmp.write_text("video_id\tgroup\tsplit\n" + "".join(f"{v}\t{g}\t{s}\n" for v, (g, s) in sorted(splits.items())),
                   encoding="utf-8")
    os.replace(tmp, SPLITS_FILE)


def thresholds() -> dict:
    return {"voice": SPK_THRESHOLD, "solo_share": SOLO_SHARE, "solo_threshold": SOLO_THRESHOLD,
            "core_share": CORE_SHARE, "core_median_sim": CORE_MEDIAN_SIM, "core_words": CORE_WORDS,
            "segment_words": [SEG_MIN, SEG_MAX], "segment_pause_s": SEG_GAP, "min_score": MIN_SCORE,
            "min_author_share": MIN_AUTHOR_SHARE, "min_line_s": MIN_LINE_S}


def seen_overlap(sh: set, *sets: set) -> int:
    return sum(1 for h in sh if any(h in s for s in sets))


def build(a, out: Path, st: Counter) -> None:
    listing = load_listing()
    files = {p.stem.split("_", 1)[1]: p for p in SRC.glob("*.md")}
    for vid in sorted(set(files) - set(listing)):
        print(f"NOT IN LISTING {files[vid].name}")
        st["not_in_listing"] += 1
        listing[vid] = ("", "")
    parsed = {vid: parse(p) for vid, p in files.items()}

    # frozen splits (data/splits.tsv), read before anything is learned from the corpus
    frozen = read_frozen(a.init_splits)
    splits, conflicts = split_plan(parsed, listing, frozen, st)
    write_splits(splits, frozen)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_ids.txt").write_text("".join(f"{v}\n" for v, (_, s) in sorted(splits.items()) if s == "train"),
                                       encoding="utf-8")
    if a.splits_only:
        return

    spk = load_speakers()
    if spk is None:
        raise Refused("BUILD_NO_SPEAKERS", f"{SPEAKERS.name} is missing: the voice filter cannot run",
                      "run scripts/speakers_colab.py and copy data/speakers.tsv here (--splits-only works without it)")
    tracks = load_tracks()
    orig_ids = {p.stem.split("_", 1)[1] for p in AUDIO_ORIG.glob("*")} if AUDIO_ORIG.exists() else set()
    unchecked = set(ORIG_UNCHECKED.read_text().split()) if ORIG_UNCHECKED.exists() else set()
    solo_off = set(SOLO_OFF.read_text(encoding="utf-8").split()) if SOLO_OFF.exists() else set()
    order = sorted(listing, key=lambda v: (SPLITS.index(splits[v][1]), v))  # train first
    views = load_views()

    # repeated intros/outros: a first/last-2 line seen in 5+ train videos is boilerplate
    edge = Counter()
    for v in order:
        if splits[v][1] == "train" and v in parsed:
            rows = parsed[v][1]
            for r in rows[:2] + rows[-2:]:
                edge[key(r[3])] += 1
    boiler = {k for k, c in edge.items() if c >= 5 and k}

    man = ["video_id\tdate\tduration_s\twords\tlanguage\tsource\taudio_track\tsplit\tgroup\tauthor_share\t"
           "unscored_lines\tflags\tin_default_set\ttier\tviews"]
    flagged, seen = [], {sp: set() for sp in SPLITS}
    seen_seg = {sp: set() for sp in SPLITS}
    files_out = {sp: (out / f"raw{'' if sp == 'train' else '_' + sp}.jsonl").open("w", encoding="utf-8")
                 for sp in SPLITS}
    core_raw = (out / "raw_core_train.jsonl").open("w", encoding="utf-8")
    kept_rows, all_rows, sims_of, in_set = {}, {}, {}, set()
    with (out / "segments.jsonl").open("w", encoding="utf-8") as segf:
        for vid in order:
            dur, title = listing[vid]
            g, sp = splits[vid]
            if vid not in parsed:
                man.append(f"{vid}\t\t{dur}\t0\t\t\t\t{sp}\t{g}\t\t\tmissing\tno\t\t{views.get(vid, '')}")
                flagged.append((vid, title, "missing")); st["missing"] += 1
                continue
            meta, rows = parsed[vid]
            n0 = len(rows)
            rows = [r for i, r in enumerate(rows) if not ((i < 2 or i >= n0 - 2) and key(r[3]) in boiler)]
            st["boiler_dropped"] += n0 - len(rows)
            all_words = sum(len(r[3].split()) for r in rows)
            sims = spk.get(files[vid].stem, {})
            n_unscored, share = 0, None
            all_rows[vid] = rows
            if sims:
                rows, share, n_unscored = filter_speaker_lines(rows, sims, vid not in solo_off)
                st["other_voice_lines"] += len(all_rows[vid]) - len(rows)
                st["lines_without_speaker_score"] += n_unscored
            sims_of[vid] = sims
            try:
                duration = float(dur)
            except ValueError:
                duration = 0.0
            fl = flags_of(meta, title, all_words, duration)
            if not sims and all_words > 0 and "lang_uk" not in fl:
                fl.append("no_speaker_score")
            if share is not None and all_words >= MIN_WORDS and share < MIN_AUTHOR_SHARE:
                fl.append("no_author")
            op = orig_problem(vid, meta, orig_ids, tracks)
            if op:
                fl.append(op)
            if vid in unchecked and not probes_all_ru(meta):
                fl.append("orig_unchecked")
            if vid in conflicts:
                fl.append("split_conflict")
            excluded = [x for x in fl if x in EXCLUDING or x.startswith("lang_")]
            words = sum(len(r[3].split()) for r in rows)
            tier = "core" if is_core(share, sims, words) else "other"
            man.append("\t".join([vid, meta.get("date", ""), dur, str(words), meta.get("language", ""),
                                  meta.get("source", ""), meta.get("audio_track", ""), sp, g,
                                  f"{share:.2f}" if share is not None else "", str(n_unscored),
                                  ",".join(fl), "no" if excluded else "yes", tier, str(views.get(vid, ""))]))
            if fl:
                flagged.append((vid, title, ",".join(fl)))
            if excluded:
                st["excluded"] += 1
                continue
            in_set.add(vid)
            st[f"tier_{tier}"] += 1
            kept_rows[vid] = rows
            st["in_set"] += 1
            st["words"] += words
            text = re.sub(r"\s+", " ", " ".join(r[3] for r in rows)).strip()
            for p in pieces(text, PIECE_WORDS):
                sh = shingles(p)
                if seen_overlap(sh, seen["train"], seen[sp]) > 0.5 * len(sh):
                    st["dup_pieces"] += 1
                    continue
                seen[sp] |= sh
                line = json.dumps({"text": p}, ensure_ascii=False) + "\n"
                files_out[sp].write(line)
                if sp == "train" and tier == "core":
                    core_raw.write(line)
                st[f"raw_{sp}"] += 1
            for seq, (start, lid, s) in enumerate(answer_segments(rows)):
                sh = shingles(s)
                if seen_overlap(sh, seen_seg["train"], seen_seg[sp]) > 0.5 * len(sh):
                    st["dup_segments"] += 1
                    continue
                seen_seg[sp] |= sh
                segf.write(json.dumps({"id": f"{vid}-{seq:03d}", "video_id": vid, "group": g, "split": sp,
                                       "seq": seq, "line_id": lid, "start_s": round(start, 2),
                                       "year": meta.get("date", "")[:4], "tier": tier,
                                       "views": views.get(vid, 0), "text": s}, ensure_ascii=False) + "\n")
                st[f"seg_{sp}"] += 1
    for f in files_out.values():
        f.close()
    core_raw.close()
    (out / "manifest.tsv").write_text("\n".join(man) + "\n", encoding="utf-8")
    write_flagged(flagged)
    segs = [json.loads(l) for l in (out / "segments.jsonl").read_text(encoding="utf-8").splitlines()]
    st["tokens_est_raw_train"] = int(1.6 * sum(len(json.loads(l)["text"].split())
                                               for l in (out / "raw.jsonl").read_text(encoding="utf-8").splitlines()))
    write_spotcheck(listing, splits, parsed, all_rows, kept_rows, sims_of, flagged)
    write_owner_questions()
    trial, trial_dev = trial_ids(segs), trial_dev_ids(segs)
    (out / "trial_ids.txt").write_text("".join(f"{i}\n" for i in trial), encoding="utf-8")
    (out / "trial_dev_ids.txt").write_text("".join(f"{i}\n" for i in trial_dev), encoding="utf-8")
    st["trial_segments"], st["trial_dev_segments"] = len(trial), len(trial_dev)
    info = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "inputs": input_digest(DATA),
            "thresholds": thresholds(), "prompt_versions": sorted(VALID_V)}

    good = {}
    if QFILE.exists():
        records = read_records(QFILE)
        good, cov = join_questions(segs, records)
        kinds = Counter(w for _, w in cov)
        for w, n in kinds.items():
            st[f"q_{w}"] += n
        (out / "questions_gaps.tsv").write_text("".join(f"{i}\t{w}\n" for i, w in cov if w != "ok"), encoding="utf-8")
        if kinds["stale"]:
            ledger = qa.Ledger(qa.SPEND, qa.CEILING_USD)
            per_seg, _ = qa.per_segment_usd(ledger, records)
            print(f"RESPEND {kinds['stale']} segments changed since their questions were paid; "
                  f"re-asking them costs about {kinds['stale'] * per_seg:.3f} USD")
        texts = sorted({q["q"] for r in good.values() for q in r["questions"]} |
                       {r.get("followup") or "" for r in good.values()})
        named = {t for t, n in zip(texts, per_names(texts)) if n}
        st["q_with_name_dropped"] = sum(1 for r in good.values() for q in r["questions"] if q["q"] in named)
        sft_pairs = write_sft(out, segs, good, named, st)
        write_trial(out, segs, good, named, trial, trial_dev, st)
        coverage_report(segs, good, sft_pairs, st)
        write_questions_sample(sft_pairs)
        if "sft_rag" in a.extras:
            extra("sft_rag", st, lambda: write_sft_rag(out, segs, sft_pairs, st))
        if "dialogs" in a.extras:
            extra("dialogs", st, lambda: write_dialogs(out, segs, good, named, st))
    if "style" in a.extras:
        extra("style_profile", st, lambda: write_style(out, segs))
    if "tts" in a.extras:
        extra("tts_clips", st, lambda: write_tts(out, listing, kept_rows, all_rows, sims_of, parsed, st))
    info["counts"] = dict(sorted(st.items()))
    (out / "build_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


def usable(r: dict, named: set) -> list[dict]:
    """Questions of a record that go to sft: score >= MIN_SCORE and no person named."""
    return [q for q in r.get("questions", []) if q["score"] >= MIN_SCORE and q["q"] not in named]


def sft_row(s: dict, q: dict) -> str:
    return json.dumps({"messages": [{"role": "user", "content": q["q"]},
                                    {"role": "assistant", "content": s["text"]}]}, ensure_ascii=False) + "\n"


def write_sft(out: Path, segs: list[dict], good: dict, named: set, st: Counter) -> list[tuple[dict, dict]]:
    """sft{,_dev,_test,_test_recent}.jsonl with a row-aligned manifest each
    (segment_id, question_index, video_id, tier)."""
    name = lambda sp: f"sft{'' if sp == 'train' else '_' + sp}"
    f = {sp: (out / f"{name(sp)}.jsonl").open("w", encoding="utf-8") for sp in SPLITS}
    m = {sp: (out / f"{name(sp)}.manifest.tsv").open("w", encoding="utf-8") for sp in SPLITS}
    for x in m.values():
        x.write("segment_id\tquestion_index\tvideo_id\ttier\n")
    pairs = []
    for s in segs:
        r = good.get(s["id"])
        if not r:
            continue
        for qi, q in enumerate(r["questions"]):
            if q not in usable(r, named):
                continue
            f[s["split"]].write(sft_row(s, q))
            m[s["split"]].write(f"{s['id']}\t{qi}\t{s['video_id']}\t{s.get('tier', '')}\n")
            pairs.append((s, q))
            st[f"sft_{s['split']}"] += 1
            st["tokens_est_sft_" + s["split"]] += int(1.6 * (len(s["text"].split()) + len(q["q"].split())))
    for x in [*f.values(), *m.values()]:
        x.close()
    return pairs


def write_trial(out: Path, segs: list[dict], good: dict, named: set, trial: list[str], trial_dev: list[str],
                st: Counter) -> None:
    """sft_trial.jsonl (trial train segments) and sft_trial_dev.jsonl (trial dev segments), score >= 4,
    plus trial_manifest.tsv; prints the dev pair count C3 needs (>= 20 pairs from >= 2 videos)."""
    byid = {s["id"]: s for s in segs}
    man = ["file\tsegment_id\tvideo_id\tgroup\tsplit\tquestion_index"]
    for fname, ids in (("sft_trial.jsonl", trial), ("sft_trial_dev.jsonl", trial_dev)):
        n = 0
        with (out / fname).open("w", encoding="utf-8") as f:
            for i in ids:
                s, r = byid.get(i), good.get(i)
                if not s or not r:
                    continue
                for qi, q in enumerate(r["questions"]):
                    if q in usable(r, named):
                        f.write(sft_row(s, q))
                        man.append(f"{fname}\t{i}\t{s['video_id']}\t{s['group']}\t{s['split']}\t{qi}")
                        n += 1
        st[f"pairs_{fname.removesuffix('.jsonl')}"] = n
    (out / "trial_manifest.tsv").write_text("\n".join(man) + "\n", encoding="utf-8")
    dev_videos = {l.split("\t")[2] for l in man[1:] if l.startswith("sft_trial_dev")}
    n_dev = st["pairs_sft_trial_dev"]
    verdict = "ok" if n_dev >= 20 and len(dev_videos) >= 2 else "C3 inconclusive"
    print(f"TRIAL train_pairs={st['pairs_sft_trial']} dev_pairs={n_dev} dev_videos={len(dev_videos)} c3={verdict}")
    if st["pairs_sft_trial"] < 250:
        print("TRIAL fewer than 250 train pairs: extend trial_ids (more core train segments) and rerun questions")


def coverage_report(segs: list[dict], good: dict, sft_pairs: list, st: Counter) -> None:
    """Share of segments with at least one sft pair, videos represented and unique answer words, per tier."""
    with_pair = {s["id"] for s, _ in sft_pairs}
    for tier in ("core", "other"):
        ts = [s for s in segs if s.get("tier") == tier and s["split"] == "train"]
        if not ts:
            continue
        hit = [s for s in ts if s["id"] in with_pair]
        st[f"cov_{tier}_segments_with_pair_pct"] = round(100 * len(hit) / len(ts))
        st[f"cov_{tier}_videos_with_pair"] = len({s["video_id"] for s in hit})
        st[f"cov_{tier}_videos"] = len({s["video_id"] for s in ts})
        st[f"cov_{tier}_unique_answer_words"] = len({w.lower() for s in hit for w in WORD_RE.findall(s["text"])})
    st["sft_pairs_all"] = len(sft_pairs)
    st["sft_videos_all"] = len({s["video_id"] for s, _ in sft_pairs})


def trial_ids(segs: list[dict], n: int = 300, per_video: int = 10) -> list[str]:
    """Segments for the trial fine-tune: train, core tier, most-viewed videos first, at most
    per_video from one video so the trial sees many talks."""
    byv = defaultdict(list)
    for s in segs:
        if s["split"] == "train" and s.get("tier") == "core":
            byv[s["video_id"]].append(s)
    out = []
    for v in sorted(byv, key=lambda v: -byv[v][0].get("views", 0)):
        ss = byv[v]
        step = max(1, len(ss) // per_video)
        out += [x["id"] for x in ss[::step][:per_video]]
        if len(out) >= n:
            break
    return out[:n]


def trial_dev_ids(segs: list[dict], n_other: int = 2) -> list[str]:
    """Dev segments for the trial: every core dev segment (C3 needs >= 20 pairs from >= 2 videos),
    then the n_other most-viewed dev segments of other videos."""
    core = [s["id"] for s in segs if s["split"] == "dev" and s.get("tier") == "core"]
    other = sorted((s for s in segs if s["split"] == "dev" and s.get("tier") != "core"),
                   key=lambda s: (-s.get("views", 0), s["id"]))
    return core + [s["id"] for s in other[:n_other]]


def extra(name: str, st: Counter, fn) -> None:
    """Experimental outputs: a failure is reported and never blocks the core files."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        print(f"WARN extra {name} failed: {type(e).__name__}: {e}")
        st[f"extra_failed_{name}"] += 1


REASONS = {"no_speech": "речи нет или почти нет", "lang_uk": "украинский язык, не расшифрован: проверить, есть ли там речь автора",
           "lang_nn": "речь не распознана как язык (музыка, шум)", "lang_en": "английская речь",
           "tv_2012": "запись местного ТВ 2012", "little_speech": "мало речи на минуту ролика",
           "no_author": "голоса автора меньше 20 % речи (его реплики всё равно взяты)",
           "dub_not_rerun": "распознан английский дубляж, оригинальная дорожка ещё не распознана",
           "no_speaker_score": "нет оценки голоса: проверка говорящего не прошла",
           "orig_unchecked": "YouTube не дал проверить дорожки, и пробы языка не все русские",
           "orig_unverified": "оригинальная дорожка скачана, но нет доказательства, что это оригинал",
           "split_conflict": "похож на ролики из разных частей разбиения (train/dev/test)",
           "missing": "нет расшифровки"}


def write_flagged(flagged):
    REPORTS.mkdir(exist_ok=True)
    rows = []
    for v, t, why in flagged:
        rs = [REASONS.get(x, x) for x in why.split(",")]
        excl = any(x in EXCLUDING or x.startswith("lang_") for x in why.split(","))
        rows.append(f"| [{t or v}](https://www.youtube.com/watch?v={v}) | {'нет' if excl else 'да'} | {'; '.join(rs)} |")
    tmp = REPORTS / "flagged.local.md.tmp"
    tmp.write_text("# Ролики с отметками\n\nНичего не удалено: расшифровки в data/transcripts_asr/, отметки в "
                   "exports/dataset/v1/manifest.tsv. «В наборе: нет» — ролик вне обучающего набора по умолчанию.\n\n"
                   f"Всего: {len(rows)}.\n\n| Ролик | В наборе | Почему |\n|---|---|---|\n" + "\n".join(rows) + "\n",
                   encoding="utf-8")
    os.replace(tmp, REPORTS / "flagged.local.md")


def hms(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def write_spotcheck(listing, splits, parsed, all_rows, kept_rows, sims_of, flagged):
    """20 dropped and 20 kept lines, stratified by era, from train/dev only, with links."""
    rnd = random.Random(7)
    era = lambda v: (lambda y: "2010-13" if y <= 2013 else "2014-18" if y <= 2018 else "2019+")(
        int((parsed[v][0].get("date") or "0")[:4] or 0))
    kept, dropped = defaultdict(list), defaultdict(list)
    for v, rows in all_rows.items():
        if splits[v][1] not in ("train", "dev") or not sims_of.get(v) or v not in kept_rows:
            continue
        ks = {r[0] for r in kept_rows.get(v, [])}
        for r in rows:
            if r[2] - r[1] >= MIN_LINE_S and r[0] in sims_of[v]:
                (kept if r[0] in ks else dropped)[era(v)].append((v, r, sims_of[v][r[0]]))

    def pick(pool, n):
        eras = sorted(pool)
        out = []
        for i in range(n):
            e = eras[i % len(eras)] if eras else None
            if e and pool[e]:
                out.append(pool[e].pop(rnd.randrange(len(pool[e]))))
        return out
    line = lambda v, r, s: (f"| [{hms(r[1])}](https://www.youtube.com/watch?v={v}&t={int(r[1])}s) | "
                            f"{s:.2f} | {r[3][:160].replace('|', '/')} |")
    body = ["# Проверка фильтра голоса\n", "Отметьте строки, где голос определён неверно. Если среди "
            "«оставленных» больше 2 из 20 — не автор, фильтр пересматривается.\n",
            "## Оставлены (считаются голосом автора)\n", "| Время | Сходство | Текст |", "|---|---|---|"]
    body += [line(*x) for x in pick(kept, 20)]
    body += ["\n## Выброшены (считаются чужим голосом)\n", "| Время | Сходство | Текст |", "|---|---|---|"]
    body += [line(*x) for x in pick(dropped, 20)]
    body += ["\n## Ролики, пропущенные целиком (украинский, ТВ 2012, без речи)\n"]
    body += [f"- [{t or v}](https://www.youtube.com/watch?v={v}) — {why}" for v, t, why in flagged
             if any(x in why for x in ("lang_uk", "tv_2012", "no_speech"))]
    (REPORTS / "speaker_spotcheck.local.md").write_text("\n".join(body) + "\n", encoding="utf-8")


def write_owner_questions():
    p = REPORTS / "owner_questions.local.md"
    if not p.exists():
        p.write_text("# Ваши вопросы для слепой проверки\n\nНапишите до 20 вопросов, которые вы задали бы автору, "
                     "не заглядывая в расшифровки: по одному на строку, можно и такие, на которые он, возможно, "
                     "никогда не отвечал. На них потом сравниваются модели: без обучения и дообученная.\n\n1. \n",
                     encoding="utf-8")


def write_questions_sample(sft_pairs):
    """20 emitted train/dev pairs (the exact rows in sft*.jsonl), full answers; sampled ids saved."""
    rnd = random.Random(11)
    pool = [(s, q) for s, q in sft_pairs if s["split"] in ("train", "dev")]
    pick = rnd.sample(pool, min(20, len(pool)))
    fmt = lambda s, q: (f"**Вопрос ({q['score']}):** {q['q']}\n\n**Ответ** ([ролик](https://www.youtube.com/watch?v="
                        f"{s['video_id']}&t={int(s['start_s'])}s)): {s['text']}\n\n---\n")
    body = ["# Выборка пар вопрос-ответ\n\n20 случайных пар ровно в том виде, в каком они идут в обучение "
            "(оценка 4-5). Отметьте негодные: если их больше 4 из 20 — подключаем второго судью.\n"]
    body += [f"### {i + 1}\n\n" + fmt(*x) for i, x in enumerate(pick)]
    (REPORTS / "questions_sample.local.md").write_text("\n".join(body), encoding="utf-8")
    (REPORTS / "questions_sample_ids.local.tsv").write_text(
        "".join(f"{i + 1}\t{s['id']}\t{q['q']}\n" for i, (s, q) in enumerate(pick)), encoding="utf-8")


def write_sft_rag(out, segs, sft_pairs, st):
    """sft with 2-3 retrieved passages from other train videos; the query is the question only."""
    train = [s for s in segs if s["split"] == "train"]
    bm = BM25([s["text"] for s in train])
    f = {sp: (out / f"sft_rag{'' if sp == 'train' else '_' + sp}.jsonl").open("w", encoding="utf-8") for sp in SPLITS}
    for s, q in sft_pairs:
        ids = bm.top(q["q"], 3, lambda i: train[i]["group"] != s["group"])
        ctx = "\n\n".join(train[i]["text"] for i in ids)
        f[s["split"]].write(json.dumps({"messages": [
            {"role": "user", "content": f"Материалы:\n{ctx}\n\nВопрос: {q['q']}"},
            {"role": "assistant", "content": s["text"]}], "ctx_ids": [train[i]["id"] for i in ids]},
            ensure_ascii=False) + "\n")
        st[f"sft_rag_{s['split']}"] += 1
    for x in f.values():
        x.close()


def write_dialogs(out, segs, good, named, st):
    """Experimental: 3 consecutive segments; turns 2-3 need a follow-up scored >= MIN_SCORE; questions
    and follow-ups naming a person are left out (the same filter as sft)."""
    f = {sp: (out / f"dialogs{'' if sp == 'train' else '_' + sp}.jsonl").open("w", encoding="utf-8") for sp in SPLITS}
    byv = defaultdict(list)
    for s in segs:
        byv[s["video_id"]].append(s)
    for vs in byv.values():
        for i in range(0, len(vs) - 2, 3):
            trio = vs[i:i + 3]
            if trio[2]["seq"] - trio[0]["seq"] != 2:
                continue
            first = sorted(usable(good.get(trio[0]["id"], {}), named), key=lambda q: -q["score"])
            fus = [good.get(x["id"], {}) for x in trio[1:]]
            if not first or not all(r.get("followup") and r["followup"] not in named
                                    and (r.get("followup_score") or 0) >= MIN_SCORE for r in fus):
                continue
            msgs = [{"role": "user", "content": first[0]["q"]}, {"role": "assistant", "content": trio[0]["text"]}]
            for r, x in zip(fus, trio[1:]):
                msgs += [{"role": "user", "content": r["followup"]}, {"role": "assistant", "content": x["text"]}]
            f[trio[0]["split"]].write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
            st[f"dialog_{trio[0]['split']}"] += 1
    for x in f.values():
        x.close()


def write_style(out, segs):
    units = defaultdict(list)
    for s in segs:
        units[s["split"]].append((s["text"], s.get("year", "")))
    prof = style_profile(units)
    (out / "style_profile.json").write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
    tr = prof["by_split"].get("train", {})
    md = ["# Паспорт стиля (обучающая часть)\n", "Описание корпуса, не цель обучения.\n",
          f"- Средняя длина предложения: {tr.get('mean_sentence_words')} слов",
          f"- Обращений к слушателю на 1000 слов: {tr.get('second_person_per_1000')}",
          f"- Доля вопросительных предложений: {tr.get('question_sentence_share')}",
          f"- Длина ответа (10/50/90 %): {tr.get('segment_words_p10_p50_p90')} слов",
          "- Словечки на 1000 слов: " + ", ".join(f"{k} {v}" for k, v in (tr.get("markers_per_1000") or {}).items()),
          "- Его слова чаще, чем в обычном русском: " + ", ".join(prof.get("top_words_vs_wordfreq", [])),
          "\n## По годам\n"]
    for e, x in prof["by_era"].items():
        md.append(f"- {e}: предложение {x['mean_sentence_words']} слов, обращений {x['second_person_per_1000']}"
                  f"/1000, «ну» {x['markers_per_1000']['ну']}/1000")
    (REPORTS / "style_profile.local.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def write_tts(out, listing, kept_rows, all_rows, sims_of, parsed, st):
    """Author lines 3-15 s with measured bounds, similarity >= 0.6, neighbours kept too, only from
    videos listed in data/voice_sources.tsv (only the author speaks there)."""
    sources = {l.split("\t")[0] for l in VOICE_SOURCES.read_text(encoding="utf-8").splitlines()[1:] if l.strip()} \
        if VOICE_SOURCES.exists() else set()
    lines = ["video_id\taudio_track\tstart_s\tend_s\tsimilarity\ttext"]
    for v, rows in kept_rows.items():
        if v not in sources:
            continue
        ks = {r[0] for r in rows}
        allr = all_rows[v]
        pos = {r[0]: i for i, r in enumerate(allr)}
        for r in rows:
            sim = sims_of.get(v, {}).get(r[0])
            i = pos[r[0]]
            neigh = [allr[j][0] for j in (i - 1, i + 1) if 0 <= j < len(allr)]
            if r[4] and sim is not None and sim >= TTS_MIN_SIM and TTS_MIN_S <= r[2] - r[1] <= TTS_MAX_S \
                    and all(n in ks for n in neigh):
                lines.append(f"{v}\t{parsed[v][0].get('audio_track', '')}\t{r[1]:.2f}\t{r[2]:.2f}\t{sim:.3f}\t{r[3]}")
    (out / "tts_clips.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    st["tts_clips"] = len(lines) - 1


def _rename(src: Path, dst: Path, tries: int = 6) -> None:
    """os.replace with retries: on Windows a reader (indexer, antivirus) can hold a file briefly."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.2 * 2 ** i)


def reconcile_leftovers(parent: Path, out: Path) -> None:
    """A killed swap leaves .old-* (the previous build) or .build-* (an unfinished stage)."""
    olds = sorted(parent.glob(".old-*"))
    if olds and not out.exists():
        print(f"WARN previous build restored from {olds[-1].name} (a swap was interrupted)")
        _rename(olds[-1], out)
        olds = olds[:-1]
    for p in [*olds, *parent.glob(".build-*")]:
        print(f"WARN removing leftover {p.name}")
        shutil.rmtree(p, ignore_errors=True)


def swap_in(stage: Path, out: Path, rename=_rename) -> None:
    """Promote the stage folder; if the second rename fails the previous build is put back."""
    if not out.exists():
        rename(stage, out)
        return
    old = out.parent / f".old-{time.time_ns()}-{os.getpid()}"
    rename(out, old)
    try:
        rename(stage, out)
    except BaseException:
        if not out.exists():
            rename(old, out)
        raise
    shutil.rmtree(old, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-only", action="store_true", help="freeze splits and write train_ids.txt, then stop")
    ap.add_argument("--init-splits", action="store_true", help="first build: create data/splits.tsv")
    ap.add_argument("--extras", default="", help="comma list of opt-in outputs: sft_rag,dialogs,tts,style")
    a = ap.parse_args(argv)
    a.extras = {x.strip() for x in a.extras.split(",") if x.strip()}
    bad = a.extras - {"sft_rag", "dialogs", "tts", "style"}
    if bad:
        ap.error(f"unknown extras: {sorted(bad)}")
    st = Counter()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    reconcile_leftovers(OUT.parent, OUT)
    stage = OUT.parent / f".build-{time.time_ns()}-{os.getpid()}"
    stage.mkdir()
    try:
        build(a, stage, st)
        if a.splits_only:
            OUT.mkdir(parents=True, exist_ok=True)
            _rename(stage / "train_ids.txt", OUT / "train_ids.txt")
        else:
            need = ["manifest.tsv", "segments.jsonl", "raw.jsonl", "build_info.json"]
            missing = [n for n in need if not (stage / n).exists()]
            if missing:
                raise Refused("BUILD_INCOMPLETE", f"build incomplete, nothing swapped: {missing}", "see the errors above")
            swap_in(stage, OUT)
    except Refused as e:
        print(f"{e.code}: {e.msg}", file=sys.stderr)
        print(f"fix: {e.fix}", file=sys.stderr)
        return 1
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    print("SUMMARY " + " ".join(f"{k}={v}" for k, v in sorted(st.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
