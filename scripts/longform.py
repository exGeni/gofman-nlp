"""Long-form training pairs for chat v2 step D (plan approved by the owner 2026-12-05).

The trial pairs are 40-400 words; the author's manner lives in long monologues. This takes contiguous author-only
stretches of 1200-2400 words from the long train-split videos, most-viewed first (data/popularity.tsv: one yt-dlp
metadata pass, no downloads), at most 3 windows a video, and turns each into one SFT pair: a viewer's question
(DeepSeek, through scripts/questions_api.py's client, ledger and 4 USD ceiling, off-peak only) and his words.
Held-out long videos (dev, test, test_recent splits) give windows for perplexity only.

  python scripts/longform.py windows            # exports/longform/windows.jsonl (+ heldout.jsonl), no network
  python scripts/longform.py questions          # one question per window, appended to exports/longform/questions.jsonl
  python scripts/longform.py inputs             # exports/longform/inputs/: trial inputs + long pairs, frozen hashes

Everything written is private (exports/ is git-ignored). Exit 0 ok, 3 refused (code on stderr).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as bd  # noqa: E402
import questions_api as qa  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "exports" / "longform"
TRIAL_INPUTS = ROOT / "exports" / "trial" / "inputs"
MIN_WORDS, TARGET_WORDS, MAX_WORDS = 1200, 1800, 2400
PER_VIDEO, N_WINDOWS = 3, 60
SHORT_OTHER = 4  # another voice's line of at most this many words ("Да.") is dropped, not a break
HELDOUT_QUESTION = "Расскажи об этом подробно."


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def runs(rows: list[tuple], sims: dict[int, float] | None) -> list[list[tuple]]:
    """Contiguous stretches of the author's lines. A line without a similarity (too short to measure, or no
    speaker data for the video) counts as his; a measured other voice breaks the stretch unless it is short."""
    out, cur = [], []
    for r in rows:
        line_id, text = r[0], r[3]
        sim = (sims or {}).get(line_id)
        if sim is None or sim >= bd.SPK_THRESHOLD:
            if text.strip():
                cur.append(r)
        elif len(text.split()) > SHORT_OTHER:
            if cur:
                out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def cut(run: list[tuple], lo: int = MIN_WORDS, target: int = TARGET_WORDS, hi: int = MAX_WORDS) -> list[list[tuple]]:
    """Windows of whole lines: close at the first line end past target words, never past hi; a tail under lo is
    dropped."""
    out, cur, n = [], [], 0
    for r in run:
        w = len(r[3].split())
        if cur and n + w > hi:
            if n >= lo:
                out.append(cur)
            cur, n = [], 0
        cur.append(r)
        n += w
        if n >= target:
            out.append(cur)
            cur, n = [], 0
    if cur and n >= lo:
        out.append(cur)
    return out


def popularity(p: Path) -> dict[str, int]:
    out = {}
    for l in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
        r = l.split("\t")
        if len(r) >= 2 and r[1].isdigit():
            out[r[0]] = int(r[1])
    return out


def select(videos: list[tuple[str, int, list[list[tuple]]]], n: int = N_WINDOWS, per_video: int = PER_VIDEO):
    """videos: (video_id, views, windows); most viewed first, at most per_video each, n in all."""
    out = []
    for vid, views, wins in sorted(videos, key=lambda v: -v[1]):
        for k, w in enumerate(wins[:per_video]):
            if len(out) >= n:
                return out
            out.append((vid, views, k, w))
    return out


def as_record(vid: str, views: int, k: int, w: list[tuple]) -> dict:
    text = " ".join(r[3].strip() for r in w)
    return {"id": f"{vid}-L{k}", "video_id": vid, "views": views, "start_s": round(w[0][1], 1),
            "end_s": round(w[-1][2], 1), "words": len(text.split()), "text": text}


def cmd_windows(a) -> int:
    split = {r["video_id"]: r["split"] for r in csv.DictReader((bd.DATA / "splits.tsv").open(encoding="utf-8"),
                                                                 delimiter="\t")}
    views = popularity(bd.DATA / "popularity.tsv")
    speakers = bd.load_speakers() or {}
    train, held = [], []
    for f in sorted(bd.SRC.glob("*.md")):
        meta, rows = bd.parse(f)
        vid = meta.get("video_id", "")
        if vid not in views:
            continue
        wins = [w for r in runs(rows, speakers.get(f.stem)) for w in cut(r)]
        (train if split.get(vid) == "train" else held).append((vid, views[vid], wins))
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = select(train, a.n)
    recs = [as_record(*c) for c in chosen]
    (OUT / "windows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
                                       encoding="utf-8")
    hrecs = [as_record(*c) for c in select(held, 10 ** 6)]
    (OUT / "heldout.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in hrecs),
                                       encoding="utf-8")
    vids = {r["video_id"] for r in recs}
    print(f"WINDOWS train={len(recs)} from {len(vids)} videos (of {len(train)} long train videos), words "
          f"{sum(r['words'] for r in recs)}, views min {min((r['views'] for r in recs), default=0)}; "
          f"heldout={len(hrecs)} from {len({r['video_id'] for r in hrecs})} videos")
    return 0


def best_question(r: dict) -> str | None:
    qs = [q for q in r.get("questions") or [] if (q.get("score") or 0) >= qa.MIN_SCORE]
    return max(qs, key=lambda q: q["score"])["q"] if qs else None


def cmd_questions(a) -> int:
    wins = jl(OUT / "windows.jsonl")
    have = {r["id"] for r in jl(OUT / "questions.jsonl") if best_question(r)}
    todo = [w for w in wins if w["id"] not in have][:a.limit or None]
    if not todo:
        print("QUESTIONS nothing to do")
        return 0
    lock = qa.RunLock(qa.LOCK)
    try:
        lock.acquire()
        if qa.is_peak() and not a.allow_peak:
            raise qa.Refused("QAPI_PEAK", "DeepSeek peak hours now", "rerun off-peak (UTC 04-06 or 10-01 Mon-Fri)")
        ledger = qa.Ledger(qa.SPEND, a.max_usd)
        k, _ = qa.key()
    except qa.Refused as e:
        lock.release()
        print(f"{e.code}: {e.msg}\nfix: {e.fix}", file=sys.stderr)
        return 3
    stop = qa.Stop()
    ledger.charge_open()
    cl = qa.Client(k, ledger, stop, qa.Limiter(4, stop), a.allow_peak)
    ok = 0
    wl = threading.Lock()
    try:
        from concurrent.futures import ThreadPoolExecutor
        with (OUT / "questions.jsonl").open("a", encoding="utf-8") as out, ThreadPoolExecutor(4) as pool:
            def job(w):
                nonlocal ok
                r = qa.one(cl, w, None)
                if r.get("error") == "stopped":
                    return
                with wl:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                    out.flush()
                    ok += bool(best_question(r))
            list(pool.map(job, todo))
    finally:
        lock.release()
    print(f"QUESTIONS asked={len(todo)} usable={ok} usd_total={ledger.total():.3f} stop={stop.reason or '-'}")
    return 0


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cmd_inputs(a) -> int:
    wins = {w["id"]: w for w in jl(OUT / "windows.jsonl")}
    qs = {}
    for r in jl(OUT / "questions.jsonl"):  # the latest usable record per window wins
        q = best_question(r)
        if q and r["id"] in wins:
            qs[r["id"]] = q
    pairs = [{"messages": [{"role": "user", "content": qs[i]}, {"role": "assistant", "content": wins[i]["text"]}]}
             for i in wins if i in qs]
    held = [{"messages": [{"role": "user", "content": HELDOUT_QUESTION}, {"role": "assistant", "content": h["text"]}]}
            for h in jl(OUT / "heldout.jsonl")]
    if not pairs or not held:
        print(f"LONGFORM_EMPTY: pairs={len(pairs)} heldout={len(held)}", file=sys.stderr)
        return 3
    inp = OUT / "inputs"
    shutil.rmtree(inp, ignore_errors=True)
    inp.mkdir(parents=True)
    trial = (TRIAL_INPUTS / "sft_trial.jsonl").read_text(encoding="utf-8")
    (inp / "sft_trial.jsonl").write_text(trial + "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs),
                                         encoding="utf-8")
    (inp / "sft_trial_dev.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in held),
                                             encoding="utf-8")
    for f in ("questions.jsonl", "fewshot.json"):
        shutil.copyfile(TRIAL_INPUTS / f, inp / f)
    info = json.loads((TRIAL_INPUTS / "inputs.json").read_text(encoding="utf-8"))
    info.update(frozen_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                sha256={f: sha_file(inp / f) for f in ("sft_trial.jsonl", "sft_trial_dev.jsonl", "questions.jsonl",
                                                       "fewshot.json")},
                pairs_train=len(trial.splitlines()) + len(pairs), pairs_long=len(pairs), pairs_dev=len(held),
                dev_note="dev = held-out long windows (dev/test/test_recent long videos), for perplexity only")
    (inp / "inputs.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"INPUTS {inp}: short {len(trial.splitlines())} + long {len(pairs)} train pairs, {len(held)} held-out")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("windows")
    w.add_argument("--n", type=int, default=N_WINDOWS)
    q = sub.add_parser("questions")
    q.add_argument("--limit", type=int, default=0)
    q.add_argument("--max-usd", type=float, default=qa.CEILING_USD)
    q.add_argument("--allow-peak", action="store_true")
    sub.add_parser("inputs")
    a = ap.parse_args(argv)
    return {"windows": cmd_windows, "questions": cmd_questions, "inputs": cmd_inputs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
