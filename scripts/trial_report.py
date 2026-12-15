"""Trial fine-tune: freeze its inputs, build the owner's blind ballot, score his marks (local).

  freeze  Copies the trial's exact inputs into exports/trial/inputs/ with their sha256 (inputs.json),
          before the first GPU run; refuses to overwrite unless --refreeze:
            sft_trial.jsonl, sft_trial_dev.jsonl   from exports/dataset/v1/ (scripts/build_dataset.py)
            questions.jsonl   20 questions: the owner's (reports/owner_questions.local.md; at most half of
                              them and never leaving fewer than 5 sealed for the final evaluation), then fill
                              questions from sft_trial_dev, most-viewed videos first, at most 2 per video
                              (the cap is raised evenly while fewer than 20; the raised cap is recorded)
            owner_sealed.txt  the owner's questions kept back for the fine-tune plan's evaluation
            fewshot.json      4 core train monologue segments for the few-shot base, from train videos with
                              no trial segment and no fill question, closest to the train style profile
  report  Reads exports/trial/<run>/answers.jsonl of every completed run (finetune_trial_colab.py,
          downloaded from Colab), checks that they hold the same 20 questions and the frozen input
          hashes, and writes the blind read: reports/finetune_trial.local.md (per question one A/B pair
          per run: few-shot base vs tuned, order random with a fixed seed), the key
          reports/finetune_trial_key.local.tsv and a ballot reports/finetune_trial_ballot.local.tsv.
  score   --marks <file>: the owner's chat reply lines `<q>.<pair> <A|B|0>` with optional `x<letters>` for
          unusable answers (`3.2 A`, `3.2 0 xB`, `3.3 0 xAB`; Cyrillic А/В accepted), collected into one file,
          or the ballot TSV qnum<TAB>pair<TAB>best<TAB>unusable. Scores exactly the runs named in the key
          (run_id column) and refuses if one is gone. Prints the accepted marks back first, then, per run: tuned wins of 20, unusable tuned answers, C3 status,
          whether the adapter works (>= 14 wins, <= 3 unusable, C3 passed or inconclusive) and the chance
          that at least one of two adapters passes by luck.

Exit: 0 ok, 1 inputs or answers do not match (or malformed marks), 3 refused (already frozen; no usable run
to report; empty key; a run of the key is gone).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V1 = ROOT / "exports" / "dataset" / "v1"
TRIAL = ROOT / "exports" / "trial"
INPUTS = TRIAL / "inputs"
REPORTS = ROOT / "reports"
OWNER_Q = REPORTS / "owner_questions.local.md"
N_QUESTIONS, FILL_PER_VIDEO, OWNER_MAX, OWNER_SEALED_MIN = 20, 2, 10, 5
N_FEWSHOT, FEW_MIN_W, FEW_MAX_W = 4, 120, 320
WIN_MIN, UNUSABLE_MAX = 14, 3
SEED = 3407
WORD_RE = re.compile(r"[А-Яа-яЁёA-Za-z]+")
SENT_END = re.compile(r"(?<=[.!?…])\s+")
MARKERS = ["ну", "вот", "значит", "понимаете", "так сказать", "в общем", "как бы"]
SECOND = {"вы", "вас", "вам", "вами", "ты", "тебя", "тебе", "понимаете", "представьте", "смотрите", "знаете"}


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def owner_questions(path: Path = OWNER_Q) -> list[str]:
    if not path.exists():
        return []
    out = []
    for l in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*\d+[.)]\s*(.+?)\s*$", l)
        if m and len(m.group(1)) > 3:
            out.append(m.group(1))
    return out


def split_owner(qs: list[str]) -> tuple[list[str], list[str]]:
    """(to the trial, sealed): at most half and at most OWNER_MAX go to the trial; at least
    OWNER_SEALED_MIN stay sealed."""
    n = max(0, min(len(qs) // 2, len(qs) - OWNER_SEALED_MIN, OWNER_MAX))
    return qs[:n], qs[n:]


def fill_questions(dev_pairs: list[dict], need: int, per_video: int = FILL_PER_VIDEO) -> tuple[list[dict], int]:
    """(questions, cap used): distinct questions from dev pairs, most-viewed videos first, at most `cap`
    per video; the cap is raised by one at a time while fewer than `need` are found."""
    byv = defaultdict(list)
    for p in dev_pairs:
        if p["q"] not in {x["q"] for x in byv[p["video_id"]]}:
            byv[p["video_id"]].append(p)
    order = sorted(byv, key=lambda v: (-byv[v][0].get("views", 0), v))
    cap = per_video
    while True:
        out = [p for v in order for p in byv[v][:cap]]
        if len(out) >= need or cap >= max((len(x) for x in byv.values()), default=0):
            break
        cap += 1
    # take round-robin by video so a raised cap spreads evenly
    rr, i = [], 0
    while len(rr) < min(need, len(out)):
        for v in order:
            if i < min(cap, len(byv[v])) and len(rr) < need:
                rr.append(byv[v][i])
        i += 1
    return rr, cap


def style_features(text: str) -> list[float]:
    words = [w.lower() for w in WORD_RE.findall(text)]
    n = max(len(words), 1)
    sents = [s for s in SENT_END.split(text) if s.strip()]
    low = " " + " ".join(words) + " "
    return [n / max(len(sents), 1), 1000 * sum(low.count(f" {m} ") for m in MARKERS) / n,
            1000 * sum(w in SECOND for w in words) / n]


def pick_fewshot(segs: list[dict], banned_videos: set, n: int = N_FEWSHOT) -> list[dict]:
    """n train monologue segments from distinct videos outside the trial and fill questions, core tier
    first, closest to the mean style of core train segments."""
    train = [s for s in segs if s["split"] == "train"]
    ref_pool = [s for s in train if s.get("tier") == "core"] or train
    feats = [style_features(s["text"]) for s in ref_pool]
    mean = [sum(f[i] for f in feats) / len(feats) for i in range(3)]
    sd = [math.sqrt(sum((f[i] - mean[i]) ** 2 for f in feats) / len(feats)) or 1.0 for i in range(3)]

    def dist(s):
        f = style_features(s["text"])
        return sum(((f[i] - mean[i]) / sd[i]) ** 2 for i in range(3))
    cands = [s for s in train if s["video_id"] not in banned_videos
             and FEW_MIN_W <= len(s["text"].split()) <= FEW_MAX_W]
    cands.sort(key=lambda s: (s.get("tier") != "core", dist(s), s["id"]))
    out, used = [], set()
    for s in cands:
        if s["video_id"] not in used:
            out.append(s)
            used.add(s["video_id"])
        if len(out) == n:
            break
    return out


def freeze(a) -> int:
    inputs = Path(a.inputs)
    if (inputs / "inputs.json").exists() and not a.refreeze:
        print(f"TRIAL_FROZEN: {inputs / 'inputs.json'} exists; the trial inputs never change after a GPU run",
              file=sys.stderr)
        print("fix: pass --refreeze only if no GPU run used them yet", file=sys.stderr)
        return 3
    v1 = Path(a.v1)
    segs = jl(v1 / "segments.jsonl")
    byid = {s["id"]: s for s in segs}
    man = [l.split("\t") for l in (v1 / "trial_manifest.tsv").read_text(encoding="utf-8").splitlines()[1:] if l]
    train_rows = jl(v1 / "sft_trial.jsonl")
    dev_rows = jl(v1 / "sft_trial_dev.jsonl")
    dev_man = [m for m in man if m[0] == "sft_trial_dev.jsonl"]
    if len(dev_man) != len(dev_rows):
        print("TRIAL_MISMATCH: trial_manifest.tsv does not match sft_trial_dev.jsonl", file=sys.stderr)
        return 1
    dev_pairs = [{"q": r["messages"][0]["content"], "video_id": m[2], "segment_id": m[1],
                  "views": byid.get(m[1], {}).get("views", 0)} for r, m in zip(dev_rows, dev_man)]
    to_trial, sealed = split_owner(owner_questions(Path(a.owner)))
    fill, cap = fill_questions(dev_pairs, N_QUESTIONS - len(to_trial))
    qs = [{"qnum": i + 1, "q": q, "source": "owner"} for i, q in enumerate(to_trial)]
    qs += [{"qnum": len(qs) + i + 1, "q": p["q"], "source": "fill", "video_id": p["video_id"],
            "segment_id": p["segment_id"]} for i, p in enumerate(fill)]
    if len(qs) < N_QUESTIONS:
        print(f"WARN only {len(qs)} questions available (need {N_QUESTIONS})", file=sys.stderr)
    trial_videos = {m[2] for m in man}
    few = pick_fewshot(segs, trial_videos | {q.get("video_id") for q in qs})
    inputs.mkdir(parents=True, exist_ok=True)
    (inputs / "sft_trial.jsonl").write_bytes((v1 / "sft_trial.jsonl").read_bytes())
    (inputs / "sft_trial_dev.jsonl").write_bytes((v1 / "sft_trial_dev.jsonl").read_bytes())
    (inputs / "questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs),
                                            encoding="utf-8")
    (inputs / "owner_sealed.txt").write_text("".join(q + "\n" for q in sealed), encoding="utf-8")
    (inputs / "fewshot.json").write_text(json.dumps([{"id": s["id"], "video_id": s["video_id"], "text": s["text"]}
                                                     for s in few], ensure_ascii=False, indent=1), encoding="utf-8")
    files = ["sft_trial.jsonl", "sft_trial_dev.jsonl", "questions.jsonl", "fewshot.json"]
    info = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sha256": {f: sha_file(inputs / f) for f in files},
            "pairs_train": len(train_rows), "pairs_dev": len(dev_rows),
            "dev_videos": len({p["video_id"] for p in dev_pairs}),
            "questions_owner": len(to_trial), "questions_fill": len(fill), "fill_cap_per_video": cap,
            "owner_sealed": len(sealed), "fewshot_ids": [s["id"] for s in few]}
    (inputs / "inputs.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    c3 = "ok" if info["pairs_dev"] >= 20 and info["dev_videos"] >= 2 else "inconclusive"
    print(f"FROZEN pairs_train={info['pairs_train']} pairs_dev={info['pairs_dev']} dev_videos={info['dev_videos']} "
          f"c3={c3} questions={len(qs)} (owner {len(to_trial)}, fill {len(fill)}, cap {cap}) "
          f"sealed={len(sealed)} fewshot={len(few)}")
    return 0


def load_runs(trial: Path, inputs_sha: dict) -> list[dict]:
    """Completed runs: exports/trial/<run>/summary.json + answers.jsonl, newest per tag."""
    runs = {}
    for d in sorted(p for p in trial.iterdir() if p.is_dir() and p.name != "inputs"):
        sp, ap = d / "summary.json", d / "answers.jsonl"
        if not sp.exists() or not ap.exists():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        s["dir"], s["answers"] = d, jl(ap)
        s["run_id"] = d.name
        runs[s.get("tag", d.name)] = s
    out = []
    for tag, s in sorted(runs.items()):
        if s.get("inputs_sha256") != inputs_sha:
            raise ValueError(f"run {s['dir'].name} used other inputs than exports/trial/inputs/")
        out.append(s)
    return out


def blind(a) -> int:
    trial = Path(a.trial)
    info = json.loads((trial / "inputs" / "inputs.json").read_text(encoding="utf-8"))
    qs = jl(trial / "inputs" / "questions.jsonl")
    try:
        runs = load_runs(trial, info["sha256"])
    except ValueError as e:
        print(f"TRIAL_MISMATCH: {e}", file=sys.stderr)
        return 1
    usable = [r for r in runs if not r.get("stopped_early") and not r.get("nan_loss")]
    skipped = [r for r in runs if r not in usable]
    want = {q["qnum"]: q["q"] for q in qs}
    for r in usable:
        got = {}
        for x in r["answers"]:
            got.setdefault(x["qnum"], {})[x["arm"]] = x
        if set(got) != set(want) or any(set(v) != {"base", "tuned"} for v in got.values()) \
                or any(got[n]["base"]["q"] != want[n] for n in got):
            print(f"TRIAL_MISMATCH: run {r['dir'].name} does not hold the same {len(want)} questions with both arms",
                  file=sys.stderr)
            return 1
        r["by_q"] = got
    if not usable:
        print("TRIAL_NOTHING_TO_SCORE: оценивать нечего, no completed run without stopped_early or nan_loss", file=sys.stderr)
        return 3
    rnd = random.Random(SEED)
    key, ballot = ["qnum\tpair\tA\tB\trun\trun_id"], ["qnum\tpair\tbest\tunusable"]
    md = ["# Слепое сравнение: проба дообучения\n",
          "В каждой паре два ответа на один вопрос: один — модель без обучения (с примерами его речи в подсказке), "
          "другой — дообученная. Какой где — не сказано.\n",
          "Для каждой пары: какой ответ больше похож на автора (A, B или 0 — ни один), и какие ответы негодные "
          "(бессмыслица, не по-русски, обрыв).\n",
          "Ответьте в чат строками вида `3.1 A`, `3.2 0 xB` (вопрос.пара, лучший, x и негодные буквы). "
          "Пустая строка не нужна; можно все пары подряд.\n"]
    for q in qs:
        md.append(f"\n## Вопрос {q['qnum']}\n\n**{q['q']}**\n")
        for pi, r in enumerate(usable, 1):
            arms = ["base", "tuned"]
            rnd.shuffle(arms)
            key.append(f"{q['qnum']}\t{pi}\t{arms[0]}\t{arms[1]}\t{r['tag']}\t{r['run_id']}")
            ballot.append(f"{q['qnum']}\t{pi}\t\t")
            md.append(f"### Пара {q['qnum']}.{pi}\n")
            for letter, arm in zip("AB", arms):
                md.append(f"**{letter}:** {r['by_q'][q['qnum']][arm]['text']}\n")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "finetune_trial.local.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (REPORTS / "finetune_trial_key.local.tsv").write_text("\n".join(key) + "\n", encoding="utf-8")
    (REPORTS / "finetune_trial_ballot.local.tsv").write_text("\n".join(ballot) + "\n", encoding="utf-8")
    print(f"REPORT questions={len(qs)} pairs_per_question={len(usable)} runs={[r['tag'] for r in usable]} "
          f"skipped={[(r['tag'], 'stopped_early' if r.get('stopped_early') else 'nan_loss') for r in skipped]}")
    return 0


def p_at_least(k: int, n: int = N_QUESTIONS) -> float:
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


MARK_RE = re.compile(r"^(\d+)\.(\d+)\s+([AB0АВ])(?:\s+[xх]([ABАВ]+))?$", re.I)
CYR = str.maketrans("АВаb", "ABAB")


def read_marks(path: Path, n_pairs: int) -> dict[tuple[int, int], tuple[str, set]]:
    """Reply lines `3.2 A` / `3.2 0 xB` or ballot TSV rows; every pair once, none missing."""
    out = {}
    for ln, l in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not l.strip() or l.startswith("qnum"):
            continue
        m = MARK_RE.match(l.strip())
        if m:
            best = {"0": "none"}.get(m.group(3), m.group(3).upper().translate(CYR))
            unus = set((m.group(4) or "").upper().translate(CYR))
            r = [m.group(1), m.group(2)]
        else:
            r = l.split("\t")
            if len(r) < 3 or not r[0].isdigit() or not r[1].isdigit():
                raise ValueError(f"line {ln}: expected `<q>.<pair> <A|B|0> [x<letters>]`, got {l.strip()[:40]!r}")
            best = r[2].strip()
            unus = {x.strip() for x in (r[3] if len(r) > 3 else "").split(",") if x.strip()}
        if best not in ("A", "B", "none") or not unus <= {"A", "B"}:
            raise ValueError(f"line {ln}: best must be A, B or 0; unusable letters A and/or B")
        k = (int(r[0]), int(r[1]))
        if k in out and out[k] != (best, unus):
            raise ValueError(f"line {ln}: conflicting marks for pair {k[0]}.{k[1]}")
        if k[0] < 1 or k[0] > N_QUESTIONS or k[1] < 1 or k[1] > n_pairs:
            raise ValueError(f"line {ln}: no pair {k[0]}.{k[1]} on the ballot")
        out[k] = (best, unus)
    missing = [(q, p) for q in range(1, N_QUESTIONS + 1) for p in range(1, n_pairs + 1) if (q, p) not in out]
    if missing:
        raise ValueError(f"missing marks for {len(missing)} pairs: "
                         + ", ".join(f"{q}.{p}" for q, p in missing[:12]) + (" …" if len(missing) > 12 else ""))
    return out


def c3_status(run: dict) -> str:
    pb, pa = run.get("ppl_before"), run.get("ppl_after")
    if run.get("dev_pairs", 0) < 20 or run.get("dev_videos", 0) < 2 or pb is None or pa is None:
        return "inconclusive"
    return "passed" if pa <= pb else "failed"


def score(a) -> int:
    key = [l.split("\t") for l in (REPORTS / "finetune_trial_key.local.tsv").read_text(encoding="utf-8")
           .splitlines()[1:] if l]
    if not key:
        print("TRIAL_NOTHING_TO_SCORE: оценивать нечего, the key is empty (run `report` first)", file=sys.stderr)
        return 3
    pairs = sorted({int(k[1]) for k in key})
    try:
        marks = read_marks(Path(a.marks), len(pairs))
    except ValueError as e:
        print(f"MARKS_INVALID: {e}", file=sys.stderr)
        return 1
    trial = Path(a.trial)
    sha = json.loads((trial / "inputs" / "inputs.json").read_text(encoding="utf-8"))["sha256"]
    runs = {}
    for rid, tag in sorted({(k[5] if len(k) > 5 else "", k[4]) for k in key}):
        d = trial / rid if rid else None
        if d is None or not (d / "summary.json").exists() or not (d / "answers.jsonl").exists():
            print(f"TRIAL_RUN_GONE: run {rid or tag + ' (key without run_id)'} of the key is gone", file=sys.stderr)
            return 3
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        if s.get("inputs_sha256") != sha:
            print(f"TRIAL_RUN_GONE: run {rid} used other inputs", file=sys.stderr)
            return 3
        runs[tag] = s
    print("MARKS accepted: " + " ".join(f"{q}.{p} {'0' if b == 'none' else b}{' x' + ''.join(sorted(u)) if u else ''}"
                                        for (q, p), (b, u) in sorted(marks.items())))
    res = defaultdict(Counter)
    for qnum, pair, la, lb, tag in ((int(k[0]), int(k[1]), k[2], k[3], k[4]) for k in key):
        best, unus = marks[(qnum, pair)]
        arm_of = {"A": la, "B": lb}
        if best != "none" and arm_of[best] == "tuned":
            res[tag]["wins"] += 1
        res[tag]["unusable"] += sum(arm_of[x] == "tuned" for x in unus)
        res[tag]["unusable_base"] += sum(arm_of[x] == "base" for x in unus)
    working = []
    print(f"TRIAL RESULT (20 questions; an adapter works with >= {WIN_MIN} tuned wins, <= {UNUSABLE_MAX} unusable, "
          f"C3 passed or inconclusive)")
    for tag, c in sorted(res.items()):
        c3 = c3_status(runs.get(tag, {}))
        ok = c["wins"] >= WIN_MIN and c["unusable"] <= UNUSABLE_MAX and c3 != "failed"
        if ok:
            working.append((c["wins"], tag))
        print(f"  {tag}: tuned wins {c['wins']}/20, unusable tuned {c['unusable']} (base {c['unusable_base']}), "
              f"C3 {c3} -> {'WORKS' if ok else 'does not work'}")
    p1 = p_at_least(WIN_MIN)
    print(f"  chance by luck: one adapter {p1:.3f}; at least one of {len(res)} {1 - (1 - p1) ** len(res):.3f} "
          f"(both pairs share the same 20 questions)")
    if working:
        best = max(working, key=lambda x: (x[0], "9b" in x[1]))
        print(f"  default for the fine-tune plan: {best[1]}")
    else:
        print("  no adapter works: the numbers and the options (continued pre-training, more epochs, a larger "
              "model) go to the owner")
    print("  questions: the full DeepSeek run goes ahead regardless (owner, uc2a); this result decides how the "
          "remaining Colab units are spent")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--v1", default=str(V1))
    f.add_argument("--inputs", default=str(INPUTS))
    f.add_argument("--owner", default=str(OWNER_Q))
    f.add_argument("--refreeze", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--trial", default=str(TRIAL))
    s = sub.add_parser("score")
    s.add_argument("--marks", required=True)
    s.add_argument("--trial", default=str(TRIAL))
    a = ap.parse_args(argv)
    return {"freeze": freeze, "report": blind, "score": score}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
