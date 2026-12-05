"""Side-by-side report of the chat v2 comparison run (scripts/chat_colab.py --selftest --variants ...).

  python scripts/chat_compare.py <selftest jsonl>... --out reports/chat_v2.local.md

Per user message: A, B and C answers in the open with their word counts; C and D (the long-form adapter) also
blind, as X and Y in a seeded random order, the key in <out>.key.json. A table of answer words per variant on top.
The report holds real names from the corpus: it stays local (reports/ is git-ignored), for the owner's read.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path


def load(paths: list[Path]) -> list[dict]:
    recs = []
    for p in paths:
        recs += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in recs if r.get("event") == "turn" and r.get("variant")]


def report(recs: list[dict], seed: int = 7) -> tuple[str, dict]:
    by: dict[tuple, dict[str, dict]] = {}
    for r in recs:
        by.setdefault((r["conv"], r["msg_i"]), {})[r["variant"]] = r
    variants = sorted({r["variant"] for r in recs})
    rng = random.Random(seed)
    key, out = {}, ["# Чат v2: сравнение вариантов", "",
                    "A — как было; B — подробный рассказ; C — B + связи из графа; D — C с новым адаптером "
                    "(длинные монологи). Ответы сгенерированы, не слова автора.", "",
                    "| вариант | ответов | слов, медиана | слов, макс | связей в подсказке, медиана |", "|---|---|---|---|---|"]
    for v in variants:
        rs = [r for r in recs if r["variant"] == v]
        w = [r.get("answer_words", len((r.get("answer") or "").split())) for r in rs]
        e = [r["edges_used"] for r in rs if r.get("edges_used") is not None] or [0]
        out.append(f"| {v} | {len(rs)} | {statistics.median(w):.0f} | {max(w)} | {statistics.median(e):.0f} |")
    for k in sorted(by):
        row = by[k]
        first = next(iter(row.values()))
        out += ["", f"## Разговор {k[0] + 1}, реплика {k[1] + 1}", "", f"**Вопрос:** {first['user']}"]
        for v in ("A", "B", "C"):
            if v in row:
                out += ["", f"### {v} ({row[v].get('answer_words', 0)} слов)", "", row[v].get("answer") or "_(пусто)_"]
        if "C" in row and "D" in row:
            pair = ["C", "D"]
            rng.shuffle(pair)
            key[f"{k[0]}.{k[1]}"] = {"X": pair[0], "Y": pair[1]}
            for lab, v in zip(("X", "Y"), pair):
                out += ["", f"### вслепую {lab}", "", row[v].get("answer") or "_(пусто)_"]
    if key:
        out += ["", "---", "", "Вслепую: для каждой реплики, где есть X и Y, ответьте строкой вида `1.1 X` "
                "(какой из двух ближе к его манере долгого монолога: развитие мысли, отступления, возвраты)."]
    return "\n".join(out) + "\n", key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    recs = load(a.logs)
    if not recs:
        print("COMPARE_EMPTY: no selftest turns with a variant in these files", file=sys.stderr)
        return 3
    text, key = report(recs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    Path(str(a.out) + ".key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"COMPARE {a.out}: {len(recs)} answers, {len(key)} blind pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
