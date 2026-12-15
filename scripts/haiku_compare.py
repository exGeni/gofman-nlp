"""Blind comparison: the Haiku persona (scripts/persona.py) against adapter D on the same conversations.

  python scripts/haiku_compare.py --d st_d.jsonl --samples raw_core_train.jsonl --out chat_haiku.local.md

Reads D's selftest records (event "turn", variant "D", conv, msg_i, user, answer), replays every conversation
through the persona with its own history, writes the persona's records next to --out (.haiku.jsonl), then a
report: per user message two answers as X and Y in a seeded random order, the key in <out>.key.json. All
answers are generated, not the author's words; the report holds real names from the corpus and stays local.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import persona  # noqa: E402


def load_d(path: Path) -> dict[int, list[dict]]:
    convs: dict[int, list[dict]] = {}
    for l in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(l) if l.strip() else {}
        if r.get("event") == "turn" and r.get("variant") == "D":
            convs.setdefault(r["conv"], []).append(r)
    return {c: sorted(rs, key=lambda r: r["msg_i"]) for c, rs in sorted(convs.items())}


def run(p, convs: dict[int, list[dict]], out: Path) -> list[dict]:
    recs = []
    with out.open("w", encoding="utf-8") as f:
        for c, rs in convs.items():
            hist: list[dict] = []
            for r in rs:
                t = p.answer(hist, r["user"])
                hist += [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": t.answer}]
                rec = {"synthetic": True, "event": "turn", "variant": "H", "model": p.model, "conv": c,
                       "msg_i": r["msg_i"], "user": r["user"], "answer": t.answer,
                       "answer_words": len(t.answer.split()), "calls": t.calls, "opened": t.opened,
                       "usage": t.usage, "usd": round(persona.cost_usd(t.usage), 5), "s": t.seconds,
                       "stop_reason": t.stop_reason}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                recs.append(rec)
                print(f"{c}.{r['msg_i']} {len(t.calls)} calls {t.seconds} s {rec['answer_words']} words", flush=True)
    return recs


def report(convs: dict[int, list[dict]], hrecs: list[dict], seed: int = 7) -> tuple[str, dict]:
    h = {(r["conv"], r["msg_i"]): r for r in hrecs}
    rng, key = random.Random(seed), {}
    usd = sum(r["usd"] for r in hrecs)
    out = ["# Нейрогоффман: Haiku с мозгом против модели D, вслепую", "",
           "Оба ответа сгенерированы, это не слова автора. X и Y перемешаны в каждой реплике; ключ в отдельном файле.",
           f"Ответов Haiku: {len(hrecs)}, стоимость прогона ${usd:.3f}.", "",
           "Ответ: строка на реплику вида `1.1 X` — какой ответ лучше (ближе к нему, интереснее, точнее по фактам); "
           "можно `1.1 =` или с комментарием."]
    for c, rs in convs.items():
        for r in rs:
            k = (c, r["msg_i"])
            if k not in h:
                continue
            pair = [("D", r["answer"]), ("H", h[k]["answer"])]
            rng.shuffle(pair)
            key[f"{c + 1}.{r['msg_i'] + 1}"] = {"X": pair[0][0], "Y": pair[1][0]}
            out += ["", f"## {c + 1}.{r['msg_i'] + 1}", "", f"**Вопрос:** {r['user']}"]
            for lab, (_, ans) in zip(("X", "Y"), pair):
                out += ["", f"### {lab} ({len((ans or '').split())} слов)", "", ans or "_(пусто)_"]
    return "\n".join(out) + "\n", key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=Path.home() / "gofman/chat/pack")
    ap.add_argument("--gb", default=str(Path.home() / "gofman/graph/gb"))
    a = ap.parse_args(argv)
    convs = load_d(a.d)
    p = persona.make(a.pack, [a.gb], a.samples)
    hrecs = run(p, convs, a.out.with_suffix(".haiku.jsonl"))
    text, key = report(convs, hrecs)
    a.out.write_text(text, encoding="utf-8")
    a.out.with_suffix(".key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
