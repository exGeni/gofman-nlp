"""Long-form windows for chat v2 step D: synthetic lines only."""
import longform as lf


def row(i, words, text="слово"):
    return (i, float(i), float(i) + 1, " ".join([text] * words), True)


def test_runs_break_only_on_a_measured_other_voice():
    rows = [row(0, 10), row(1, 10), row(2, 2, "да"), row(3, 10), row(4, 8, "другой"), row(5, 10)]
    sims = {0: 0.7, 1: 0.6, 2: 0.1, 4: 0.1}  # 3 and 5 unmeasured: his; 2 short: dropped; 4 long: a break
    got = lf.runs(rows, sims)
    assert [[r[0] for r in run] for run in got] == [[0, 1, 3], [5]]
    assert [[r[0] for r in run] for run in lf.runs(rows, None)] == [[0, 1, 2, 3, 4, 5]]


def test_cut_closes_past_target_never_past_max_and_drops_short_tail():
    run = [row(i, 100) for i in range(45)]  # 4500 words
    wins = lf.cut(run, lo=1200, target=1800, hi=2400)
    assert [sum(len(r[3].split()) for r in w) for w in wins] == [1800, 1800]  # the 900-word tail is dropped
    big = [row(0, 1000), row(1, 1000), row(2, 1000)]
    assert [len(w) for w in lf.cut(big, lo=1200, target=2500, hi=2400)] == [2]  # 3000 > hi: closes at 2000


def test_select_most_viewed_first_with_a_cap_per_video():
    vids = [("a", 10, ["a0", "a1"]), ("b", 99, ["b0", "b1", "b2", "b3"]), ("c", 50, ["c0"])]
    got = [(v, k) for v, _, k, _ in lf.select(vids, n=5, per_video=3)]
    assert got == [("b", 0), ("b", 1), ("b", 2), ("c", 0), ("a", 0)]


def test_best_question_needs_a_good_score():
    assert lf.best_question({"questions": [{"q": "А?", "score": 3}, {"q": "Б?", "score": 5}]}) == "Б?"
    assert lf.best_question({"questions": [{"q": "А?", "score": 3}]}) is None
    assert lf.best_question({"error": "x"}) is None


def test_compare_report_blind_pairs(tmp_path):
    import json
    import chat_compare as cmp
    recs = []
    for v, ans in (("A", "раз"), ("B", "раз два"), ("C", "раз два три"), ("D", "четыре пять шесть семь")):
        recs.append({"event": "turn", "variant": v, "conv": 0, "msg_i": 0, "user": "Вопрос?", "answer": ans,
                     "answer_words": len(ans.split()), "edges_used": 2 if v in "CD" else 0})
    f = tmp_path / "st.jsonl"
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    out = tmp_path / "r.md"
    assert cmp.main([str(f), "--out", str(out)]) == 0
    text, key = out.read_text(encoding="utf-8"), json.loads((tmp_path / "r.md.key.json").read_text())
    assert "| D | 1 | 4 | 4 | 2 |" in text and "### вслепую X" in text and "### D" not in text
    assert sorted(key["0.0"].values()) == ["C", "D"]
