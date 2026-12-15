"""Trial runner helpers and the blind report (synthetic data only)."""
import json
import math
from types import SimpleNamespace

import pytest

import finetune_trial_colab as ft
import trial_report as tr


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_callback_stops_inside_budget_and_on_nan():
    clk = Clock()
    cb = ft.TimeBudgetCallback(ft.Budget(100.0, clk), reserve_s=30)
    control = SimpleNamespace(should_training_stop=False)
    for _ in range(10):
        cb.on_step_begin(None, None, control)
        clk.t += 10
        cb.on_step_end(None, None, control)
        if control.should_training_stop:
            break
    assert control.should_training_stop and cb.stopped_for_time and clk.t <= 70  # 30 reserve + one 10 s step
    c2 = SimpleNamespace(should_training_stop=False)
    cb.on_log(None, None, c2, logs={"loss": float("nan")})
    assert c2.should_training_stop and cb.nan
    assert cb.on_train_begin(None, None, c2) is None  # every other Trainer event is a no-op


def test_ppl_and_clean():
    assert abs(ft.ppl_from_losses([1.0, 3.0], [1, 1]) - math.exp(2.0)) < 1e-9
    assert abs(ft.ppl_from_losses([1.0, 3.0], [3, 1]) - math.exp(1.5)) < 1e-9
    assert ft.ppl_from_losses([], []) is None
    assert ft.clean("<think>\n\n</think>\n\nОтвет.<|im_end|>") == "Ответ."


def test_projection_from_4b_phases():
    p = ft.project({"phase_minutes": {"load": 2, "base_answers": 4, "tuned_answers": 3, "ppl_before": 1,
                                      "ppl_after": 1, "train": 10}})
    assert p["T4"] > p["L4"] > 0


def test_owner_split_keeps_five_sealed():
    assert tr.split_owner([f"q{i}" for i in range(12)]) == ([f"q{i}" for i in range(6)], [f"q{i}" for i in range(6, 12)])
    assert tr.split_owner([f"q{i}" for i in range(6)])[0] == ["q0"]
    assert tr.split_owner(["a", "b", "c"]) == ([], ["a", "b", "c"])
    assert len(tr.split_owner([f"q{i}" for i in range(40)])[0]) == 10


def test_fill_cap_raised_evenly():
    pairs = [{"q": f"{v}{i}?", "video_id": v, "views": vw} for v, vw in [("a", 9), ("b", 5)] for i in range(15)]
    qs, cap = tr.fill_questions(pairs, 20)
    assert len(qs) == 20 and cap == 10
    per = {v: sum(q["video_id"] == v for q in qs) for v in "ab"}
    assert per == {"a": 10, "b": 10}
    qs, cap = tr.fill_questions(pairs, 4)
    assert cap == 2 and [q["video_id"] for q in qs] == ["a", "b", "a", "b"]


def text_of(tag, arm, qnum):
    return f"ответ {['4b16', '9b4'].index(tag)}{'x' if arm == 'base' else 'y'}{qnum}"


def make_trial(tmp_path, tags=("4b16", "9b4"), drop=None, stopped=None):
    inputs = tmp_path / "trial" / "inputs"
    inputs.mkdir(parents=True)
    qs = [{"qnum": i + 1, "q": f"вопрос {i + 1}?", "source": "fill"} for i in range(20)]
    (inputs / "questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs),
                                            encoding="utf-8")
    sha = {"questions.jsonl": tr.sha_file(inputs / "questions.jsonl")}
    (inputs / "inputs.json").write_text(json.dumps({"sha256": sha}), encoding="utf-8")
    for tag in tags:
        d = tmp_path / "trial" / f"{tag}-run"
        d.mkdir()
        rows = [{"qnum": q["qnum"], "q": q["q"], "arm": arm, "text": text_of(tag, arm, q["qnum"])}
                for q in qs for arm in ("base", "tuned") if not (drop == tag and q["qnum"] == 20 and arm == "tuned")]
        (d / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                         encoding="utf-8")
        (d / "summary.json").write_text(json.dumps({"tag": tag, "inputs_sha256": sha, "dev_pairs": 30, "dev_videos": 3,
                                                    "ppl_before": 10.0, "ppl_after": 9.0,
                                                    "stopped_early": int(stopped == tag)}), encoding="utf-8")
    return tmp_path / "trial"


@pytest.fixture
def reports(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "REPORTS", tmp_path / "reports")
    return tmp_path / "reports"


def test_report_is_blind_and_key_maps_back(tmp_path, reports):
    trial = make_trial(tmp_path)
    assert tr.main(["report", "--trial", str(trial)]) == 0
    md = (reports / "finetune_trial.local.md").read_text(encoding="utf-8")
    assert "4b16" not in md and "9b4" not in md and "base" not in md and "tuned" not in md.replace("дообученная", "")
    key = [l.split("\t") for l in (reports / "finetune_trial_key.local.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    assert len(key) == 40
    q1 = md.split("### Пара 1.1")[1].split("### Пара 1.2")[0]
    a_text = q1.split("**A:** ")[1].split("\n")[0]
    k = next(x for x in key if x[0] == "1" and x[1] == "1")
    assert a_text == text_of(k[4], k[2], 1)


def test_report_refuses_mismatched_answers(tmp_path, reports, capsys):
    trial = make_trial(tmp_path, drop="9b4")
    assert tr.main(["report", "--trial", str(trial)]) == 1
    assert "TRIAL_MISMATCH" in capsys.readouterr().err


def test_stopped_run_is_left_out_of_the_ballot(tmp_path, reports):
    trial = make_trial(tmp_path, stopped="9b4")
    assert tr.main(["report", "--trial", str(trial)]) == 0
    key = (reports / "finetune_trial_key.local.tsv").read_text(encoding="utf-8").splitlines()[1:]
    assert len(key) == 20 and all(l.endswith("\t4b16\t4b16-run") for l in key)


def marks_for(reports, tuned_wins: dict, unusable: dict | None = None):
    key = [l.split("\t") for l in (reports / "finetune_trial_key.local.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    pair_of = {}
    lines = ["qnum\tpair\tbest\tunusable"]
    for q, p, a, b, tag, *_ in key:
        pair_of[tag] = p
        tuned = "A" if a == "tuned" else "B"
        base = "B" if tuned == "A" else "A"
        best = tuned if int(q) <= tuned_wins[tag] else base
        unus = tuned if int(q) > 20 - (unusable or {}).get(tag, 0) else ""
        lines.append(f"{q}\t{p}\t{best}\t{unus}")
    m = reports / "marks.tsv"
    m.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return m


@pytest.mark.parametrize("wins,unusable,works", [(13, 0, False), (14, 0, True), (14, 4, False)])
def test_score_threshold(tmp_path, reports, capsys, wins, unusable, works):
    trial = make_trial(tmp_path, tags=("4b16",))
    tr.main(["report", "--trial", str(trial)])
    m = marks_for(reports, {"4b16": wins}, {"4b16": unusable})
    assert tr.main(["score", "--marks", str(m), "--trial", str(trial)]) == 0
    out = capsys.readouterr().out
    assert f"tuned wins {wins}/20" in out and (("-> WORKS" in out) == works)


def test_score_rejects_malformed_and_duplicate_marks(tmp_path, reports, capsys):
    trial = make_trial(tmp_path, tags=("4b16",))
    tr.main(["report", "--trial", str(trial)])
    m = reports / "marks.tsv"
    m.write_text("1\t1\tC\t\n", encoding="utf-8")
    assert tr.main(["score", "--marks", str(m), "--trial", str(trial)]) == 1
    m.write_text("1\t1\tA\t\n1\t1\tB\t\n", encoding="utf-8")
    assert tr.main(["score", "--marks", str(m), "--trial", str(trial)]) == 1
    m.write_text("1\t1\tA\t\n", encoding="utf-8")  # 19 pairs missing
    assert tr.main(["score", "--marks", str(m), "--trial", str(trial)]) == 1
    assert capsys.readouterr().err.count("MARKS_INVALID") == 3


def test_c3_failure_makes_an_adapter_ineligible(tmp_path, reports, capsys):
    trial = make_trial(tmp_path, tags=("4b16",))
    s = trial / "4b16-run" / "summary.json"
    d = json.loads(s.read_text())
    d["ppl_after"] = 11.0
    s.write_text(json.dumps(d))
    tr.main(["report", "--trial", str(trial)])
    m = marks_for(reports, {"4b16": 18})
    tr.main(["score", "--marks", str(m), "--trial", str(trial)])
    assert "C3 failed -> does not work" in capsys.readouterr().out


def test_score_reads_reply_lines_in_parts(tmp_path, reports, capsys):
    trial = make_trial(tmp_path, tags=("4b16",))
    assert tr.main(["report", "--trial", str(trial)]) == 0
    key = [l.split("\t") for l in (reports / "finetune_trial_key.local.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    assert all(k[5] == "4b16-run" for k in key)
    tuned = {int(k[0]): "A" if k[2] == "tuned" else "B" for k in key}
    lines = [f"{q}.1 {tuned[q]}" if q <= 15 else f"{q}.1 0 x{tuned[q]}" for q in range(1, 21)]
    lines[0] = lines[0].replace("A", "А").replace("B", "В")  # Cyrillic letters from a phone keyboard
    m = reports / "reply.txt"
    m.write_text("\n".join(lines[:10]) + "\n\n" + "\n".join(lines[10:]) + "\n" + lines[3] + "\n", encoding="utf-8")
    assert tr.main(["score", "--marks", str(m), "--trial", str(trial)]) == 0
    out = capsys.readouterr().out
    assert "MARKS accepted: 1.1 " in out and "tuned wins 15/20, unusable tuned 5" in out
    m.write_text("\n".join(lines[:10]) + "\n", encoding="utf-8")
    assert tr.main(["score", "--marks", str(m), "--trial", str(trial)]) == 1
    assert "missing marks for 10 pairs: 11.1, 12.1" in capsys.readouterr().err


def test_score_refuses_when_a_key_run_is_gone_and_report_with_no_runs(tmp_path, reports, capsys):
    trial = make_trial(tmp_path, tags=("4b16",))
    tr.main(["report", "--trial", str(trial)])
    m = marks_for(reports, {"4b16": 14})
    (trial / "4b16-run" / "answers.jsonl").rename(trial / "4b16-run" / "answers.old")
    assert tr.main(["score", "--marks", str(m), "--trial", str(trial)]) == 3
    (reports / "finetune_trial_key.local.tsv").write_text("qnum\tpair\tA\tB\trun\trun_id\n", encoding="utf-8")
    assert tr.main(["score", "--marks", str(m), "--trial", str(trial)]) == 3
    trial2 = make_trial(tmp_path / "t2", tags=("4b16",), stopped="4b16")
    assert tr.main(["report", "--trial", str(trial2)]) == 3
    assert "оценивать нечего" in capsys.readouterr().err
