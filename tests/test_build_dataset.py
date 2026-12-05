import json
import os
import random

import pytest

from conftest import fake_lines, fake_words, write_speakers, write_video


def read(p):
    return p.read_text(encoding="utf-8")


def splits_of(bd):
    return {l.split("\t")[0]: l.split("\t")[2] for l in read(bd.SPLITS_FILE).splitlines()[1:]}


def test_parse_uses_bounds_and_fallback(tmp_path):
    import build_dataset as bd
    md = write_video(tmp_path, "aaaaaaaaaaa", "2020-01-01", fake_lines(1, 3), bounds=False)
    _, rows = bd.parse(md)
    assert [r[0] for r in rows] == [0, 1, 2]
    assert rows[0][1:3] == (0.0, 5.0) and not rows[0][4]
    assert rows[2][2] == 15.0  # last line runs to duration_s
    md2 = write_video(tmp_path, "bbbbbbbbbbb", "2020-01-01", fake_lines(2, 3))
    _, rows2 = bd.parse(md2)
    assert rows2[1][1:3] == (5.0, 9.0) and rows2[1][4]
    side = md2.with_name(md2.stem + ".lines.tsv")
    side.write_text("0\t0\t4000\tm\n1\t5000\t9000\ti\n2\t10000\t14000\n", encoding="utf-8")
    _, rows3 = bd.parse(md2)
    assert [r[4] for r in rows3] == [True, False, True]  # inferred bounds are not exact


def test_line_duration_caps():
    import build_dataset as bd
    assert bd.line_duration([0, 100], 0, None) == 30.0
    assert bd.line_duration([0, 10], 1, 12.0) == 2.0
    assert bd.line_duration([0, 10], 1, None) == 30.0


def test_filter_speaker_lines():
    import build_dataset as bd
    rows = [(0, 0, 3, "а б", True), (1, 3, 3.5, "в", True), (2, 4, 7, "г д", True), (3, 7, 7.5, "е", True),
            (4, 8, 11, "ж", True)]
    kept, share, unscored = bd.filter_speaker_lines(rows, {0: 0.7, 2: 0.1})
    assert [r[0] for r in kept] == [0, 1]  # short line 1 follows 0; 3 follows dropped 2; 4 unscored
    assert unscored == 1
    assert abs(share - 3 / 7) < 1e-9


def test_short_opening_line_follows_first_decision():
    import build_dataset as bd
    rows = [(0, 0, 0.5, "привет", True), (1, 1, 4, "чужой голос", True), (2, 4, 7, "автор", True)]
    kept, _, _ = bd.filter_speaker_lines(rows, {1: 0.1, 2: 0.8}, solo_allowed=False)
    assert [r[0] for r in kept] == [2]  # the opening short line goes with the non-author line after it
    kept, _, _ = bd.filter_speaker_lines(rows, {1: 0.8, 2: 0.8})
    assert [r[0] for r in kept] == [0, 1, 2]


def test_segments_never_exceed_limit():
    import build_dataset as bd
    rnd = random.Random(3)
    long_run = " ".join(fake_words(rnd, 1000))  # no punctuation, no pause
    rows = [(0, 0.0, 300.0, long_run, True)] + [(i, 300.0 + i, 300.5 + i, "раз два три.", True)
                                               for i in range(1, 6)]
    segs = bd.answer_segments(rows)
    assert all(len(s[2].split()) <= bd.SEG_MAX for s in segs)
    assert sum(len(s[2].split()) for s in segs) == 1000 + 15


@pytest.mark.parametrize("n", [401, 439, 450])
def test_hard_cut_tails_rebalanced(n):
    import build_dataset as bd
    pieces = bd._hard_cut(fake_words(random.Random(n), n), bd.SEG_MAX)
    sizes = [len(p.split()) for p in pieces]
    assert sum(sizes) == n and max(sizes) <= bd.SEG_MAX and min(sizes) >= bd.SEG_MIN


def test_short_tail_joins_or_drops_under_limit():
    import build_dataset as bd
    rows = [(i, i * 3.0, i * 3.0 + 1, " ".join(["слово"] * 9) + ".", True) for i in range(5)]
    rows.append((5, 20.0, 21.0, "хвост.", True))
    segs = bd.answer_segments(rows)
    assert len(segs) == 1 and segs[0][2].endswith("хвост.")


def test_splits_frozen_and_recent(corpus):
    bd, root = corpus
    first = splits_of(bd)
    assert sum(s == "test_recent" for s in first.values()) == 2
    assert {first["v039xxxxxxx"], first["v038xxxxxxx"]} == {"test_recent"}
    train = read(bd.OUT / "train_ids.txt").split()
    assert set(train) == {v for v, s in first.items() if s == "train"}
    # a newer video arrives: nothing moves, the new one is assigned
    write_video(bd.SRC, "v099xxxxxxx", "2099-01-01", fake_lines(99, 30))
    with bd.LISTING.open("a", encoding="utf-8") as f:
        f.write("v099xxxxxxx\t150\tt\n")
    assert bd.main(["--splits-only"]) == 0
    second = splits_of(bd)
    assert {v: second[v] for v in first} == first and "v099xxxxxxx" in second


def test_build_refuses_without_frozen_splits(corpus, capsys):
    bd, root = corpus
    before = read(bd.SPLITS_FILE)
    bd.SPLITS_FILE.unlink()
    assert bd.main([]) == 1 and "BUILD_NO_SPLITS" in capsys.readouterr().err
    bd.SPLITS_FILE.write_text(before, encoding="utf-8")
    assert bd.main([]) == 0
    # deleting the whole v1 folder and rebuilding gives the identical split
    import shutil
    shutil.rmtree(bd.OUT)
    assert bd.main([]) == 0 and read(bd.SPLITS_FILE) == before


def test_build_refuses_without_speakers(corpus, capsys):
    bd, root = corpus
    bd.SPEAKERS.unlink()
    assert bd.main([]) == 1 and "BUILD_NO_SPEAKERS" in capsys.readouterr().err
    assert bd.main(["--splits-only"]) == 0


def test_duplicate_videos_share_split(corpus):
    bd, root = corpus
    write_video(bd.SRC, "dupxxxxxxxx", "2030-05-05", fake_lines(5, 30))  # same text as v005
    with bd.LISTING.open("a", encoding="utf-8") as f:
        f.write("dupxxxxxxxx\t150\tt\n")
    bd.main(["--splits-only"])
    sp = splits_of(bd)
    rows = {l.split("\t")[0]: l.split("\t")[1] for l in read(bd.SPLITS_FILE).splitlines()[1:]}
    assert rows["dupxxxxxxxx"] == rows["v005xxxxxxx"] and sp["dupxxxxxxxx"] == sp["v005xxxxxxx"]


def test_bridging_compilation_is_a_split_conflict(corpus):
    bd, root = corpus
    sp = splits_of(bd)
    a = next(v for v, s in sp.items() if s == "train")
    b = next(v for v, s in sp.items() if s in ("dev", "test"))
    ka, kb = int(a[1:4]), int(b[1:4])
    write_video(bd.SRC, "mixxxxxxxxx", "2031-01-01", fake_lines(ka, 30) + fake_lines(kb, 30))
    with bd.LISTING.open("a", encoding="utf-8") as f:
        f.write("mixxxxxxxxx\t300\tt\n")
    write_speakers(bd.DATA, 0.8)
    assert bd.main([]) == 0
    man = {l.split("\t")[0]: l.split("\t") for l in read(bd.OUT / "manifest.tsv").splitlines()[1:]}
    assert "split_conflict" in man["mixxxxxxxxx"][11] and man["mixxxxxxxxx"][12] == "no"


def test_full_build_and_train_isolation(corpus):
    bd, root = corpus
    out = bd.OUT
    assert bd.main([]) == 0
    man = read(out / "manifest.tsv").splitlines()
    assert len(man) == 41
    info = json.loads(read(out / "build_info.json"))
    assert info["thresholds"]["voice"] == bd.SPK_THRESHOLD and info["inputs"]["speakers_sha256"]
    raw_before = read(out / "raw.jsonl")
    segs = [json.loads(l) for l in read(out / "segments.jsonl").splitlines()]
    assert segs and all(len(s["text"].split()) <= bd.SEG_MAX for s in segs)
    assert (root / "reports/flagged.local.md").exists()
    # removing a held-out video never changes train files
    held = next(v for v, s in splits_of(bd).items() if s != "train")
    next(bd.SRC.glob(f"*_{held}.md")).unlink()
    assert bd.main([]) == 0
    assert read(out / "raw.jsonl") == raw_before
    assert f"{held}\t" in read(out / "manifest.tsv") and "missing" in read(out / "manifest.tsv")


def test_speaker_flags(corpus):
    bd, root = corpus
    stem = next(bd.SRC.glob("*_v001xxxxxxx.md")).stem
    bd.SPEAKERS.write_text("".join(f"{stem}\t{i}\t0\t4000\t{0.1 if i < 25 else 0.8}\tx\n" for i in range(30)),
                           encoding="utf-8")
    bd.main([])
    man = {l.split("\t")[0]: l.split("\t") for l in read(bd.OUT / "manifest.tsv").splitlines()[1:]}
    assert "no_author" in man["v001xxxxxxx"][11] and man["v001xxxxxxx"][12] == "yes"
    assert "no_speaker_score" in man["v002xxxxxxx"][11] and man["v002xxxxxxx"][12] == "no"


def test_original_track_evidence():
    import build_dataset as bd
    meta = {"audio_track": "original", "audio_sha256": "x"}
    assert bd.orig_problem("a", {}, {"a"}, {}) == "dub_not_rerun"
    assert bd.orig_problem("a", meta, {"a"}, {"a": ("Russian original", "x", "verified")}) is None
    assert bd.orig_problem("a", meta, {"a"}, {"a": ("Russian original", "x", "download")}) is None
    assert bd.orig_problem("a", meta, {"a"}, {"a": ("original (backfill)", "x", "backfill")}) == "orig_unverified"
    assert bd.orig_problem("a", meta, {"a"}, {"a": ("English (US) (default)", "x", "verified")}) == "orig_unverified"
    assert bd.orig_problem("a", meta, {"a"}, {"a": ("Russian original", "y", "verified")}) == "orig_unverified"
    assert bd.orig_problem("a", {"audio_track": "original"}, {"a"}, {"a": ("original", "x", "verified")}) \
        == "orig_unverified"  # no sha in the transcript
    assert bd.orig_problem("a", meta, {"a"}, {}) == "orig_unverified"  # no row at all
    assert bd.orig_problem("b", {}, {"a"}, {}) is None


def fake_questions(bd, segs, stale_first=True, score=5):
    from questions_api import PROMPT_V, prev_map, sha
    prev = prev_map(segs)
    recs = []
    for i, s in enumerate(segs):
        r = {"id": s["id"], "seg_sha": sha(s["text"]), "prev_sha": sha(prev.get(s["id"])), "prompt_v": PROMPT_V,
             "status": "ok", "questions": [{"q": f"почему это так, пункт {i}?", "score": score}],
             "followup": "", "followup_score": None}
        if i == 0 and stale_first:
            r["seg_sha"] = "stale"
        recs.append(r)
    bd.QFILE.parent.mkdir(parents=True, exist_ok=True)
    bd.QFILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")


def test_questions_join_and_rag(corpus):
    bd, root = corpus
    bd.main([])
    segs = [json.loads(l) for l in read(bd.OUT / "segments.jsonl").splitlines()]
    fake_questions(bd, segs)
    assert bd.main(["--extras", "sft_rag,style,tts"]) == 0
    gaps = read(bd.OUT / "questions_gaps.tsv")
    assert gaps == f"{segs[0]['id']}\tstale\n"
    assert not (bd.OUT / "questions.jsonl").exists() and bd.QFILE.exists()  # paid state is never in v1
    group = {s["id"]: s["group"] for s in segs}
    for l in read(bd.OUT / "sft_rag.jsonl").splitlines():
        r = json.loads(l)
        own = next(s for s in segs if s["text"] == r["messages"][1]["content"])
        assert all(group[c] != own["group"] for c in r["ctx_ids"])
    sft_files = [p for p in bd.OUT.glob("sft*.jsonl") if "rag" not in p.name and "trial" not in p.name]
    assert sum(len(read(p).splitlines()) for p in sft_files) == len(segs) - 1
    assert (bd.OUT / "style_profile.json").exists() and (bd.OUT / "tts_clips.tsv").exists()
    # every sft file has a row-aligned manifest
    for p in sft_files:
        rows = read(p).splitlines()
        man = read(p.with_suffix(".manifest.tsv")).splitlines()[1:]
        byid = {s["id"]: s for s in segs}
        assert len(rows) == len(man)
        for row, m in zip(rows, man):
            assert json.loads(row)["messages"][1]["content"] == byid[m.split("\t")[0]]["text"]


def test_extras_are_opt_in(corpus):
    bd, root = corpus
    bd.main([])
    segs = [json.loads(l) for l in read(bd.OUT / "segments.jsonl").splitlines()]
    fake_questions(bd, segs, stale_first=False)
    assert bd.main([]) == 0
    assert not any((bd.OUT / n).exists() for n in ("sft_rag.jsonl", "dialogs.jsonl", "tts_clips.tsv",
                                                   "style_profile.json"))


def test_trial_files_with_provenance(corpus):
    bd, root = corpus
    bd.main([])
    segs = [json.loads(l) for l in read(bd.OUT / "segments.jsonl").splitlines()]
    for s in segs:  # make every video core for the fixture
        s["tier"] = "core"
    trial, dev = bd.trial_ids(segs), bd.trial_dev_ids(segs)
    assert all(next(x for x in segs if x["id"] == i)["split"] == "train" for i in trial)
    assert all(next(x for x in segs if x["id"] == i)["split"] == "dev" for i in dev)
    fake_questions(bd, segs, stale_first=False)
    bd.main([])
    man = read(bd.OUT / "trial_manifest.tsv").splitlines()
    assert man[0].startswith("file\tsegment_id")
    n_train = len(read(bd.OUT / "sft_trial.jsonl").splitlines())
    n_dev = len(read(bd.OUT / "sft_trial_dev.jsonl").splitlines())
    assert n_train + n_dev == len(man) - 1


def test_swap_restores_previous_build_when_second_rename_fails(tmp_path):
    import build_dataset as bd
    out, stage = tmp_path / "v1", tmp_path / ".build-1"
    out.mkdir(); stage.mkdir()
    (out / "manifest.tsv").write_text("old", encoding="utf-8")
    (stage / "manifest.tsv").write_text("new", encoding="utf-8")
    calls = []

    def flaky(src, dst):
        calls.append(src)
        if len(calls) == 2:
            raise PermissionError("held by another process")
        os.replace(src, dst)
    with pytest.raises(PermissionError):
        bd.swap_in(stage, out, rename=flaky)
    assert read(out / "manifest.tsv") == "old"
    # a later run cleans up the leftovers
    bd.reconcile_leftovers(tmp_path, out)
    assert not list(tmp_path.glob(".old-*")) and not list(tmp_path.glob(".build-*"))


def test_interrupted_swap_restores_on_next_start(tmp_path):
    import build_dataset as bd
    out = tmp_path / "v1"
    old = tmp_path / ".old-5-1"
    old.mkdir()
    (old / "manifest.tsv").write_text("old", encoding="utf-8")
    bd.reconcile_leftovers(tmp_path, out)  # killed between the two renames: v1 missing
    assert read(out / "manifest.tsv") == "old"


def test_empty_videos_are_not_duplicates():
    import build_dataset as bd
    g = bd.dup_groups({"a": "", "b": "ну", "c": ""})
    assert len(set(g.values())) == 3


def test_solo_video_recovers_low_lines_between_author_lines():
    import build_dataset as bd
    rows = [(i, i * 3.0, i * 3.0 + 2, "слово " * 10, True) for i in range(40)]
    sims = {i: 0.7 for i in range(40)}
    sims[5] = 0.2  # the author outdoors in a solo video, author lines on both sides
    kept, share, _ = bd.filter_speaker_lines(rows, sims)
    assert 5 in {r[0] for r in kept}
    sims[6] = 0.3  # two low lines in a row: neither has author lines on both sides
    kept, _, _ = bd.filter_speaker_lines(rows, sims)
    assert not {5, 6} & {r[0] for r in kept}
    sims[6] = 0.7
    kept, _, _ = bd.filter_speaker_lines(rows, sims, solo_allowed=False)  # solo rule off for this video
    assert 5 not in {r[0] for r in kept}
    sims.update({i: 0.1 for i in range(10, 25)})  # a real second voice: not solo
    kept, share, _ = bd.filter_speaker_lines(rows, sims)
    assert 5 not in {r[0] for r in kept} and share < bd.SOLO_SHARE


def test_trial_ids_core_train_only():
    import build_dataset as bd
    segs = [{"id": f"{v}-{i:03d}", "video_id": v, "split": sp, "tier": t, "views": vw}
            for v, sp, t, vw in [("a", "train", "core", 10), ("b", "train", "other", 99), ("c", "test", "core", 50),
                                 ("d", "train", "core", 30), ("e", "dev", "core", 5), ("f", "dev", "other", 7)]
            for i in range(20)]
    ids = bd.trial_ids(segs, n=15, per_video=10)
    assert len(ids) == 15 and ids[0].startswith("d-") and all(i[0] in "ad" for i in ids)
    dev = bd.trial_dev_ids(segs)
    assert len(dev) == 22 and all(i.startswith("e-") for i in dev[:20]) and all(i.startswith("f-") for i in dev[20:])
