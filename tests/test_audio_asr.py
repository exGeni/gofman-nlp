"""fetch_audio exit codes and asr_colab pure helpers (synthetic ids, no network, no GPU)."""
import subprocess

import pytest

import fetch_audio as fa

asr = pytest.importorskip("asr_colab")


@pytest.fixture
def data(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    for name, val in {"DATA": d, "LISTING": d / "listing.tsv", "TRACKS": d / "audio_tracks.tsv",
                      "UNCHECKED": d / "audio_orig_unchecked.txt"}.items():
        monkeypatch.setattr(fa, name, val)
    monkeypatch.setattr(fa, "time", type("T", (), {"sleep": staticmethod(lambda s: None)}))
    (d / "listing.tsv").write_text("aaaaaaaaaaa\tx\nbbbbbbbbbbb\ty\n", encoding="utf-8")
    return d


def fake_run(outcomes):
    """outcomes: video id -> 'ok' | 'fail' | 'rate'."""
    def run(args):
        if args == ["--version"]:
            return subprocess.CompletedProcess(args, 0, "2099.01.01\n", "")
        vid = args[-1].rsplit("=", 1)[-1]
        o = outcomes[vid]
        if o == "rate":
            return subprocess.CompletedProcess(args, 1, "", "HTTP Error 429")
        if o == "fail":
            return subprocess.CompletedProcess(args, 1, "", "unavailable")
        if "-J" in args:
            return subprocess.CompletedProcess(args, 0, "{}", "")
        out = next(a for a in args if "%(" in a and "upload_date" in a).replace("%(upload_date)s_%(id)s.%(ext)s",
                                                                              f"20200101_{vid}.webm")
        open(out, "wb").write(b"x")
        return subprocess.CompletedProcess(args, 0, f"{out}\t251\tdefault\n", "")
    return run


@pytest.mark.parametrize("outcomes,code", [
    ({"aaaaaaaaaaa": "ok", "bbbbbbbbbbb": "ok"}, 0),
    ({"aaaaaaaaaaa": "fail", "bbbbbbbbbbb": "fail"}, 1),
    ({"aaaaaaaaaaa": "ok", "bbbbbbbbbbb": "fail"}, 2),
    ({"aaaaaaaaaaa": "ok", "bbbbbbbbbbb": "rate"}, 2),
])
def test_fetch_exit_codes(data, monkeypatch, capsys, outcomes, code):
    monkeypatch.setattr(fa, "run", fake_run(outcomes))
    assert fa.main([]) == code
    assert "SUMMARY" in capsys.readouterr().out
    if "rate" in outcomes.values():
        assert (data / "audio_orig_unchecked.txt").read_text().split() == ["bbbbbbbbbbb"]


def test_skip_as_uk_needs_every_probe_and_a_sure_short_clip():
    assert asr.skip_as_uk([("uk", 0.6), ("uk", 0.7), ("uk", 0.8)], short=False)
    assert not asr.skip_as_uk([("uk", 0.9), ("ru", 0.6), ("uk", 0.9)], short=False)
    assert not asr.skip_as_uk([], short=False)
    assert asr.skip_as_uk([("uk", asr.SKIP_CONF)], short=True)
    assert not asr.skip_as_uk([("uk", asr.SKIP_CONF - 0.01)], short=True)


def test_bounds_rows_marks_inferred_ends():
    rows = asr.bounds_rows([(0.0, "a", 1.5), (2.0, "b", None), (5.25, "c")])
    assert rows == ["0\t0\t1500\tm\n", "1\t2000\t5250\ti\n", "2\t5250\t35250\ti\n"]


def test_status_merge_keeps_history(tmp_path):
    import merge_status as ms
    dst, src = tmp_path / "asr_status.tsv", tmp_path / "new.tsv"
    dst.write_text("aaaaaaaaaaa\tfailed\t/c\tg\t2026-01-01T00:00\tx\n", encoding="utf-8")
    src.write_text("aaaaaaaaaaa\tok\t/c\tg\t2026-01-02T00:00\tx\naaaaaaaaaaa\tfailed\t/c\tg\t2026-01-01T00:00\tx\n",
                   encoding="utf-8")
    assert ms.main([str(src), str(dst)]) == 0
    assert [l.split("\t")[1] for l in dst.read_text().splitlines()] == ["failed", "ok"]
    assert ms.main([str(src), str(dst)]) == 0 and len(dst.read_text().splitlines()) == 2
    src.write_text("short\trow\n", encoding="utf-8")
    assert ms.main([str(src), str(dst)]) == 1
