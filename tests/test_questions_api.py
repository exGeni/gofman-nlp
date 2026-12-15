import io
import json
import socket
import urllib.error
from datetime import datetime, timezone

import pytest

import questions_api as qa

OFF_PEAK = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)  # Saturday
PEAK = datetime(2026, 12, 4, 7, tzinfo=timezone.utc)  # Friday 07 UTC
USAGE = {"prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 1000, "completion_tokens": 100}


def reply(obj, usage=USAGE):
    return {"choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}], "usage": usage}


def client(tmp_path, post, cap=4.0, clock=OFF_PEAK, allow_peak=False):
    stop = qa.Stop()
    led = qa.Ledger(tmp_path / "spend.json", cap)
    clk = clock if callable(clock) else (lambda: clock)
    return qa.Client("k", led, stop, qa.Limiter(2, stop), allow_peak, post=post, clock=clk,
                     sleep=lambda s: None), led, stop


def http_error(code):
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(b""))


def test_constants_pinned():
    # changing the owner's ceiling or the price source needs the owner's yes and this test changed
    assert qa.CEILING_USD == 4.0
    assert qa.PRICE_SOURCE_DATE == "2026-12-04" and qa.PEAK_UTC == [(1, 4), (6, 10)]


def test_valid_scores_and_parse():
    assert qa.valid_scores([4, "5"], 2) == [4, 5]
    assert qa.valid_scores([4, 6], 2) is None
    assert qa.valid_scores([4, True], 2) is None
    assert qa.valid_scores([4], 2) is None
    assert qa.parse_reply('текст {"a": 1} хвост') == {"a": 1}
    assert qa.parse_reply("[1]") is None and qa.parse_reply("") is None


def test_ledger_cap_headroom_and_unknown_outcome(tmp_path):
    led = qa.Ledger(tmp_path / "s.json", 1.0)
    r1, _ = led.reserve(0.6)
    assert r1 and led.reserve(0.6) == (None, "headroom")  # settled 0 + 0.6 fits; open reservations do not
    led.settle(r1, None, 2.0)  # unknown outcome: reservation charged
    assert abs(led.total() - 0.6) < 1e-9
    assert led.reserve(0.6) == (None, "cap")
    r2, _ = led.reserve(0.3)
    led2 = qa.Ledger(tmp_path / "s.json", 1.0)  # persisted after every change
    assert abs(led2.total() - 0.9) < 1e-9
    led2.charge_open()  # a dead run's reservation stays charged
    assert abs(qa.Ledger(tmp_path / "s.json", 1.0).total() - 0.9) < 1e-9 and r2


def test_client_settles_real_usage(tmp_path):
    cl, led, stop = client(tmp_path, lambda k, b: reply({"questions": ["Почему?"]}))
    assert cl.call("сегмент", "задача", 100) == {"questions": ["Почему?"]}
    assert abs(led.total() - qa.cost(USAGE, 1.0)) < 1e-12 and not stop


def test_reservation_is_a_byte_bound(tmp_path):
    sent = []
    seg = "ж" * 1000  # 1000 characters; a chars/2 estimate would assume 500 tokens

    def post(k, data):
        sent.append(len(data))
        return reply({"q": 1}, {"prompt_cache_miss_tokens": 1000, "completion_tokens": 100})
    cl, led, _ = client(tmp_path, post)
    cl.call(seg, "т", 100)
    actual = qa.cost({"prompt_cache_miss_tokens": 1000, "completion_tokens": 100}, qa.PEAK_FACTOR)
    assert actual <= qa.reserve_cost(sent[0], 100)


def test_client_stops_on_balance_and_peak(tmp_path):
    def post402(k, b):
        raise http_error(402)
    cl, led, stop = client(tmp_path, post402)
    assert cl.call("с", "т", 100) is None and stop.reason == "balance"
    (tmp_path / "p").mkdir()
    cl, led, stop = client(tmp_path / "p", lambda k, b: reply({}), clock=PEAK)
    assert cl.call("с", "т", 100) is None and stop.reason == "peak_window" and led.total() == 0


def test_peak_rechecked_right_before_sending(tmp_path):
    sent, times = [], iter([OFF_PEAK, PEAK, PEAK, PEAK])
    cl, led, stop = client(tmp_path, lambda k, b: sent.append(1) or reply({}), clock=lambda: next(times))
    assert cl.call("с", "т", 100) is None
    assert not sent and stop.reason == "peak_window" and led.total() == 0 and not led.d["open"]


def test_client_cap_refuses_before_sending(tmp_path):
    sent = []
    cl, led, stop = client(tmp_path, lambda k, b: sent.append(1) or reply({}), cap=1e-9)
    assert cl.call("с", "т", 100) is None and not sent and stop.reason == "cap"


def test_timeout_and_5xx_stay_charged(tmp_path):
    sizes = []

    def boom(k, data):
        sizes.append(len(data))
        raise TimeoutError
    cl, led, stop = client(tmp_path, boom)
    assert cl.call("с", "т", 100) is None
    assert abs(led.total() - sum(qa.reserve_cost(n, 100) for n in sizes)) < 1e-12
    answers = iter([http_error(504), reply({"ok": 1})])

    def post(k, data):
        sizes.append(len(data))
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    (tmp_path / "b").mkdir()
    cl, led, stop = client(tmp_path / "b", post)
    assert cl.call("с", "т", 100) == {"ok": 1}
    assert abs(led.total() - (qa.reserve_cost(sizes[-1], 100) + qa.cost(USAGE, 1.0))) < 1e-12


def test_refused_requests_are_released(tmp_path):
    answers = iter([http_error(429), reply({"ok": 1})])

    def post(k, data):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    cl, led, _ = client(tmp_path, post)
    assert cl.call("с", "т", 100) == {"ok": 1}
    assert abs(led.total() - qa.cost(USAGE, 1.0)) < 1e-12


def test_incomplete_usage_keeps_the_reservation(tmp_path):
    sizes = []

    def post(k, data):
        sizes.append(len(data))
        return reply({"ok": 1}, {"completion_tokens": 10})
    cl, led, _ = client(tmp_path, post)
    cl.call("с", "т", 100)
    assert abs(led.total() - qa.reserve_cost(sizes[0], 100)) < 1e-12


def test_one_statuses(tmp_path):
    answers = iter([reply({"questions": ["Как это?", "Зачем?"], "followup": ""}), reply({"scores": [5]})])
    cl, _, _ = client(tmp_path, lambda k, b: next(answers))
    r = qa.one(cl, {"id": "a-000", "text": "сегмент"}, None)
    assert r["error"] and r["status"] == "malformed"
    answers2 = iter([reply({"questions": ["Как это?"], "followup": "А дальше?"}),
                     reply({"scores": [4], "followup_score": 5})])
    cl, _, _ = client(tmp_path, lambda k, b: next(answers2))
    r = qa.one(cl, {"id": "a-001", "text": "сегмент"}, "прошлый")
    assert "error" not in r and r["status"] == "ok" and r["followup_score"] == 5
    answers3 = iter([reply({"questions": ["Как это?"]}), reply({"scores": [2]})])
    cl, _, _ = client(tmp_path, lambda k, b: next(answers3))
    assert qa.one(cl, {"id": "a-002", "text": "с"}, None)["status"] == "low"
    cl, _, _ = client(tmp_path, lambda k, b: reply({"questions": []}))
    assert qa.one(cl, {"id": "a-003", "text": "с"}, None)["status"] == "abstained"


def segs3():
    return [{"id": f"x-00{i}", "video_id": "x", "seq": i, "text": t} for i, t in enumerate(["один", "два", "три"])]


def ok(s, prev, **kw):
    return {"id": s["id"], "seg_sha": qa.sha(s["text"]), "prev_sha": qa.sha(prev.get(s["id"])),
            "prompt_v": qa.PROMPT_V, "questions": [], **kw}


def test_readiness_and_retry_identity():
    segs = segs3()
    prev = qa.prev_map(segs)
    recs = [ok(segs[0], prev), {**ok(segs[1], prev), "prompt_v": "old"},
            {**ok(segs[2], prev), "error": "no_valid_json"}, {**ok(segs[2], prev), "error": "no_valid_json"}]
    todo, done, failed = qa.readiness(segs, prev, recs)
    assert done == {"x-000"} and [s["id"] for s in todo] == ["x-001"] and failed == {"x-002"}
    # errors under an older prompt version do not count against the current one
    recs2 = [{**ok(segs[2], prev), "prompt_v": "old", "error": "x"}] * 2
    todo, _, failed = qa.readiness(segs, prev, recs2)
    assert "x-002" in {s["id"] for s in todo} and not failed


def test_regen_low_once():
    segs = segs3()
    prev = qa.prev_map(segs)
    low = ok(segs[0], prev, status="low", questions=[{"q": "а?", "score": 2}])
    assert [s["id"] for s in qa.regen_candidates(segs, prev, [low])] == ["x-000"]
    regen = {**low, "prompt_v": qa.REGEN_V}
    assert qa.regen_candidates(segs, prev, [low, regen]) == []
    # a failed regeneration does not undo the valid record
    _, done, _ = qa.readiness(segs, prev, [low, {**regen, "error": "no_valid_json"}])
    assert "x-000" in done


def test_journal_repair_two_crashes(tmp_path):
    j = tmp_path / "q.jsonl"
    j.write_bytes(b'{"id": "a"}\n{"id": "b"}\n{"id": "c", "x": "\xd0')  # killed mid-character
    assert qa.repair_journal(j) > 0
    assert [r["id"] for r in qa.read_records(j)] == ["a", "b"]
    with j.open("ab") as f:
        f.write(b'{"id": "d"}\n{"id": "e"')
    qa.repair_journal(j)
    assert [r["id"] for r in qa.read_records(j)] == ["a", "b", "d"]
    assert len(list(tmp_path.glob("q.jsonl.torn-*"))) == 2
    assert qa.repair_journal(j) == 0


def test_run_lock(tmp_path):
    p = tmp_path / "q.lock"
    dead = qa.RunLock(p, alive=lambda pid: False)
    p.write_text(json.dumps({"pid": 999999, "host": socket.gethostname(), "runtime": qa.runtime(),
                             "start": "x"}), encoding="utf-8")
    with pytest.raises(qa.Refused) as e:
        dead.acquire()
    assert e.value.code == "QAPI_LOCK_STALE"
    dead.acquire(break_stale=True)
    assert json.loads(p.read_text())["pid"] != 999999
    dead.release()
    live = qa.RunLock(p, alive=lambda pid: True)
    p.write_text(json.dumps({"pid": 1, "host": socket.gethostname(), "runtime": qa.runtime()}), encoding="utf-8")
    with pytest.raises(qa.Refused) as e:
        live.acquire(break_stale=True)
    assert e.value.code == "QAPI_LOCKED"
    other = qa.RunLock(p, alive=lambda pid: False)
    p.write_text(json.dumps({"pid": 1, "host": socket.gethostname(), "runtime": "wsl:other"}), encoding="utf-8")
    with pytest.raises(qa.Refused):
        other.acquire(break_stale=True)  # another runtime's pid is never judged


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A tmp exports/ and data/ with three synthetic segments and a matching build_info.json."""
    data = tmp_path / "data"
    (data / "transcripts_asr").mkdir(parents=True)
    (data / "transcripts_asr" / "a.md").write_text("x", encoding="utf-8")
    (data / "speakers.tsv").write_text("s\t0\t0\t1\t0.8\tx\n", encoding="utf-8")
    v1, q = tmp_path / "v1", tmp_path / "questions"
    v1.mkdir()
    (v1 / "segments.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in segs3()),
                                       encoding="utf-8")
    (v1 / "build_info.json").write_text(json.dumps({"inputs": qa.input_digest(data)}), encoding="utf-8")
    for name, val in {"DATA": data, "IN": v1 / "segments.jsonl", "BUILD_INFO": v1 / "build_info.json",
                      "QDIR": q, "OUT": q / "questions.jsonl", "SPEND": q / "questions_spend.json",
                      "RUN": q / "questions_run.json", "ERRLOG": q / "questions_errors.log",
                      "LOCK": q / "questions.lock", "ROOT": tmp_path}.items():
        monkeypatch.setattr(qa, name, val)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-secret-value")
    q.mkdir()
    return tmp_path


def test_main_guards(project, capsys):
    assert qa.main(["--all", "--max-usd", "5"], clock=lambda: OFF_PEAK) == 3
    assert qa.main(["--all", "--max-usd", "nan"], clock=lambda: OFF_PEAK) == 3
    assert qa.main([], clock=lambda: OFF_PEAK) == 3
    assert "QAPI_NO_SELECTION" in capsys.readouterr().err
    assert qa.main(["--all"], clock=lambda: PEAK) == 3
    err = capsys.readouterr().err
    assert "QAPI_PEAK" in err and "2026-12-04 10:00 UTC" in err
    (project / "data" / "speakers.tsv").write_text("changed", encoding="utf-8")
    assert qa.main(["--all"], clock=lambda: OFF_PEAK) == 3
    assert "QAPI_STALE_INPUTS" in capsys.readouterr().err


def test_main_runs_and_never_writes_the_key(project, monkeypatch):
    answers = {"gen": reply({"questions": ["Как?"], "followup": "Дальше?"}),
               "score": reply({"scores": [5], "followup_score": 4})}

    def post(k, data):
        return answers["score" if "Оцени" in data.decode("utf-8") else "gen"]

    def boom(cl, s, prev, v):
        if s["id"] == "x-002":
            raise RuntimeError("sk-test-secret-value")
        return real_one(cl, s, prev, v)
    real_one = qa.one
    monkeypatch.setattr(qa, "one", boom)
    rc = qa.main(["--all", "--workers", "2"], post=post, clock=lambda: OFF_PEAK)
    assert rc == 2  # one segment failed
    recs = qa.read_records(qa.OUT)
    assert {r["id"] for r in recs if "error" not in r} == {"x-000", "x-001"}
    for p in (qa.ERRLOG, qa.RUN):
        assert "sk-test-secret-value" not in p.read_text(encoding="utf-8")
    assert "stage=" in qa.ERRLOG.read_text(encoding="utf-8")
    assert not qa.LOCK.exists()
    # rerun: done segments are skipped; the failed one is retried
    monkeypatch.setattr(qa, "one", real_one)
    assert qa.main(["--all"], post=post, clock=lambda: OFF_PEAK) == 0
    # nothing left: an explicit selection with no work is refused
    assert qa.main(["--all"], post=post, clock=lambda: OFF_PEAK) == 3


def test_auth_stop_exits_4_and_names_the_source(project, capsys):
    def post(k, data):
        raise http_error(401)
    assert qa.main(["--all"], post=post, clock=lambda: OFF_PEAK) == 4
    err = capsys.readouterr().err
    assert "DEEPSEEK_API_KEY" in err and "sk-test" not in err


@pytest.mark.parametrize("t,peak", [(PEAK, True), (OFF_PEAK, False),
                                    (datetime(2026, 12, 4, 4, tzinfo=timezone.utc), False)])
def test_is_peak(t, peak):
    assert qa.is_peak(t) == peak
