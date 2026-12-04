"""Chat with the corpus brain (plan revision 5): synthetic names and ids only, real gbrain 0.60 output format."""
import json
import sys
import time

import pytest

import chat_colab as cc
import chat_pack as cp

# Redacted copy of real gbrain 0.60 `search` stdout: format kept, names and ids synthetic.
SEARCH_OUT = """[1.0896] people/ivan-testov -- ## Что говорит автор

- [[media/youtube/20110409-ab-cdefgh1-ab_-]] [0:30:45]: сын Петра Тестова (stale)
[0.5188] places/ulitsa-primernaya -- ## Что говорит автор

- [[media/youtube/20110703-xyzxyzxyz12-xyzx]] [0:01:01]: там жил родственник (stale)
[0.4927] media/youtube/20110304-qqqqqqqqqqq-qqqq -- ## Расшифровка

[0:00:09] Уважаемые господа.
[AGENT]
why: [degraded_recall] Recall was degraded
next: report
[/AGENT]
"""
PERSON = """---
type: person
title: Иван Тестов
date: '2011-04-09T00:00:00.000Z'
aliases:
  - Тестик
---

## Что говорит автор

- [[media/youtube/20110409-ab-cdefgh1-ab_-]] [0:30:45]: сын Петра Тестова
- [[media/youtube/20110703-xyzxyzxyz12-xyzx]] [01:10]: жил на Примерной улице, работал на складе
- [[media/youtube/20990101-nolinknolin-nolk]] [1:11:42]: «он же» Тестовский

<!-- timeline -->

## Timeline

- **2011-04-09** | media/youtube/20110409-ab-cdefgh1-ab_- — сын Петра Тестова
"""
PLACE = """---
type: place
title: Примерная улица
---

## Что говорит автор

- [[media/youtube/20110703-xyzxyzxyz12-xyzx]] [0:01:01]: там жил родственник
"""
MEDIA = """---
type: media
title: Some title
url: https://www.youtube.com/watch?v=QqQqQqQqQqQ
video_id: QqQqQqQqQqQ
---

## Кратко

Автор рассказывает о складе и о соседях.

## Расшифровка

[0:00:09] Уважаемые господа.
"""
IDS = {"media/youtube/20110409-ab-cdefgh1-ab": "Ab-CdEfGh1", "media/youtube/20110703-xyzxyzxyz12-xyzx": "XyZxYzXyZ12"}

FAKE = r'''
import os, sys, time, pathlib
d = pathlib.Path(os.environ["FAKE_DIR"])
mode = (d / "mode").read_text().strip() if (d / "mode").exists() else "ok"
cmd, arg = sys.argv[1], sys.argv[2]
(d / "calls").open("a", encoding="utf-8").write(cmd + "\t" + arg + "\n")
if mode == "sleep":
    time.sleep(30)
if mode == "fail":
    sys.stderr.write("Error [db]: broken\n"); sys.exit(1)
if cmd == "search":
    sys.stdout.buffer.write((d / ("search_empty.out" if mode == "empty" else "search.out")).read_bytes())
    sys.stderr.write("[gbrain] vector search unavailable\n")
elif cmd == "get":
    p = d / "pages" / (arg.replace("/", "__") + ".md")
    if not p.exists():
        sys.stderr.write("Error [page_not_found]\n"); sys.exit(1)
    sys.stdout.buffer.write(p.read_bytes())
'''


@pytest.fixture
def fake_brain(tmp_path, monkeypatch):
    (tmp_path / "fake.py").write_text(FAKE, encoding="utf-8")
    (tmp_path / "search.out").write_text(SEARCH_OUT, encoding="utf-8")
    (tmp_path / "search_empty.out").write_text("No results. (degraded: embed_unavailable)\n", encoding="utf-8")
    pages = tmp_path / "pages"
    pages.mkdir()
    for slug, text in {"people/ivan-testov": PERSON, "places/ulitsa-primernaya": PLACE,
                       "media/youtube/20110304-qqqqqqqqqqq-qqqq": MEDIA}.items():
        (pages / (slug.replace("/", "__") + ".md")).write_text(text, encoding="utf-8")
    import os
    env = dict(os.environ, FAKE_DIR=str(tmp_path))

    def make(mode="ok", budget=20.0):
        (tmp_path / "mode").write_text(mode)
        return cc.Brain([sys.executable, str(tmp_path / "fake.py")], env, IDS, budget_s=budget)
    make.dir = tmp_path
    return make


def test_parse_hits_drops_agent_block_and_notices():
    assert cc.parse_hits(SEARCH_OUT + "[gbrain degraded: x]\n") == [
        "people/ivan-testov", "places/ulitsa-primernaya", "media/youtube/20110304-qqqqqqqqqqq-qqqq"]
    assert cc.parse_hits("No results. (degraded: embed_unavailable, keyword_zero)\n") == []


def test_page_moments_links_and_times():
    p = cc.parse_page("people/ivan-testov", PERSON, IDS)
    assert p.title == "Иван Тестов" and p.kind == "person" and len(p.moments) == 3
    m1, m2, m3 = p.moments
    assert m1.link == "https://youtu.be/Ab-CdEfGh1?t=1845"  # trailing '-' in the link slug, mixed case kept
    assert m2.link == "https://youtu.be/XyZxYzXyZ12?t=70"  # mm:ss
    assert m3.link is None and m3.text == "«он же» Тестовский"  # no video_id: text without a link
    assert "Timeline" not in " ".join(m.text for m in p.moments)


def test_media_page_uses_its_own_video_id_and_summary():
    p = cc.parse_page("media/youtube/20110304-qqqqqqqqqqq-qqqq", MEDIA, {})
    assert p.summary.startswith("Автор рассказывает") and p.link == "https://youtu.be/QqQqQqQqQqQ?t=0"


def test_block_word_cap_and_pages():
    big = cc.Page("people/x", "X", "person", [cc.Moment("media/youtube/20100101-a-a", "0:01", "слово " * 50, None)
                                               for _ in range(30)])
    ents = cc.block_entries([big, cc.parse_page("places/ulitsa-primernaya", PLACE, IDS)], 600)
    assert len(cc.render_block(ents).split()) <= 600 and cc.pages_in(ents) == ["people/x"]


def words(msgs):
    return sum(len(m["content"].split()) for m in msgs)


def test_fit_drops_old_turns_then_block_lines_and_keeps_current():
    hist = [{"role": r, "content": "а " * 100} for _ in range(8) for r in ("user", "assistant")]
    ents = cc.block_entries([cc.parse_page("people/ivan-testov", PERSON, IDS),
                             cc.parse_page("places/ulitsa-primernaya", PLACE, IDS)])
    msgs, used = cc.fit_messages(hist, "вопрос", ents, words, ctx=480, new_tokens=400, turns=6)
    assert msgs[-1] == {"role": "user", "content": "вопрос"} and words(msgs) + 400 <= 480
    assert all(m["role"] != "user" or m["content"] == "вопрос" for m in msgs)  # history went first
    assert used and cc.pages_in(used)[0] == "people/ivan-testov" and len(used) < len(ents)
    assert all(not l.endswith(":") for _, l in used[-1:])  # no dangling title line
    msgs, used = cc.fit_messages(hist[:4], "вопрос", ents, words, ctx=4096)
    assert msgs[0]["role"] == "system" and used == ents and len(msgs) == 6


def test_brain_lookup_ok_empty_fail(fake_brain):
    r = fake_brain().lookup("кто такой Тестов")
    assert r.status == "ok" and [p.slug for p in r.pages] == ["people/ivan-testov", "places/ulitsa-primernaya"]
    calls = (fake_brain.dir / "calls").read_text(encoding="utf-8").splitlines()
    assert calls[0] == "search\tкто такой Тестов" and len(calls) == 3  # one search, two gets
    assert fake_brain("empty").lookup("x").status == "empty"
    f = fake_brain("fail").lookup("x")
    assert f.status == "fail" and "broken" in f.log


def test_brain_timeout_kills_the_call(fake_brain):
    t = time.monotonic()
    r = fake_brain("sleep", budget=1.0).lookup("x")
    assert r.status == "fail" and "timeout" in r.log and time.monotonic() - t < 10


class FakeModel:
    def __init__(self, fail_on=None):
        self.seen, self.fail_on = [], fail_on

    def count(self, msgs):
        return words(msgs)

    def stream(self, msgs):
        self.seen.append(msgs)
        if self.fail_on and self.fail_on in msgs[-1]["content"]:
            yield "нача"
            raise RuntimeError("CUDA out of memory")
        yield "<think>\n\n</think>Ну, "
        yield "было дело."


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def make_chat(tmp_path, brain, model=None):
    return cc.Chat(model or FakeModel(), brain, cc.Log(tmp_path / "logs" / "c.jsonl"), cc.Session(),
                   {"limits": {"ctx": 4096, "new_tokens": 400}}, "9b")


def test_turns_brain_off_on_toggle_and_history(tmp_path, fake_brain):
    chat = make_chat(tmp_path, fake_brain())
    out = list(chat.turn("Привет", brain_on=False))
    assert out[0] == cc.STATUS_WRITE and out[-1].startswith("Ну, было дело.") and cc.NOTE_OFF in out[-1]
    assert chat.model.seen[-1][0]["role"] == "user"  # off = no system message, as trained
    out = list(chat.turn("А Тестов где жил?", brain_on=True))
    assert out[0] == cc.STATUS_BRAIN and cc.NOTE_PAGES in out[-1] and "https://youtu.be/Ab-CdEfGh1?t=1845" in out[-1]
    sys_msg = chat.model.seen[-1][0]
    assert sys_msg["role"] == "system" and "сын Петра Тестова" in sys_msg["content"]
    assert (fake_brain.dir / "calls").read_text(encoding="utf-8").splitlines()[0] == "search\tПривет А Тестов где жил?"
    list(chat.turn("Ещё?", brain_on=False))
    assert chat.model.seen[-1][0]["role"] == "user"  # toggled off: no block, none left in history
    assert all(m["role"] in ("user", "assistant") and "Петра" not in m["content"] for m in chat.history)
    assert all(cc.NOTE_PAGES not in m["content"] for m in chat.history)
    recs = [json.loads(l) for l in (tmp_path / "logs" / "c.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 3 and all(r["synthetic"] is True for r in recs)
    assert recs[1]["pages_used"] == ["people/ivan-testov", "places/ulitsa-primernaya"]


def test_notes_for_empty_and_failed_brain(tmp_path, fake_brain):
    assert cc.NOTE_EMPTY in list(make_chat(tmp_path, fake_brain("empty")).turn("x", True))[-1]
    assert cc.NOTE_FAIL in list(make_chat(tmp_path, fake_brain("fail")).turn("x", True))[-1]


def test_model_error_ends_the_message_not_the_session(tmp_path):
    chat = make_chat(tmp_path, None, FakeModel(fail_on="сломай"))
    last = list(chat.turn("сломай", False))[-1]
    assert cc.MODEL_ERROR in last
    assert "было дело" in list(chat.turn("дальше", False))[-1]


def test_session_warns_once_and_ends_once():
    clk = Clock()
    s = cc.Session(idle_s=1200, total_s=3600, warn_s=120, clock=clk)
    clk.t = 1000
    assert s.check() is None
    clk.t = 1080
    assert s.check() == "warn" and s.check() is None
    s.touch()
    clk.t = 2000
    assert s.check() is None
    clk.t = 3600
    assert s.check() == "end" and s.check() is None


# ---------- pack: secret scan and id map ----------

def test_scan_finds_secret_inside_long_page_body(tmp_path):
    body = ("текст " * 600).encode() + b"\napi_key: " + b"Q" * 40 + b"\n" + ("ещё " * 100).encode()
    (tmp_path / "people").mkdir()
    (tmp_path / "people" / "x.md").write_bytes(body)
    assert len(body) > 2048 and cp.scan_pages(tmp_path) == [("people/x.md", "named-secret")]


def test_scan_lock_record_exception_is_exact():
    lock = b'{"pid":1,"subcommand":"backup","owner_token":"' + b"a" * 40 + b'","protocol":"kernel-v1"}'
    assert cp.scan(b"\x00" * 100 + lock + b"\x00" * 100) == []
    other = b'{"owner_token":"' + b"a" * 40 + b'"}'
    assert cp.scan(other) != []
    assert cp.scan(lock + b' {"refresh_token":"' + b"b" * 40 + b'"}') != []


def test_build_ids_collision_and_unknown(tmp_path):
    media = tmp_path / "media" / "youtube"
    media.mkdir(parents=True)
    listing = tmp_path / "listing.tsv"
    listing.write_text("Ab-CdEfGh1\t1\tt\nAb-CdEfGh2\t1\tt\n", encoding="utf-8")
    (media / "20110409-ab-cdefgh1-ab_.md").write_text("---\nvideo_id: Ab-CdEfGh1\n---\n", encoding="utf-8")
    (media / "20110410-nofm.md").write_text("---\ntype: media\n---\n", encoding="utf-8")
    assert cp.build_ids(tmp_path / "media", listing) == {"media/youtube/20110409-ab-cdefgh1-ab": "Ab-CdEfGh1"}
    (media / "20110409-ab-cdefgh1-ab-.md").write_text("---\nvideo_id: Ab-CdEfGh2\n---\n", encoding="utf-8")
    with pytest.raises(cp.Refused, match="collision"):
        cp.build_ids(tmp_path / "media", listing)
    (media / "20110409-ab-cdefgh1-ab-.md").unlink()
    (media / "20110411-zz.md").write_text("---\nvideo_id: ZzZzZzZzZzZ\n---\n", encoding="utf-8")
    with pytest.raises(cp.Refused, match="not in"):
        cp.build_ids(tmp_path / "media", listing)


def test_selftest_runs_each_conversation_off_then_on(tmp_path, fake_brain, capsys):
    f = tmp_path / "convs.txt"
    f.write_text("Привет\nА Тестов?\n\n\nЕщё вопрос\n", encoding="utf-8")
    assert cc.read_conversations(f) == [["Привет", "А Тестов?"], ["Ещё вопрос"]]
    model = FakeModel()
    assert cc.selftest(f, model, fake_brain(), {"limits": {}}, "9b", tmp_path / "st.jsonl") == 0
    recs = [json.loads(l) for l in (tmp_path / "st.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["brain_on"] for r in recs] == [False, False, True, True, False, True]
    assert recs[3]["query"] == "Привет А Тестов?" and len(model.seen) == 6


def test_clean_cuts_a_leaked_next_turn():
    assert cc.clean("<think>\n\n</think>Ну, было.\nassistant\nЕщё раз.") == "Ну, было."
    assert cc.clean("Ответ про ассистента и user-интерфейс.") == "Ответ про ассистента и user-интерфейс."


def test_brain_flag_overrides_config_default():
    assert cc.brain_at_start(None, {"brain_default": True}) is True
    assert cc.brain_at_start("off", {"brain_default": True}) is False
    assert cc.brain_at_start("on", {}) is True


def test_quote_at_takes_his_words_around_the_moment():
    lines = [[50, "раньше"], [58, "[музыка]"], [60, "я тогда"], [90, "приехал домой"], [200, "потом"]]
    assert cc.quote_at(lines, 60) == "я тогда приехал домой"
    assert cc.quote_at(None, 60) == ""
    assert cc.quote_at([[60, "раз два три"]], 60, max_words=2) == "раз два…"


def test_block_prefers_his_words_over_the_note():
    words = {"vid1": [[61, "я там был"]]}
    page = "---\ntype: person\ntitle: Тестик\n---\n\n## Что говорит автор\n\n" \
           "- [[media/youtube/20100101-a-a]] [0:01:01]: автор там был\n" \
           "- [[media/youtube/20100102-b-b]] [0:00:05]: автор не был\n"
    p = cc.parse_page("people/t", page, {"media/youtube/20100101-a-a": "vid1"}, words=words)
    block = cc.render_block(cc.block_entries([p]))
    assert block.startswith("Ты — автор этого канала")
    assert "- «я там был» (запись 2010-01-01, 0:01:01)" in block
    assert "- заметка: автор не был" in block


def test_build_words_first_directory_wins(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "x.md").write_text("---\nvideo_id: V1\n---\n\n[0:01:02] слово\n", encoding="utf-8")
    (b / "x.md").write_text("---\nvideo_id: V1\n---\n\n[0:00:01] другое\n", encoding="utf-8")
    (b / "y.md").write_text("---\nvideo_id: V2\n---\n\n[1:00:00] ещё\n", encoding="utf-8")
    assert cp.build_words(a, b) == {"V1": [[62, "слово"]], "V2": [[3600, "ещё"]]}
