"""Voice in the chat without a GPU: text prep, the worker protocol with a fake synthesiser, failures."""
import json
import sys

import chat_colab as cc
import tts_worker as tw

FAKE_WORKER = r'''
import json, sys, time
mode = sys.argv[1]
if mode == "fatal":
    print(json.dumps({"fatal": "CUDA out of memory"}), flush=True); sys.exit(1)
print("some library banner", flush=True)
print(json.dumps({"ready": True, "load_s": 0.1, "attn": "sdpa"}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if mode == "hang":
        time.sleep(30)
    print(json.dumps({"id": req["id"], "path": "/x/%s.wav" % req["id"], "seconds": 1.0, "compute_s": 0.1,
                      "sentences": len(req["sentences"]), "batch": req["batch"]}), flush=True)
'''


def worker(tmp_path, mode):
    f = tmp_path / "w.py"
    f.write_text(FAKE_WORKER, encoding="utf-8")
    return [sys.executable, str(f), mode]


def test_speech_text_drops_markdown_links_and_urls():
    t = cc.speech_text("**Я** жил в [Одессе](https://youtu.be/x?t=3), см. https://a.b/c — _вот_.")
    assert t == "Я жил в Одессе, см. — вот."


def test_sentences_split_long_ones_and_cap_total():
    long = "слово, " * 60 + "конец."
    s = cc.sentences_for("Первое. Второе! " + long, max_chars=10_000, max_len=200)
    assert s[:2] == ["Первое.", "Второе!"]
    assert all(len(x) <= 200 for x in s) and len(s) > 3
    capped = cc.sentences_for("Раз два три. " * 100, max_chars=60)
    assert sum(len(x) for x in capped) <= 60 and capped
    assert cc.sentences_for("***", 800) == []
    assert cc.sentences_for("x" * 500, max_chars=10) == ["x" * 200]  # one piece even over the cap


def test_token_cap_grows_with_the_longest_sentence():
    assert tw.token_cap(["a" * 140]) > tw.token_cap(["a" * 14, "b" * 28])


def test_voice_speaks_through_the_worker(tmp_path):
    v = cc.Voice(timeout_s=5, load_timeout_s=5)
    assert v.speak("Привет.")["error"] == cc.VOICE_LOADING
    v.start(worker(tmp_path, "ok"))
    assert v.state == "ready" and v.info["attn"] == "sdpa"
    r = v.speak("Раз. Два. Три.", 800, 8)
    assert r["path"] == "/x/t1.wav" and r["sentences"] == 3 and r["batch"] == 8
    assert v.speak("Ещё.")["path"] == "/x/t2.wav"


def test_voice_fatal_load_turns_voice_off(tmp_path):
    v = cc.Voice(timeout_s=5, load_timeout_s=5)
    v.start(worker(tmp_path, "fatal"))
    assert v.state == "failed" and "CUDA out of memory" in v.reason
    assert "CUDA out of memory" in v.speak("Привет.")["error"]


def test_hung_worker_restarts_once_then_voice_off(tmp_path):
    v = cc.Voice(timeout_s=1, load_timeout_s=5)
    v.start(worker(tmp_path, "hang"))
    assert v.speak("Привет.")["error"] == "синтез не ответил вовремя"
    assert v.state == "ready" and v.restarts == 1
    v.speak("Привет.")
    assert v.state == "failed"
    assert "отключён" in v.speak("Привет.")["error"]


def test_gpu_lock_is_free_after_a_voicing(tmp_path):
    v = cc.Voice(timeout_s=5, load_timeout_s=5)
    v.start(worker(tmp_path, "ok"))
    v.speak("Раз.")
    assert cc.GPU_LOCK.acquire(timeout=1)
    cc.GPU_LOCK.release()


def test_pack_config_names_the_voice_and_long_model():
    import chat_pack as cp
    assert cp.VOICE["dir"] == "gofman-voice/run3" and cp.VOICE["speaker"] == "author"
    assert cp.MODELS["9b-long"]["tar"] == "adapter-9b-long.tar"
    assert json.dumps(cp.VOICE)
