"""The microphone without a GPU or GigaAM: the worker protocol with a fake recogniser, failures, cut points."""
import sys

import numpy as np

import asr_worker as aw
import chat_colab as cc

FAKE_ASR = r'''
import json, sys, time
mode = sys.argv[1]
if mode == "fatal":
    print(json.dumps({"fatal": "ModuleNotFoundError: No module named 'torchaudio'"}), flush=True); sys.exit(1)
print(json.dumps({"ready": True, "load_s": 0.1, "model": "v3_e2e_rnnt", "device": "cpu"}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if mode == "hang":
        time.sleep(30)
    if mode == "silent":
        print(json.dumps({"id": req["id"], "text": "", "seconds": 2.0, "compute_s": 0.1}), flush=True); continue
    print(json.dumps({"id": req["id"], "text": "Как прошёл твой день?", "seconds": 2.0, "compute_s": 0.3,
                      "pieces": 1}), flush=True)
'''


def worker(tmp_path, mode):
    f = tmp_path / "asr.py"
    f.write_text(FAKE_ASR, encoding="utf-8")
    return [sys.executable, str(f), mode]


def test_ears_turn_a_recording_into_text(tmp_path):
    e = cc.Ears(timeout_s=5, load_timeout_s=5)
    assert e.hear("/tmp/a.wav")["error"] == "распознавание речи ещё загружается"
    e.start(worker(tmp_path, "ok"))
    assert e.state == "ready" and e.info["device"] == "cpu"
    assert e.hear("/tmp/a.wav")["text"] == "Как прошёл твой день?"
    assert e.hear(None)["error"] == "нет записи"


def test_ears_report_an_empty_recognition(tmp_path):
    e = cc.Ears(timeout_s=5, load_timeout_s=5)
    e.start(worker(tmp_path, "silent"))
    assert e.hear("/tmp/a.wav")["error"] == "в записи не распознано ни слова"


def test_ears_fatal_load_turns_the_microphone_off(tmp_path):
    e = cc.Ears(timeout_s=5, load_timeout_s=5)
    e.start(worker(tmp_path, "fatal"))
    assert e.state == "failed" and e.reason.startswith("микрофон не загрузился") and "torchaudio" in e.reason


def test_hung_recogniser_restarts_once_then_microphone_off(tmp_path):
    e = cc.Ears(timeout_s=1, load_timeout_s=5)
    e.start(worker(tmp_path, "hang"))
    assert e.hear("/tmp/a.wav")["error"] == "распознавание не ответило вовремя"
    assert e.state == "ready" and e.restarts == 1
    e.hear("/tmp/a.wav")
    assert e.state == "failed" and "микрофон отключён" in e.hear("/tmp/a.wav")["error"]


def test_ears_do_not_take_the_gpu_lock(tmp_path):
    e = cc.Ears(timeout_s=5, load_timeout_s=5)
    e.start(worker(tmp_path, "ok"))
    with cc.GPU_LOCK:  # an answer being written must not block recognising the next question
        assert e.hear("/tmp/a.wav")["text"]


def test_voice_still_names_itself():
    v = cc.Voice(timeout_s=1, load_timeout_s=1)
    v.fail("x")
    assert v.what == "голос" and v.reason == "x" and cc.Voice.loading == cc.VOICE_LOADING


def test_cut_points_keep_pieces_short_and_cut_in_a_pause():
    sr = aw.SR
    loud = np.ones(sr, dtype=np.float32) * 0.5
    quiet = np.zeros(sr // 2, dtype=np.float32)
    pcm = np.concatenate([loud] * 22 + [quiet] + [loud] * 40)  # a pause at 22.0-22.5 s, 62.5 s in all
    ends = aw.cut_points(pcm)
    assert ends[-1] == len(pcm)
    starts = [0] + ends[:-1]
    assert all(0 < e - s <= aw.PIECE_S * sr for s, e in zip(starts, ends))
    assert 22 * sr <= ends[0] <= 22.5 * sr  # the first cut falls in the pause
    assert aw.cut_points(np.zeros(10 * sr, dtype=np.float32)) == [10 * sr]  # short: one piece


def test_log_tail_names_the_install_error(tmp_path):
    log = tmp_path / "s.log"
    log.write_text("Collecting x\nERROR: No matching distribution found for onnx==1.19.*\ndone\n", encoding="utf-8")
    assert "onnx==1.19" in cc.log_tail(log)
    assert cc.log_tail(tmp_path / "none.log") == "журнал установки не прочитан"


def test_make_env_refuses_without_uv_or_pip(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cc, "sh", lambda cmd, log=None: calls.append(cmd) or 1)
    assert cc.make_env(tmp_path / "env", tmp_path / "s.log") is None
    assert any("pip install -q uv" in c for c in calls)


def test_make_env_falls_back_to_uv_pip(tmp_path, monkeypatch):
    env = tmp_path / "env"

    def fake(cmd, log=None):
        if cmd.startswith("uv venv"):
            (env / "bin").mkdir(parents=True); (env / "bin" / "python").write_text("")
            return 0
        if "-m pip --version" in cmd:
            return 1  # a venv without pip, as Colab gave on 2026-12-15
        return 0
    monkeypatch.setattr(cc, "sh", fake)
    assert cc.make_env(env, tmp_path / "s.log") == f"uv pip install -q --python {env / 'bin' / 'python'}"
