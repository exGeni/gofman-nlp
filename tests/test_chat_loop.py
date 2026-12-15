"""A degenerate loop in the answer: detected, generation stopped, the loop cut off before history, log and voice."""
import json

import chat_colab as cc
from test_chat import make_chat

LIVE = ("Привет, как у тебя дела обстоят? Ну, я, в принципе, ничего нового не скажу. Значит, ну, я хочу показать, "
        "показать вам кое-что. Показывать, показывать, показывать. Ну вот я сейчас покажу вот это вот. "
        "Вот я сейчас покажу вот это вот. Вот, вот, вот, вот, вот. Вот, вот. " + "Вот. " * 300)

SPEECH = ("Ну вот, значит, я вам расскажу, как это было. Ну, жили мы тогда на окраине, вот, в старом доме, "
          "и сосед у нас был, ну, такой человек, вот, интересный. Он работал на заводе, значит, и каждое утро "
          "выходил рано, ну, часов в шесть. А я, вот, маленький был, смотрел в окно. И вот однажды он мне "
          "говорит: ну что, пойдёшь со мной? Я говорю: пойду. И вот мы пошли, ну, через весь город, через мост, "
          "мимо рынка, вот, где тогда торговали рыбой. Ну, рыба была хорошая, свежая, вот, прямо с баржи. "
          "А потом, значит, мы пришли на завод, и он мне показал станки, ну, большие такие, вот, шумные. "
          "Я тогда понял, ну, что хочу быть инженером. Вот так это было, значит. Ну вот.")


class LoopModel:
    """Says a few words, then «Вот.» until told to stop (or 5000 times)."""

    def __init__(self):
        self.after_stop = 0

    def count(self, msgs):
        return 10

    def stream(self, msgs, max_new=None, time_s=None, stop=None):
        yield "Ну, я хочу показать вам кое-что. "
        for _ in range(5000):
            if stop is not None and stop.is_set():
                self.after_stop += 1
                if self.after_stop > 1:  # the real StoppingCriteria ends generate at the next token
                    return
            yield "Вот. "


def test_live_loop_is_cut_keeping_one_pass():
    c = cc.loop_cut(LIVE)
    assert c is not None
    kept = LIVE[:c]
    assert kept.rstrip().lower().endswith("вот.") and kept.lower().count("вот") < 10
    assert "Показывать, показывать, показывать" in kept  # the author's own repeats before the loop stay


def test_ordinary_speech_with_fillers_is_not_cut():
    assert cc.loop_cut(SPEECH) is None
    assert cc.loop_cut(SPEECH + " " + SPEECH) is None  # a long answer that retells is not a loop either
    assert cc.loop_cut("вот " * 20) is None  # short: windows not full


def test_periodic_phrase_loop_keeps_one_phrase():
    text = "Я родился в Одессе. " + "Мы пошли на рынок и купили рыбу. " * 20
    kept = text[:cc.loop_cut(text)]
    assert kept.count("купили рыбу") == 1 and kept.startswith("Я родился в Одессе.")


def test_turn_stops_generation_and_cuts_before_history_and_log(tmp_path):
    model = LoopModel()
    chat = make_chat(tmp_path, None, model)
    out = list(chat.turn("Как дела?", brain_on=False))
    answer = chat.history[-1]["content"]
    assert model.after_stop <= 2  # generation ended right after the loop was seen
    assert answer.startswith("Ну, я хочу показать") and answer.count("Вот") <= 2
    assert out[-1].startswith(answer)
    rec = [json.loads(l) for l in (tmp_path / "logs" / "c.jsonl").read_text(encoding="utf-8").splitlines()][-1]
    assert rec["loop_cut"] is True and rec["loop_words_cut"] >= 0 and rec["answer"] == answer
    assert cc.sentences_for(answer)  # the voice gets the cut answer, not the loop


def test_ordinary_turn_is_not_flagged(tmp_path):
    chat = make_chat(tmp_path, None)
    list(chat.turn("Привет", brain_on=False))
    rec = json.loads((tmp_path / "logs" / "c.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["loop_cut"] is False and rec["loop_words_cut"] == 0
