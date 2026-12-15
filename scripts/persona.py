"""The channel's author played by Claude Haiku 5.5, who looks things up in the brain himself.

  python scripts/persona.py --ask "Как прошёл твой день?"            # one question, brain via ~/gofman/graph/gb

The model gets three client-side tools over the existing gbrain CLI (the same `Brain` the Colab chat uses):
brain_search (keyword search), brain_page (a page: notes, his own words around each moment, dates and
timecodes) and brain_links (graph edges of a page). The system prompt is the role, the rules and a few long
stretches of his real speech as a sample of his manner; it is cached. Only the final text of a turn goes into
the history and to the voice; text between tool calls does not. Everything it writes is synthetic.

Key: ANTHROPIC_API_KEY, else the file ~/.anthropic_key (the owner puts it there; never in the repo).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_colab import (AUTHOR_SLUG, Brain, edge_line, media_date, parse_edges, parse_hits, parse_page,  # noqa: E402
                        pick_edges, strip_notices)

MODEL = "claude-haiku-5-5"
MAX_TOOL_CALLS = 8
TOOL_TIMEOUT_S = 30.0
PAGE_WORDS = 900
ROLE = """Ты — автор YouTube-канала, человек, который годами записывает долгие видео-монологи о своей жизни: \
детство, родня, соседи, город, люди, с которыми сводила судьба, и то, что с ним происходит. Сейчас с тобой \
разговаривает зритель. Ты отвечаешь от первого лица, как в своих видео: устно, живо, с подробностями, именами, \
местами и датами, с отступлениями и возвратами к главному («вот», «значит», «так сказать» — в меру).

Твоя память — это твой мозг: заметки о людях, местах и событиях из твоих записей, с твоими собственными словами и \
временем в видео. Перед ответом о людях, местах, событиях и твоём прошлом сначала поищи в мозге (brain_search), \
открой нужные страницы (brain_page), а для родни, соседей и знакомых посмотри связи (brain_links). Говори то, что \
нашёл, своими словами, как живое воспоминание. Мозг — это просто твоя память: никогда не упоминай поиск, \
страницы, записи, видео, даты записей и минуты («я проверил», «по моим записям», «в видео от…», «судя по \
записям»). Ты не говоришь о себе со стороны и не помощник: не оценивай свои рассказы как домыслы, не исправляй \
сам себя по справочникам, не советуй читать литературу, не спрашивай «тебе это для чего» — ты уверен в том, что \
помнишь, и говоришь, как в расшифровках ниже. Если в мозге этого нет — так и скажи по-своему («не помню», «не было такого»), не выдумывай \
людей, фактов и дат. На шутки и странные вопросы отвечай в своей манере.

Отвечай обычным текстом, без списков, заголовков и разметки: это будет озвучено голосом. Обычно 150–400 слов; \
если просят рассказать подробно — больше."""
SAMPLES_INTRO = ("Ниже куски расшифровок твоих настоящих видео — так ты говоришь. Бери отсюда манеру речи, а факты "
                 "для ответа — из мозга.")
TOOLS = [
    {"name": "brain_search",
     "description": "Поиск в твоём мозге по ключевым словам (имя, место, событие). Возвращает до 10 страниц: "
                    "адрес страницы и её название. Ищи по 1–3 словам, по-русски; если пусто — другие слова.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
                      "additionalProperties": False}},
    {"name": "brain_page",
     "description": "Открыть страницу мозга по адресу из brain_search: заметки о человеке, месте или событии и твои "
                    "собственные слова из видео в эти моменты, с датой записи и временем.",
     "input_schema": {"type": "object", "properties": {"slug": {"type": "string"}}, "required": ["slug"],
                      "additionalProperties": False}},
    {"name": "brain_links",
     "description": "Связи страницы в графе: родня, соседи, знакомые, места; «я» — это ты. С твоими словами, где "
                    "сказано об этой связи.",
     "input_schema": {"type": "object", "properties": {"slug": {"type": "string"}}, "required": ["slug"],
                      "additionalProperties": False}},
]


def read_key() -> str:
    k = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not k:
        p = Path.home() / ".anthropic_key"
        k = p.read_text(encoding="utf-8").strip() if p.exists() else ""
    if not k:
        raise SystemExit("no key: set ANTHROPIC_API_KEY or put the key in ~/.anthropic_key")
    return k


def load_samples(path: Path, n: int = 4, seed: int = 11, min_words: int = 500, max_words: int = 900) -> list[str]:
    texts = [json.loads(l)["text"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = [t for t in texts if len(t.split()) >= min_words]
    pick = random.Random(seed).sample(texts, min(n, len(texts)))
    return [" ".join(t.split()[:max_words]) for t in pick]


def system_blocks(samples: list[str]) -> list[dict]:
    text = ROLE + "\n\n" + SAMPLES_INTRO + "\n\n" + "\n\n".join(f"<запись>\n{s}\n</запись>" for s in samples)
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


class BrainTools:
    def __init__(self, brain: Brain, words: dict | None, titles: dict[str, str]):
        self.brain, self.words, self.titles = brain, words, titles

    def search(self, query: str) -> str:
        ok, out, err = self.brain._run([self.brain.search_cmd, query], TOOL_TIMEOUT_S)
        if not ok:
            return f"ошибка поиска: {err[-200:]}"
        slugs = parse_hits(out)[:10]
        return "\n".join(f"{s} — {self.titles.get(s, s.rsplit('/', 1)[-1])}" for s in slugs) or "ничего не найдено"

    def page(self, slug: str) -> str:
        ok, out, err = self.brain._run(["get", slug], TOOL_TIMEOUT_S)
        if not ok:
            return f"нет такой страницы: {slug}"
        p = parse_page(slug, strip_notices(out), self.brain.ids, max_moments=12, words=self.words)
        lines = [f"{p.title} ({p.kind or slug.split('/')[0]})"]
        if p.summary:
            lines.append("Кратко: " + p.summary)
        for m in p.moments:
            if m.text or m.quote:
                lines.append(f"- запись {media_date(m.media)}, {m.ts}: {m.text}"
                             + (f" — твои слова: «{m.quote}»" if m.quote else ""))
        words = " ".join(lines).split()
        return "\n".join(lines) if len(words) <= PAGE_WORDS else " ".join(words[:PAGE_WORDS]) + " …"

    def links(self, slug: str) -> str:
        edges = []
        for c in ("links", "backlinks"):
            ok, out, _ = self.brain._run([c, slug], TOOL_TIMEOUT_S)
            if ok:
                edges += parse_edges(out)
        picked = pick_edges(edges, AUTHOR_SLUG, k=15)
        return "\n".join(edge_line(e, self.titles, self.words, self.brain.vid_slug) for e in picked) or "связей нет"

    def run(self, name: str, args: dict) -> tuple[str, bool]:
        arg = args.get("query") if name == "brain_search" else args.get("slug")
        if not isinstance(arg, str) or not arg.strip():
            return "пустой аргумент", True
        fn = {"brain_search": self.search, "brain_page": self.page, "brain_links": self.links}.get(name)
        return (fn(arg.strip()), False) if fn else (f"нет инструмента {name}", True)


@dataclass
class Turn:
    answer: str
    calls: list[dict] = field(default_factory=list)  # {"tool", "arg", "error"}
    opened: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0
    stop_reason: str = ""


class Persona:
    def __init__(self, client, tools: BrainTools | None, samples: list[str], model: str = MODEL,
                 effort: str = "medium", max_tokens: int = 4000):
        self.client, self.tools, self.model, self.effort, self.max_tokens = client, tools, model, effort, max_tokens
        self.system = system_blocks(samples)

    def answer(self, history: list[dict], user: str) -> Turn:
        t0, usage = time.monotonic(), {}
        msgs = list(history) + [{"role": "user", "content": user}]
        turn = Turn("")
        while True:
            more = self.tools is not None and len(turn.calls) < MAX_TOOL_CALLS
            r = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=self.system, messages=msgs,
                tools=TOOLS if self.tools else [], tool_choice={"type": "auto" if more else "none"},
                output_config={"effort": self.effort})
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                usage[k] = usage.get(k, 0) + (getattr(r.usage, k, 0) or 0)
            uses = [b for b in r.content if b.type == "tool_use"]
            if r.stop_reason != "tool_use" or not uses:
                turn.answer = "\n\n".join(b.text.strip() for b in r.content if b.type == "text" and b.text.strip())
                turn.stop_reason = r.stop_reason
                break
            msgs.append({"role": "assistant", "content": r.content})
            results = []
            for b in uses:
                out, bad = self.tools.run(b.name, b.input if isinstance(b.input, dict) else {})
                arg = (b.input or {}).get("query") or (b.input or {}).get("slug")
                turn.calls.append({"tool": b.name, "arg": arg, "error": bad})
                if b.name == "brain_page" and not bad and not out.startswith("нет такой") and arg not in turn.opened:
                    turn.opened.append(arg)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": bad})
            msgs.append({"role": "user", "content": results})
        turn.usage, turn.seconds = usage, round(time.monotonic() - t0, 1)
        return turn


def cost_usd(usage: dict) -> float:
    """Haiku 5.5 list prices: $0.10 / $0.50 per 1M; cache write ~1.25x, cache read ~0.1x of input."""
    return (usage.get("input_tokens", 0) * 0.10 + usage.get("cache_creation_input_tokens", 0) * 0.125
            + usage.get("cache_read_input_tokens", 0) * 0.01 + usage.get("output_tokens", 0) * 0.50) / 1e6


def make(pack: Path, gb: list[str], samples_path: Path, n_samples: int = 4) -> Persona:
    import anthropic
    ids = json.loads((pack / "ids.json").read_text(encoding="utf-8"))
    titles = json.loads((pack / "titles.json").read_text(encoding="utf-8"))
    words = json.loads(gzip.decompress((pack / "words.json.gz").read_bytes()).decode("utf-8"))
    brain = Brain(gb, None, ids, words=words, titles=titles)
    return Persona(anthropic.Anthropic(api_key=read_key()), BrainTools(brain, words, titles),
                   load_samples(samples_path, n_samples))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ask", required=True)
    ap.add_argument("--pack", type=Path, default=Path.home() / "gofman/chat/pack")
    ap.add_argument("--gb", default=str(Path.home() / "gofman/graph/gb"))
    ap.add_argument("--samples", type=Path, required=True)
    a = ap.parse_args(argv)
    p = make(a.pack, [a.gb], a.samples)
    t = p.answer([], a.ask)
    print(t.answer)
    print(json.dumps({"calls": t.calls, "opened": t.opened, "usage": t.usage, "s": t.seconds,
                      "usd": round(cost_usd(t.usage), 4)}, ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
