"""Private chat with a trial LoRA adapter, with the corpus brain (plan revision 5, approved 2026-12-04).

Runs inside a Colab notebook the owner starts in the browser (GPU L4, Google Drive mounted), from one cell:

    from google.colab import drive; drive.mount('/content/drive')
    %run /content/drive/MyDrive/gofman-chat/chat_colab.py --model 9b

Drive folder gofman-chat/ (written by scripts/chat_pack.py): chat_config.json, ids.json, the brain archive,
adapter-4b.tar / adapter-9b.tar, this file. Nothing here is published: Gradio binds the VM's port with share=False
and the notebook shows it in a frame only the signed-in owner can open.

Flow: copy archive and adapter to local disk; in the background install bun + the pinned gbrain and restore the
brain into /content/brain (no keys: keyword search only); pip install unsloth + gradio; load base + adapter as
the trial did (thinking off, temperature 0.7, top_p 0.8, top_k 20, 400 new tokens); one warm-up brain call and
one warm-up answer; then the chat.

Per message, with "Мозг (экспериментально)" on: `gbrain search` with the previous and the current user message,
`gbrain get` on the best 2 pages in parallel, 20 s for all brain calls; the author's lines go into a system
message for this turn only (never into the history), fitted after the chat template with 400 tokens reserved.
Under every answer one note: "мозг выключен", "в мозге ничего не найдено", "мозг не ответил · ответ без контекста"
or "страницы, переданные модели (не цитаты)" with the pages that went into the prompt. One message at a time.

Voice out (tts_worker.py, the fine-tuned Qwen3-TTS) and voice in (asr_worker.py, GigaAM on the CPU: the recorded
question becomes the text message) run as separate processes in their own venvs; either failing leaves text chat.

Session: 20 minutes without a message or 60 in total → "сессия завершена", the log is closed and the VM released
(google.colab.runtime.unassign); a warning 2 minutes before the idle cutoff. Every answer is appended to
gofman-chat/logs/chat-<utc>.jsonl on Drive with synthetic: true.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import queue
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

DRIVE = Path("/content/drive/MyDrive/gofman-chat")
WORK = Path("/content/gofman-chat")
BRAIN_HOME = Path("/content/brain")
BUN_BIN = Path("/root/.bun/bin")
TTS_ENV = Path("/content/ttsenv")
TTS_OUT = Path("/content/tts")
ASR_ENV = Path("/content/asrenv")
# The microphone (owner's choice A2, 2026-12-15): GigaAM at the commit asr_colab.py pins, the e2e model (punctuation
# and normalised text), on the CPU so the GPU stays with the text model and the voice. chat_config.json "asr" wins.
ASR = {"model": "v3_e2e_rnnt", "device": "cpu", "max_s": 120, "timeout_s": 120,
       "pip": "gigaam @ git+https://github.com/salute-developers/GigaAM@e9bbf2e773eedd217c6f0d3b89b9728c41332b7d"}
GPU_LOCK = threading.Lock()  # one GPU job at a time: an answer or a voicing, never both

NOTE_OFF = "мозг выключен"
NOTE_EMPTY = "в мозге ничего не найдено"
NOTE_FAIL = "мозг не ответил · ответ без контекста"
NOTE_PAGES = "страницы, переданные модели (не цитаты)"
STATUS_BRAIN = "ищу в мозге…"
STATUS_WRITE = "пишу ответ…"
MODEL_ERROR = "ошибка модели, ответ прерван"
BLOCK_INTRO = ("Ты — автор этого канала и говоришь от первого лица. Ниже твои собственные слова из твоих прошлых "
               "записей (в кавычках) и заметки о них; где в заметках сказано «автор», это ты сам. Используй это, "
               "если подходит к вопросу, отвечай от «я» своими словами и не выдумывай того, чего здесь нет.")
DEFAULT_PROMPT = ("Ты — автор этого канала и говоришь от первого лица, как в своих видео. Отвечай развёрнуто и "
                  "живо, как в долгом монологе: рассказывай истории, детали, имена, места и даты, делай отступления "
                  "и возвращайся к ним, несколько абзацев. Опирайся на то, что знаешь из своих записей, и не "
                  "выдумывай того, чего там нет.")
AUTHOR_SLUG = "people/avtor-kanala"
REL_RU = {"parent_of": "родитель для", "grandparent_of": "дед или бабушка для", "sibling_of": "брат или сестра",
          "cousin_of": "двоюродный брат или сестра", "spouse_of": "супруг или супруга", "relative_of": "родственник",
          "same_as": "то же лицо, что", "knows": "знаком с", "friend_of": "друг", "classmate_of": "одноклассник",
          "teacher_of": "учитель для", "colleague_of": "коллега", "neighbor_of": "сосед", "lived_in": "жил в",
          "located_in": "находится в", "works_at": "работал в", "comes_from": "родом из"}
TEMPERATURE, TOP_P, TOP_K = 0.7, 0.8, 20
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
ROLE_RE = re.compile(r"(?:^|\n)\s*(?:<\|im_start\|>)?(?:assistant|user)\s*(?:\n|$)")
AGENT_RE = re.compile(r"\[AGENT\].*?\[/AGENT\]", re.S)
NOTICE_RE = re.compile(r"^(\[gbrain|\[models\]|UPGRADE_AVAILABLE|Keyword matches|No results)", re.M)
HIT_RE = re.compile(r"^\[[0-9.]+\] (\S+)", re.M)
MOMENT_RE = re.compile(r"^- \[\[(media/[^\]|]+)(?:\|[^\]]*)?\]\]\s*\[(\d{1,2}(?::\d{2}){1,2})\]:\s*(.+?)\s*$", re.M)


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------- gbrain output ----------

def strip_notices(out: str) -> str:
    out = AGENT_RE.sub("", out)
    return "\n".join(l for l in out.splitlines() if not NOTICE_RE.match(l))


def parse_hits(out: str) -> list[str]:
    seen: list[str] = []
    for s in HIT_RE.findall(strip_notices(out)):
        if s not in seen:
            seen.append(s)
    return seen


def norm_slug(slug: str) -> str:
    """Links on entity pages may carry a trailing '-' the media page slug lacks: compare without it."""
    s = slug.strip().removesuffix(".md").lower()
    return re.sub(r"[-_]+$", "", s)


def seconds(ts: str) -> int:
    n = 0
    for p in ts.split(":"):
        n = n * 60 + int(p)
    return n


def youtu(video_id: str, s: int) -> str:
    return f"https://youtu.be/{video_id}?t={s}"


def frontmatter(text: str) -> dict[str, str]:
    m = re.match(r"\s*---\n(.*?)\n---\n", text, re.S)
    out: dict[str, str] = {}
    for l in (m.group(1).splitlines() if m else []):
        k, sep, v = l.partition(":")
        if sep and not l.startswith((" ", "-")):
            out[k.strip()] = v.strip().strip("'\"")
    return out


def section(text: str, heading: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}\s*\n(.*?)(?=^## |^<!--|\Z)", text, re.S | re.M)
    return m.group(1).strip() if m else ""


@dataclass
class Moment:
    media: str
    ts: str
    text: str
    link: str | None
    quote: str = ""


@dataclass
class Page:
    slug: str
    title: str
    kind: str
    moments: list[Moment] = field(default_factory=list)
    summary: str = ""
    edge_lines: list[str] = field(default_factory=list)

    @property
    def link(self) -> str | None:
        return next((m.link for m in self.moments if m.link), None)


def media_date(slug: str) -> str:
    m = re.search(r"/(\d{4})(\d{2})(\d{2})-", slug)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""


def quote_at(lines: list | None, sec: int, before: int = 5, after: int = 45, max_words: int = 60) -> str:
    """His own words from the transcript around a moment: lines starting in [sec-before, sec+after]."""
    words = " ".join(t for s, t in (lines or []) if sec - before <= s <= sec + after and not t.startswith("[")).split()
    return " ".join(words[:max_words]) + ("…" if len(words) > max_words else "")


def parse_page(slug: str, text: str, ids: dict[str, str], max_moments: int = 8, words: dict | None = None) -> Page:
    fm = frontmatter(text)
    page = Page(slug=slug, title=fm.get("title") or slug.rsplit("/", 1)[-1], kind=fm.get("type", ""))
    if slug.startswith("media/"):
        vid = fm.get("video_id") or ids.get(norm_slug(slug))
        page.summary = " ".join(section(text, "Кратко").split())
        if vid:
            page.moments.append(Moment(slug, "0:00", "", youtu(vid, 0)))
        return page
    for media, ts, line in MOMENT_RE.findall(section(text, "Что говорит автор")):
        line = line.removesuffix("(stale)").strip()
        vid = ids.get(norm_slug(media))
        q = quote_at((words or {}).get(vid), seconds(ts)) if vid else ""
        page.moments.append(Moment(media, ts, line, youtu(vid, seconds(ts)) if vid else None, q))
        if len(page.moments) >= max_moments:
            break
    return page


# ---------- graph edges (gbrain links / backlinks) ----------

@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    rel: str
    vid: str
    ts: str
    stance: str
    quote: str


def parse_edges(out: str) -> list[Edge]:
    """The JSON array of `gbrain links|backlinks`, with notice lines possibly before and after it."""
    lines = out.splitlines()
    starts = [k for k, l in enumerate(lines) if l.strip() in ("[", "[]") or l.startswith("[{")]
    ends = [k for k, l in enumerate(lines) if l.strip() in ("]", "[]") or l.rstrip().endswith("}]")]
    if not starts or not ends or ends[-1] < starts[0]:
        return []
    try:
        data = json.loads("\n".join(lines[starts[0]:ends[-1] + 1]))
    except ValueError:
        return []
    edges: list[Edge] = []
    for r in data if isinstance(data, list) else []:
        if not isinstance(r, dict):
            continue
        src, dst, ctx = r.get("from_slug"), r.get("to_slug"), r.get("context")
        if not (isinstance(src, str) and isinstance(dst, str) and isinstance(ctx, str)):
            continue
        parts = ctx.split(" | ", 2)
        m = re.match(r"yt:(\S+)\s+t=(\d{1,2}(?::\d{2}){1,2})", parts[0].strip())
        if not m:
            continue
        stance = parts[1].strip() if len(parts) > 1 else ""
        quote = parts[2].strip().strip("«»").strip() if len(parts) > 2 else ""
        edges.append(Edge(src, dst, str(r.get("link_type") or ""), m.group(1), m.group(2), stance, quote))
    return edges


def pick_edges(edges: list[Edge], author: str = AUTHOR_SLUG, k: int = 3) -> list[Edge]:
    """Distinct edges, those not touching the author's own page first."""
    seen, out = set(), []
    for e in edges:
        key = (e.src, e.dst, e.rel, e.vid, e.ts)
        if key not in seen:
            seen.add(key)
            out.append(e)
    out.sort(key=lambda e: author in (e.src, e.dst))  # stable: keeps gbrain's order otherwise
    windows, fresh, again = set(), [], []
    for e in out:  # edges from the same stretch of a video would repeat one transcript window: those go last
        w = (e.vid, seconds(e.ts) // 60)
        (again if w in windows else fresh).append(e)
        windows.add(w)
    return (fresh + again)[:k]


def edge_line(e: Edge, titles: dict[str, str], words: dict | None, vid_slug: dict[str, str],
              author: str = AUTHOR_SLUG) -> str:
    def name(s: str) -> str:
        return "я" if s == author else titles.get(s) or s.rsplit("/", 1)[-1]
    q = quote_at((words or {}).get(e.vid), seconds(e.ts))
    said = f"«{q}»" if q else (f"по записи графа: «{e.quote}»" if e.quote else "")
    date = media_date(vid_slug.get(e.vid, ""))
    where = f"запись {date}, {e.ts}" if date else e.ts
    rel = REL_RU.get(e.rel, e.rel.replace("_", " "))
    return f"- {name(e.src)} — {rel} — {name(e.dst)}" + (f": {said}" if said else "") + f" ({where})"


# ---------- the block for the prompt ----------

def block_entries(pages: list[Page], max_words: int = 600) -> list[tuple[str, str]]:
    """(page slug, line) pairs, at most max_words in all; the title line counts too."""
    out: list[tuple[str, str]] = []
    words = len(BLOCK_INTRO.split())
    for p in pages:
        ml = [f"- «{m.quote}» (запись {media_date(m.media)}, {m.ts})" if m.quote else
              f"- заметка: {m.text} (запись {media_date(m.media)}, {m.ts})" for m in p.moments if m.text]
        lines = ml[:3] + p.edge_lines + ml[3:]
        if p.summary:
            lines.append("- " + " ".join(p.summary.split()[:80]))
        head = f"{p.title}:"
        for i, l in enumerate(lines):
            add = ([(p.slug, head)] if i == 0 else []) + [(p.slug, l)]
            n = sum(len(x.split()) for _, x in add)
            if words + n > max_words:
                return out
            out += add
            words += n
    return out


def render_block(entries: list[tuple[str, str]]) -> str:
    return BLOCK_INTRO + "\n\n" + "\n".join(l for _, l in entries) if entries else ""


def pages_in(entries: list[tuple[str, str]]) -> list[str]:
    seen: list[str] = []
    for s, _ in entries:
        if s not in seen:
            seen.append(s)
    return seen


def fit_messages(history: list[dict], user: str, entries: list[tuple[str, str]], count_tokens, ctx: int = 4096,
                 new_tokens: int = 400, turns: int = 6, prompt: str = ""):
    """Messages for this turn and the block entries that went in. Drops the oldest turns first, then block lines
    from the end; the current message always stays."""
    hist = list(history[-2 * turns:])
    ents = list(entries)

    def build():
        system = "\n\n".join(x for x in (prompt, render_block(ents)) if x)
        sys_msg = [{"role": "system", "content": system}] if system else []
        return sys_msg + hist + [{"role": "user", "content": user}]
    while count_tokens(build()) + new_tokens > ctx and hist:
        hist = hist[2:]
    while count_tokens(build()) + new_tokens > ctx and ents:
        ents = ents[:-1]
        if ents and ents[-1][1].endswith(":") and not ents[-1][1].startswith("- "):
            ents = ents[:-1]  # a title line without its lines
    return build(), ents


# ---------- gbrain calls ----------

@dataclass
class Recall:
    status: str  # ok | empty | fail
    pages: list[Page] = field(default_factory=list)
    seconds: float = 0.0
    log: str = ""


class Brain:
    def __init__(self, cmd: list[str], env: dict | None, ids: dict[str, str], budget_s: float = 20.0,
                 n_pages: int = 2, search_cmd: str = "search", clock=time.monotonic, words: dict | None = None,
                 titles: dict[str, str] | None = None, author: str = AUTHOR_SLUG):
        self.cmd, self.env, self.ids, self.words = cmd, env, ids, words
        self.titles, self.author = titles or {}, author
        self.vid_slug = {v: k for k, v in ids.items()}
        self.budget_s, self.n_pages, self.search_cmd, self.clock = budget_s, n_pages, search_cmd, clock

    def _run(self, args: list[str], timeout: float) -> tuple[bool, str, str]:
        if timeout <= 0:
            return False, "", "no time left"
        posix = os.name == "posix"
        try:
            p = subprocess.Popen(self.cmd + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 encoding="utf-8", errors="replace", env=self.env, start_new_session=posix)
        except OSError as e:
            return False, "", str(e)
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL) if posix else p.kill()
            except (ProcessLookupError, PermissionError):
                pass
            p.communicate()
            return False, "", f"timeout after {timeout:.1f} s: {' '.join(args[:1])}"
        return p.returncode == 0, out, err

    def lookup(self, query: str, n_pages: int | None = None, graph: bool = False) -> Recall:
        t0 = self.clock()

        def left() -> float:
            return self.budget_s - (self.clock() - t0)
        ok, out, err = self._run([self.search_cmd, query], left())
        if not ok:
            return Recall("fail", seconds=self.clock() - t0, log=err[-500:])
        slugs = parse_hits(out)
        if not slugs:
            return Recall("empty", seconds=self.clock() - t0)
        pick = [s for s in slugs if not s.startswith("media/")][:n_pages or self.n_pages] or slugs[:1]
        with ThreadPoolExecutor(len(pick)) as ex:
            got = list(ex.map(lambda s: (s, self._run(["get", s], left())), pick))
        parsed, logs = [], []
        for s, (ok, out, err) in got:
            if ok:
                parsed.append(parse_page(s, strip_notices(out), self.ids, words=self.words))
            else:
                logs.append(err[-300:])
        persons = [p for p in parsed if p.slug.startswith("people/")][:3] if graph and left() >= 4 else []
        jobs = [(p, c) for p in persons for c in ("links", "backlinks")]
        if jobs:
            with ThreadPoolExecutor(len(jobs)) as ex:
                res = list(ex.map(lambda j: (j[0], self._run([j[1], j[0].slug], left() - 1)), jobs))
            found: dict[str, list[Edge]] = {}
            for p, (ok, out, err) in res:
                if ok:
                    found.setdefault(p.slug, []).extend(parse_edges(out))
                else:
                    logs.append(err[-300:])
            for p in persons:
                p.edge_lines = [edge_line(e, self.titles, self.words, self.vid_slug, self.author)
                                for e in pick_edges(found.get(p.slug, []), self.author)]
        pages = [p for p in parsed if p.edge_lines or (p.moments and (p.summary or any(m.text for m in p.moments)))]
        dt = self.clock() - t0
        if pages:
            return Recall("ok", pages, dt, "\n".join(logs))
        return Recall("fail" if logs else "empty", seconds=dt, log="\n".join(logs))


# ---------- notes under an answer ----------

def note_for(brain_on: bool, recall: Recall | None, used: list[str]) -> str:
    if not brain_on:
        return f"_{NOTE_OFF}_"
    if recall is None or recall.status == "fail":
        return f"_{NOTE_FAIL}_"
    pages = [p for s in used for p in recall.pages if p.slug == s][:3]
    if not pages:
        return f"_{NOTE_EMPTY}_"
    links = [f"[{p.title}]({p.link})" if p.link else p.title for p in pages]
    return f"_{NOTE_PAGES}:_ " + " · ".join(links)


def query_for(prev_user: str | None, user: str) -> str:
    return " ".join(x.strip() for x in (prev_user or "", user) if x and x.strip())[:400]


def clean(text: str) -> str:
    text = THINK_RE.sub("", text)
    text = ROLE_RE.split(text, maxsplit=1)[0]  # a next turn leaked through: keep only this answer
    for t in ("<|im_end|>", "<|endoftext|>", "<|im_start|>assistant", "<think>", "</think>"):
        text = text.replace(t, "")
    return text.strip()


# ---------- session clock and log ----------

class Session:
    def __init__(self, idle_s: float = 1200, total_s: float = 3600, warn_s: float = 120, clock=time.monotonic):
        self.idle_s, self.total_s, self.warn_s, self.clock = idle_s, total_s, warn_s, clock
        self.start = self.last = clock()
        self.warned = self.ended = False

    def touch(self) -> None:
        self.last, self.warned = self.clock(), False

    def check(self) -> str | None:
        """'warn' once per idle stretch, 'end' once; None otherwise."""
        if self.ended:
            return None
        now = self.clock()
        if now - self.last >= self.idle_s or now - self.start >= self.total_s:
            self.ended = True
            return "end"
        if not self.warned and now - self.last >= self.idle_s - self.warn_s:
            self.warned = True
            return "warn"
        return None


class Log:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, rec: dict) -> None:
        rec = {"utc": utc(), "synthetic": True, **rec}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


# ---------- presets compared in chat v2 (the A/B/C/D run) ----------

@dataclass(frozen=True)
class Preset:
    name: str
    prompt: str = ""
    pages: int = 2
    block_words: int = 600
    ctx: int = 4096
    new_tokens: int = 400
    time_s: float = 180.0
    graph: bool = False
    turns: int = 6


PRESETS = {"A": Preset("A")}  # A: the chat as of 2026-12-04
PRESETS["B"] = Preset("B", DEFAULT_PROMPT, pages=4, block_words=1000, ctx=8192, new_tokens=1000, time_s=300.0, turns=3)
PRESETS["C"] = replace(PRESETS["B"], name="C", graph=True)
PRESETS["D"] = replace(PRESETS["C"], name="D")  # C's settings, run with the long-form adapter
LONG_TOKENS, LONG_S, LONG_MARK = 3000, 600.0, "!long "


def preset_from(cfg: dict) -> Preset:
    """The chat's preset: cfg["chat_preset"] if named, else one built from cfg["limits"] (older packs)."""
    if cfg.get("chat_preset") in PRESETS:
        return PRESETS[cfg["chat_preset"]]
    lim = cfg.get("limits", {})
    return Preset("limits", "", 2, lim.get("block_words", 600), lim.get("ctx", 4096), lim.get("new_tokens", 400),
                  180.0, False, lim.get("turns", 6))


# ---------- voice (pure parts tested; the worker is scripts/tts_worker.py) ----------

VOICE_LOADING = "голос ещё загружается"
VOICE_OFF = "голос не подключён"
MIC_OFF = "микрофон не подключён"
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
URL_RE = re.compile(r"https?://\S+")
SENT_RE = re.compile(r"(?<=[.!?…])\s+")


def speech_text(answer: str) -> str:
    """The answer as plain text to read aloud: no markdown, links or URLs, one line per paragraph."""
    t = MD_LINK_RE.sub(r"\1", answer or "")
    t = URL_RE.sub("", t)
    t = re.sub(r"[*_#`>|~]+", "", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def sentences_for(answer: str, max_chars: int = 800, max_len: int = 200) -> list[str]:
    """Sentences to voice, each at most max_len characters (long ones cut at a comma or a space), in all at most
    max_chars: the rest of the answer stays text only. Always at least one piece when there is text."""
    out: list[str] = []
    for para in speech_text(answer).splitlines():
        for s in SENT_RE.split(para.strip()):
            s = s.strip()
            while len(s) > max_len:
                cut = max(s.rfind(", ", 0, max_len), s.rfind(" ", 0, max_len))
                cut = cut if cut > max_len // 3 else max_len
                out.append(s[:cut].rstrip(" ,"))
                s = s[cut:].lstrip(" ,")
            if s and re.search(r"\w", s):
                out.append(s)
    kept, n = [], 0
    for s in out:
        if kept and n + len(s) > max_chars:
            break
        kept.append(s)
        n += len(s) + 1
    return kept


class Voice:
    """Talks to tts_worker.py over JSON lines. start() is given the worker command once its env is ready;
    speak() blocks (holding GPU_LOCK) until the wav is written, the timeout passes or the worker dies. A worker
    that times out or dies is restarted once; after a second failure the voice is off for the session."""

    what, loading, env_extra = "голос", VOICE_LOADING, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

    def __init__(self, timeout_s: float = 240.0, load_timeout_s: float = 600.0):
        self.timeout_s, self.load_timeout_s = timeout_s, load_timeout_s
        self.cmd: list[str] | None = None
        self.proc = None
        self.lines: queue.Queue = queue.Queue()
        self.state = "loading"   # loading | ready | failed
        self.reason = self.loading
        self.restarts = 0
        self.info: dict = {}
        self.n = 0

    def start(self, cmd: list[str]) -> None:
        self.cmd = cmd
        self._spawn()

    def fail(self, reason: str) -> None:
        self.state, self.reason = "failed", reason

    def _spawn(self) -> None:
        self.lines = queue.Queue()
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     encoding="utf-8", bufsize=1,
                                     env={**os.environ, **self.env_extra})
        q, out = self.lines, self.proc.stdout
        threading.Thread(target=lambda: [q.put(l) for l in out] + [q.put(None)], daemon=True).start()
        msg = self._read(self.load_timeout_s)
        if msg and msg.get("ready"):
            self.state, self.reason, self.info = "ready", "", msg
        else:
            self._kill()
            self.fail(f"{self.what} не загрузился: " + ((msg or {}).get("fatal") or "нет ответа"))

    def _read(self, timeout: float) -> dict | None:
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            try:
                line = self.lines.get(timeout=left)
            except queue.Empty:
                return None
            if line is None:
                return None
            try:
                return json.loads(line)
            except ValueError:
                continue  # a library's stray print

    def _kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    def speak(self, answer: str, max_chars: int = 800, batch: int = 8) -> dict:
        """{"path", "seconds", "compute_s", ...} or {"error": reason}."""
        if self.state != "ready":
            return {"error": self.reason}
        sents = sentences_for(answer, max_chars)
        if not sents:
            return {"error": "нечего озвучивать"}
        self.n += 1
        with GPU_LOCK:
            msg = self._ask({"id": f"t{self.n}", "sentences": sents, "batch": batch})
        if msg is None:
            return {"error": self._restart("голос отключён: синтез дважды не ответил", "синтез не ответил вовремя")}
        return {**msg, "chars": sum(len(s) for s in sents)}

    def _ask(self, req: dict) -> dict | None:
        """Send one request; its answer, or None when the worker is gone or silent past the timeout."""
        try:
            self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            msg = self._read(self.timeout_s)
        except (BrokenPipeError, OSError):
            msg = None
        while msg is not None and msg.get("id") != req["id"]:  # a late answer to an earlier, timed-out request
            msg = self._read(self.timeout_s)
        return msg

    def _restart(self, off_reason: str, error: str) -> str:
        """After a silent or dead worker: restart once; a second failure turns this worker off for the session."""
        self._kill()
        if self.restarts >= 1:
            self.fail(off_reason)
        else:
            self.restarts += 1
            self._spawn()
        return error


class Ears(Voice):
    """The microphone: asr_worker.py (GigaAM on the CPU, so no GPU_LOCK) turns a recording into the question's
    text. Same worker handling as Voice: one restart, then the microphone is off and the text box still works."""

    what, loading, env_extra = "микрофон", "распознавание речи ещё загружается", {}

    def hear(self, path: str | None) -> dict:
        """{"text", "seconds", "compute_s"} or {"error": reason}."""
        if not path:
            return {"error": "нет записи"}
        if self.state != "ready":
            return {"error": self.reason}
        self.n += 1
        msg = self._ask({"id": f"a{self.n}", "path": str(path)})
        if msg is None:
            return {"error": self._restart("микрофон отключён: распознавание дважды не ответило",
                                           "распознавание не ответило вовремя")}
        if not msg.get("error") and not (msg.get("text") or "").strip():
            return {**msg, "error": "в записи не распознано ни слова"}
        return msg


# ---------- one chat turn (UI-free, tested with fakes) ----------

class Chat:
    """model needs .count(messages) -> int and .stream(messages) -> iterator of text pieces."""

    def __init__(self, model, brain: Brain | None, log: Log, session: Session, cfg: dict, model_tag: str):
        self.model, self.brain, self.log, self.session, self.cfg, self.tag = model, brain, log, session, cfg, model_tag
        self.history: list[dict] = []  # user/assistant only; never the block, never notes
        self.notices: list[str] = []
        self.lock = threading.Lock()

    def turn(self, user: str, brain_on: bool, preset: Preset | None = None, new_tokens: int | None = None,
             meta: dict | None = None):
        """Yields the assistant text to show so far; the last yield carries the note."""
        self.session.touch()
        ps = preset or preset_from(self.cfg)
        nt = new_tokens or ps.new_tokens
        time_s = LONG_S if nt > ps.new_tokens else ps.time_s
        prev = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), None)
        recall, entries, q = None, [], query_for(prev, user)
        if brain_on and self.brain is not None:
            yield STATUS_BRAIN
            recall = self.brain.lookup(q, n_pages=ps.pages, graph=ps.graph)
            if recall.status == "ok":
                entries = block_entries(recall.pages, ps.block_words)
        yield STATUS_WRITE
        msgs, used_entries = fit_messages(self.history, user, entries, self.model.count, ps.ctx, nt, ps.turns,
                                          ps.prompt)
        used = pages_in(used_entries)
        edge_set = {l for p in (recall.pages if recall else []) for l in p.edge_lines}
        text, err = "", None
        t0 = time.monotonic()
        try:
            for piece in self.model.stream(msgs, max_new=nt, time_s=time_s):
                text += piece
                yield clean(text) or STATUS_WRITE
        except Exception as e:  # one bad message must not end the session
            err = f"{type(e).__name__}: {e}"[:300]
        answer = clean(text)
        note = note_for(brain_on and self.brain is not None, recall, used)
        shown = (answer or "") + (f"\n\n_{MODEL_ERROR}_" if err else "") + f"\n\n{note}"
        self.history += [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
        self.log.write({"event": "turn", "model": self.tag, "brain_on": brain_on, "query": q if brain_on else None,
                        "brain_status": recall.status if recall else None,
                        "brain_s": round(recall.seconds, 1) if recall else None,
                        "brain_log": recall.log if recall and recall.log else None,
                        "pages_found": [p.slug for p in recall.pages] if recall else [], "pages_used": used,
                        "user": user, "answer": answer, "error": err, "gen_s": round(time.monotonic() - t0, 1),
                        "answer_words": len(answer.split()), "edges_used": sum(l in edge_set for _, l in used_entries),
                        "settings": {**asdict(ps), "new_tokens": nt, "time_s": time_s, "temperature": TEMPERATURE,
                                     "top_p": TOP_P, "top_k": TOP_K, "thinking": False}, **(meta or {})})
        self.session.touch()
        yield shown.strip()


# ---------- Colab side (not run by tests) ----------

def sh(cmd: str, log: Path | None = None) -> int:
    with (log.open("a") if log else open(os.devnull, "w")) as f:
        return subprocess.run(["bash", "-lc", cmd], stdout=f, stderr=subprocess.STDOUT).returncode


def make_env(env: Path, log: Path) -> str | None:
    """A venv on top of Colab's packages (its torch), with a working installer. Returns the pip command prefix,
    or None. Colab (2026-12-15): `python3 -m venv` no longer gives a venv with pip, so uv makes and fills it;
    a half-made env from an earlier run is made again."""
    py = env / "bin" / "python"
    if py.exists() and sh(f"{py} -m pip --version", log) == 0:
        return f"{py} -m pip install -q"
    if sh("command -v uv", log) and sh("python3 -m pip install -q uv", log):
        return None
    shutil.rmtree(env, ignore_errors=True)
    if sh(f"uv venv -q --system-site-packages --seed {env}", log) or not py.exists():
        return None
    if sh(f"{py} -m pip --version", log) == 0:
        return f"{py} -m pip install -q"
    return f"uv pip install -q --python {py}"


def log_tail(log: Path, n: int = 2, width: int = 240) -> str:
    """The last error lines of a setup log, for a failure reason the owner can read in the chat."""
    try:
        lines = [l.strip() for l in log.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    except OSError:
        return "журнал установки не прочитан"
    errs = [l for l in lines if re.search(r"error|Error|ERROR|No module", l)] or lines
    return " | ".join(errs[-n:])[-width:] or "журнал установки пуст"


def setup_brain(cfg: dict, archive: Path, log: Path) -> str | None:
    """Install bun + the pinned gbrain and restore the archive. Returns an error line or None."""
    if sh(f'curl -fsSL https://bun.sh/install | bash -s "bun-v{cfg["bun_version"]}"', log):
        return "bun не установился"
    path = f"{BUN_BIN}:{os.environ['PATH']}"
    if sh(f'PATH={path} bun install -g "{cfg["gbrain_ref"]}"', log):
        return "gbrain не установился"
    r = subprocess.run([str(BUN_BIN / "gbrain"), "--version"], capture_output=True, text=True,
                       env={**os.environ, "PATH": path})  # gbrain's launcher runs `bun` from PATH
    v = r.stdout + r.stderr
    if cfg["gbrain_version"] not in v:
        return f"версия gbrain {v.strip()!r} не совпадает со снимком {cfg['gbrain_version']}"
    done = BRAIN_HOME / ".restored-from"
    if done.exists() and done.read_text() == archive.name:
        return None
    shutil.rmtree(BRAIN_HOME, ignore_errors=True)
    if sh(f'env -i HOME=/root PATH={path} GBRAIN_FTS_LANGUAGE=russian gbrain backup restore "{archive}" '
          f'--into "{BRAIN_HOME}"', log):
        return "снимок мозга не восстановился"
    done.write_text(archive.name)
    return None


def setup_voice(drive: Path, vcfg: dict, log: Path) -> tuple[str | None, list[str] | None]:
    """Copy the voice checkpoint from Drive and make a venv for qwen-tts on top of Colab's torch.
    Returns (error line, None) or (None, the worker command)."""
    src = drive.parent / vcfg["dir"]
    if not (src / "model.safetensors").exists():
        return f"нет модели голоса на Диске: {vcfg['dir']}", None
    dst = Path("/content/voice-ckpt")
    if not (dst / "model.safetensors").exists() or (dst / "model.safetensors").stat().st_size != \
            (src / "model.safetensors").stat().st_size:
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
    py = TTS_ENV / "bin" / "python"
    pip = make_env(TTS_ENV, log)
    if pip is None:
        return "не создалось окружение для голоса: " + log_tail(log), None
    if sh(f"{pip} qwen-tts soundfile", log):
        return "qwen-tts не установился: " + log_tail(log), None
    worker = Path(__file__).with_name("tts_worker.py")
    if not worker.exists():
        worker = drive / "tts_worker.py"
    return None, [str(py), str(worker), "--ckpt", str(dst), "--out", str(TTS_OUT), "--speaker", vcfg["speaker"]]


def setup_asr(drive: Path, acfg: dict, log: Path) -> tuple[str | None, list[str] | None]:
    """A venv for GigaAM on top of Colab's torch (its numpy/onnx/hydra pins stay out of the unsloth env).
    torchaudio must match the torch it sits on: when the venv cannot import it, the matching version is installed.
    Returns (error line, None) or (None, the worker command)."""
    if not shutil.which("ffmpeg"):
        return "нет ffmpeg на машине", None
    py = ASR_ENV / "bin" / "python"
    pip = make_env(ASR_ENV, log)
    if pip is None:
        return "не создалось окружение для распознавания: " + log_tail(log), None
    # The package without its exact pins (hydra 1.3.*, onnx 1.19.*, onnxruntime 1.23.*), then what it imports,
    # at versions found for Colab's Python: its pins may not exist for a newer Python.
    if sh(f'{pip} --no-deps "{acfg["pip"]}"', log) or \
            sh(f"{pip} hydra-core omegaconf onnxruntime sentencepiece soundfile tqdm", log):
        return "GigaAM не установился: " + log_tail(log), None
    if sh(f'{py} -c "import gigaam"', log):  # torchaudio missing or built for another torch: match Colab's torch
        sh(f'{pip} "torchaudio==$({py} -c "import torch; print(torch.__version__.split(\'+\')[0])")"', log)
        if sh(f'{py} -c "import gigaam"', log):
            return "GigaAM не импортируется: " + log_tail(log), None
    worker = Path(__file__).with_name("asr_worker.py")
    if not worker.exists():
        worker = drive / "asr_worker.py"
    return None, [str(py), str(worker), "--model", acfg["model"], "--device", acfg["device"],
                  "--max-s", str(acfg["max_s"])]


class ColabModel:
    def __init__(self, adapter_dir: Path, load_4bit: bool, ctx: int, new_tokens: int, repetition_penalty: float = 1.0):
        from unsloth import FastLanguageModel
        self.model, tok = FastLanguageModel.from_pretrained(model_name=str(adapter_dir), max_seq_length=ctx,
                                                            load_in_4bit=load_4bit, load_in_16bit=not load_4bit)
        self.tok = getattr(tok, "tokenizer", tok)
        FastLanguageModel.for_inference(self.model)
        self.new_tokens, self.repetition_penalty = new_tokens, repetition_penalty
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.eos = [i for i in {im_end, self.tok.eos_token_id} if isinstance(i, int) and i >= 0]
        import transformers
        transformers.set_seed(3407)  # once per session: each answer still differs

    def seed(self, n: int) -> None:
        import transformers
        transformers.set_seed(n)

    def _prompt(self, msgs: list[dict]) -> str:
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def count(self, msgs: list[dict]) -> int:
        return len(self.tok(self._prompt(msgs))["input_ids"])

    def stream(self, msgs: list[dict], max_new: int | None = None, time_s: float = 180.0):
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
        deadline = time.monotonic() + time_s

        class Until(StoppingCriteria):
            def __call__(self, *a, **k):
                return time.monotonic() > deadline
        ids = self.tok(self._prompt(msgs), return_tensors="pt").to(self.model.device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=time_s)
        err: list[BaseException] = []

        def run():
            try:
                self.model.generate(**ids, streamer=streamer, max_new_tokens=max_new or self.new_tokens,
                                    temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, do_sample=True,
                                    eos_token_id=self.eos, repetition_penalty=self.repetition_penalty,
                                    stopping_criteria=StoppingCriteriaList([Until()]))
            except BaseException as e:  # noqa: BLE001 - re-raised in the caller's thread
                err.append(e)
                streamer.end()
        with GPU_LOCK:
            th = threading.Thread(target=run, daemon=True)
            th.start()
            for piece in streamer:
                yield piece
            th.join(5)
        if err:
            raise err[0]


def build_ui(chat: Chat, header: str, brain_default: bool, brain_ready: bool, preset_default: str = "A",
             voice: Voice | None = None, vcfg: dict | None = None, ears: Ears | None = None):
    import gradio as gr
    try:
        bot = gr.Chatbot(type="messages", height=520, show_label=False)
    except TypeError:
        bot = gr.Chatbot(height=520, show_label=False)
    skip = getattr(gr, "skip", None)

    def respond(msg, hist, brain_on, preset_name):
        msg = (msg or "").strip()
        if not msg or chat.session.ended:
            yield hist, ""
            return
        hist = list(hist or []) + [{"role": "user", "content": msg}, {"role": "assistant", "content": ""}]
        for shown in chat.turn(msg, bool(brain_on) and brain_ready, PRESETS.get(preset_name)):
            hist[-1] = {"role": "assistant", "content": shown}
            yield hist, ""

    def voice_out(on):
        if not on or voice is None or chat.session.ended:
            return gr.update(value=None, label="Голос")
        last = chat.history[-1]["content"] if chat.history and chat.history[-1]["role"] == "assistant" else ""
        r = voice.speak(last, (vcfg or {}).get("max_chars", 800), (vcfg or {}).get("batch", 8))
        chat.log.write({"event": "voice", **{k: r.get(k) for k in ("path", "seconds", "compute_s", "chars",
                                                                   "sentences", "batch", "error")}})
        if r.get("error"):
            return gr.update(value=None, label=f"Голос: {r['error']}")
        return gr.update(value=r["path"], label=f"Голос · синтетический · {r['seconds']} с звука, "
                                                f"синтез {r['compute_s']} с")

    def hear_in(path):
        """The recording → the text box (then sent as a typed question). An error stays in the microphone's label."""
        r = ears.hear(path) if ears is not None else {"error": MIC_OFF}
        chat.log.write({"event": "asr", **{k: r.get(k) for k in ("seconds", "compute_s", "pieces", "error")},
                        "chars": len(r.get("text") or "")})
        if r.get("error"):
            return "", gr.update(value=None, label=f"Микрофон: {r['error']}")
        return r["text"].strip(), gr.update(value=None, label=f"Микрофон · распознано за {r['compute_s']} с")

    def notices(hist):
        with chat.lock:
            items, chat.notices[:] = list(chat.notices), []
        if not items:
            return skip() if skip else hist
        return list(hist or []) + [{"role": "assistant", "content": f"**{x}**"} for x in items]

    with gr.Blocks(title="Разговор с пробной моделью (приватно)") as demo:
        gr.Markdown(header)
        bot.render()
        with gr.Row():
            box = gr.Textbox(placeholder="Ваш вопрос…", show_label=False, scale=5)
            send = gr.Button("Отправить", scale=1)
        with gr.Row():
            brain = gr.Checkbox(label="Мозг (экспериментально)", value=brain_default and brain_ready,
                                interactive=brain_ready)
            preset = gr.Dropdown(choices=[("A: как было", "A"), ("B: подробный рассказ", "B"),
                                          ("C: подробный рассказ + связи из графа", "C")],
                                 value=preset_default if preset_default in ("A", "B", "C") else "A",
                                 label="Режим ответа", scale=2)
            speak = gr.Checkbox(label="Голос (синтетический)", value=voice is not None, interactive=voice is not None)
        audio = gr.Audio(label="Голос" if voice is not None else VOICE_OFF, autoplay=True, interactive=False,
                         type="filepath")
        if ears is not None:
            try:
                mic = gr.Audio(sources=["microphone"], type="filepath", label="Спросить голосом (нажмите, говорите, "
                                                                              "остановите запись)")
            except TypeError:  # gradio 3
                mic = gr.Audio(source="microphone", type="filepath", label="Спросить голосом")
            mic.stop_recording(hear_in, [mic], [box, mic], concurrency_limit=1, concurrency_id="asr").then(
                respond, [box, bot, brain, preset], [bot, box], concurrency_limit=1, concurrency_id="chat").then(
                voice_out, [speak], [audio], concurrency_limit=1, concurrency_id="voice")
        for ev in (box.submit, send.click):
            ev(respond, [box, bot, brain, preset], [bot, box], concurrency_limit=1, concurrency_id="chat").then(
                voice_out, [speak], [audio], concurrency_limit=1, concurrency_id="voice")
        gr.Timer(5).tick(notices, [bot], [bot], concurrency_limit=1, concurrency_id="chat")
    return demo


def read_conversations(path: Path) -> list[list[str]]:
    """Blocks separated by a blank line; each line one user message of that conversation."""
    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
    return [[l.strip() for l in b.splitlines() if l.strip()] for b in blocks if b.strip()]


def selftest(path: Path, model, brain: Brain | None, cfg: dict, tag: str, out: Path,
             variants: list[str] | None = None, start_conv: int = 0, voice: Voice | None = None) -> int:
    """The agent's comparison run: every conversation under each preset, brain on. Without variants: the
    revision 5 read (brain off, then on, today's settings). A line starting with "!long " asks for a full
    monologue: LONG_TOKENS new tokens. Each user message gets the same seed in every variant."""
    if not start_conv:
        out.unlink(missing_ok=True)  # a resumed run (start_conv > 0) appends to what is there
    log = Log(out)
    runs = [(v, PRESETS[v], True) for v in variants] if variants else [("off", None, False), ("on", None, True)]
    for ci, conv in enumerate(read_conversations(path)):
        if ci < start_conv:
            continue
        for name, ps, brain_on in runs:
            chat = Chat(model, brain, log, Session(), cfg, tag)
            for mi, msg in enumerate(conv):
                long = msg.startswith(LONG_MARK)
                msg = msg[len(LONG_MARK):] if long else msg
                if hasattr(model, "seed"):
                    model.seed(1000 * ci + mi)
                last = list(chat.turn(msg, brain_on, ps, LONG_TOKENS if long else None,
                                      {"variant": name, "conv": ci, "msg_i": mi}))[-1]
                print(f"\n### {name} | {msg}\n{last}", flush=True)
                if voice is not None:
                    vc = cfg.get("voice", {})
                    for b in ([1, vc.get("batch", 8)] if ci == 0 and mi == 0 else [vc.get("batch", 8)]):
                        r = voice.speak(chat.history[-1]["content"], vc.get("max_chars", 800), b)
                        if r.get("path"):
                            dst = out.parent / f"voice-{name}-{ci}-{mi}-b{b}.wav"
                            shutil.copyfile(r["path"], dst)
                            r["path"] = str(dst)
                        log.write({"event": "voice", "variant": name, "conv": ci, "msg_i": mi, **r})
                        print(f"VOICE b={b} {json.dumps(r, ensure_ascii=False)}", flush=True)
    print(f"SELFTEST done: {out}")
    return 0


def brain_at_start(flag: str | None, cfg: dict) -> bool:
    return cfg.get("brain_default", False) if flag is None else flag == "on"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="a key of chat_config.json models: 4b, 9b, 9b-long")
    ap.add_argument("--drive", type=Path, default=DRIVE)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-release", action="store_true", help="do not unassign the VM at the end")
    ap.add_argument("--selftest", type=Path, help="no UI: run these conversations with the brain off and on")
    ap.add_argument("--start-conv", type=int, default=0, help="with --selftest: resume from this conversation")
    ap.add_argument("--variants", default="", help="with --selftest: presets to compare, e.g. A,B,C or D")
    ap.add_argument("--voice", choices=["on", "off"], default="on",
                    help="load the voice when chat_config.json has a voice block (off: text only, faster start)")
    ap.add_argument("--mic", choices=["on", "off"], default="on",
                    help="ask by voice: GigaAM speech-to-text on the CPU (off: text box only, faster start)")
    ap.add_argument("--brain", choices=["on", "off"], default=None,
                    help="brain switch state at start (the config's brain_default otherwise); it can be flipped in the chat")
    a = ap.parse_args(argv)
    cfg = json.loads((a.drive / "chat_config.json").read_text(encoding="utf-8"))
    tag = a.model or cfg.get("default_model", "9b")
    m = cfg["models"][tag]
    lim = cfg.get("limits", {})
    WORK.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log = Log(a.drive / "logs" / f"chat-{stamp}.jsonl")
    setup_log = WORK / "setup.log"
    print(f"[1/5] копирую снимок мозга и адаптер {tag} с Диска…", flush=True)
    archive = WORK / cfg["archive_name"]
    for src, dst in ((a.drive / cfg["archive_name"], archive), (a.drive / m["adapter_tar"], WORK / m["adapter_tar"])):
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copyfile(src, dst)
    adir = WORK / f"adapter-{tag}"
    if not adir.exists():
        with tarfile.open(WORK / m["adapter_tar"]) as t:
            t.extractall(adir, filter="data")
    brain_err: list[str | None] = []
    th = threading.Thread(target=lambda: brain_err.append(setup_brain(cfg, archive, setup_log)), daemon=True)
    th.start()
    print("[2/5] ставлю unsloth и gradio (несколько минут)…", flush=True)
    if sh(f'pip install -q "unsloth=={cfg["unsloth_version"]}" gradio', setup_log):
        print(f"pip не справился, подробности в {setup_log}")
        return 1
    vcfg = cfg.get("voice") if a.voice == "on" else None
    voice = Voice(vcfg.get("timeout_s", 240)) if vcfg else None
    vsetup: list = []
    if voice is not None:  # env + checkpoint copy now, in the background; the worker starts after the text model
        vsetup.append(threading.Thread(target=lambda: vsetup.append(setup_voice(a.drive, vcfg, WORK / "tts-setup.log")),
                                       daemon=True))
        vsetup[0].start()
    acfg = {**ASR, **cfg.get("asr", {})}
    ears = Ears(acfg["timeout_s"]) if a.mic == "on" and not a.selftest else None
    if ears is not None:  # CPU only: installs and loads in the background, ready long before the text model

        def start_ears():
            alog = WORK / "asr-setup.log"
            res = setup_asr(a.drive, acfg, alog)
            ears.fail(res[0]) if res[0] else ears.start(res[1])
            if ears.state != "ready" and alog.exists():  # the agent reads it from Drive without a cell
                shutil.copyfile(alog, a.drive / "logs" / f"asr-setup-{stamp}.log")
            print(f"  микрофон: {ears.state} {ears.reason} {ears.info}".rstrip(), flush=True)
        threading.Thread(target=start_ears, daemon=True).start()
    print(f"[3/5] загружаю модель {m['base']} + адаптер…", flush=True)
    model = ColabModel(adir / "adapter", m["load_4bit"], max(p.ctx for p in PRESETS.values()) + LONG_TOKENS,
                       lim.get("new_tokens", 400), lim.get("repetition_penalty", 1.0))
    th.join()
    err = brain_err[0] if brain_err else "установка мозга не завершилась"
    ids = json.loads((a.drive / "ids.json").read_text(encoding="utf-8"))
    wf = a.drive / cfg.get("words_name", "words.json.gz")
    words = json.loads(gzip.decompress(wf.read_bytes()).decode("utf-8")) if wf.exists() else None
    print(f"  его слова из расшифровок: {len(words) if words else 'нет файла, в мозг идут заметки'}"
          + (" роликов" if words else ""), flush=True)
    env = {"HOME": "/root", "PATH": f"{BUN_BIN}:/usr/bin:/bin", "GBRAIN_HOME": str(BRAIN_HOME),
           "GBRAIN_FTS_LANGUAGE": "russian"}
    tf = a.drive / "titles.json"
    titles = json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else {}
    brain = None if err else Brain([str(BUN_BIN / "gbrain")], env, ids, lim.get("brain_s", 20),
                                   search_cmd=cfg.get("brain_cmd", "search"), words=words, titles=titles,
                                   author=cfg.get("author_slug", AUTHOR_SLUG))
    print("[4/5] проверка: один запрос в мозг и один пробный ответ…", flush=True)
    if brain is not None:
        r = brain.lookup(cfg["warmup_query"])
        print(f"  мозг: {r.status}, {r.seconds:.1f} с, страниц {len(r.pages)}")
        if r.status != "ok":
            err, brain = f"мозг не ответил на пробный запрос ({r.status})", None
    if err:
        print(f"  мозг недоступен: {err}; чат работает без него. Журнал установки: {setup_log}")
    warm = "".join(model.stream([{"role": "user", "content": "Привет! Как дела?"}], max_new=24))
    print(f"  модель: {clean(warm)[:60]!r}")
    if voice is not None:
        def start_voice():
            vsetup[0].join()
            res = vsetup[1] if len(vsetup) > 1 else ("установка голоса не завершилась", None)
            if res[0]:
                voice.fail(res[0])
            else:
                voice.start(res[1])
            print(f"  голос: {voice.state} {voice.reason} {voice.info}".rstrip(), flush=True)
            if voice.state != "ready" and (WORK / "tts-setup.log").exists():  # the agent reads it from Drive
                shutil.copyfile(WORK / "tts-setup.log", a.drive / "logs" / f"tts-setup-{stamp}.log")
        vth = threading.Thread(target=start_voice, daemon=True)
        vth.start()
        if a.selftest:
            vth.join()
    if a.selftest:
        vs = [v.strip() for v in a.variants.split(",") if v.strip()]
        name = f"selftest-{tag}" + (f"-{''.join(vs)}" if vs else "")
        rc = selftest(a.selftest, model, brain, cfg, tag, WORK / f"{name}.jsonl", vs or None, a.start_conv,
                      voice if voice is not None and voice.state == "ready" else None)
        shutil.copyfile(WORK / f"{name}.jsonl", a.drive / "logs" / f"{name}-{stamp}.jsonl")
        return rc
    session = Session(lim.get("idle_min", 20) * 60, lim.get("total_min", 60) * 60, lim.get("warn_min", 2) * 60)
    chat = Chat(model, brain, log, session, cfg, tag)
    header = (f"**{tag.upper()}** · проба, обучена на {m.get('pairs', 444)} парах · "
              f"снимок мозга {cfg['snapshot_utc']}" + ("" if brain else " (недоступен)")
              + " · ответы сгенерированы, не слова автора")
    log.write({"event": "start", "model": tag, "base": m["base"], "snapshot": cfg["snapshot_utc"],
               "brain": err or "ok", "load_s": round(time.monotonic() - t_start)})
    demo = build_ui(chat, header, brain_at_start(a.brain, cfg), brain is not None, cfg.get("chat_preset", "A"),
                    voice, vcfg, ears)
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="0.0.0.0", server_port=a.port, share=False, prevent_thread_lock=True, inline=False,
                quiet=True)
    print(f"[5/5] готово за {(time.monotonic() - t_start) / 60:.1f} мин. Чат ниже; "
          f"сессия закончится сама через {lim.get('idle_min', 20)} мин без сообщений "
          f"или {lim.get('total_min', 60)} мин всего.", flush=True)
    from google.colab import output
    if ears is not None:  # Colab's output frame does not pass the microphone on to a frame inside it
        print("Микрофон работает только в отдельной вкладке (браузер спросит разрешение):", flush=True)
        output.serve_kernel_port_as_window(a.port, anchor_text="открыть чат в отдельной вкладке")
    output.serve_kernel_port_as_iframe(a.port, height=760)
    reason = "timer"
    try:
        while True:
            time.sleep(5)
            ev = session.check()
            if ev == "warn":
                with chat.lock:
                    chat.notices.append(f"Через {lim.get('warn_min', 2)} мин без сообщений сессия завершится.")
            elif ev == "end":
                with chat.lock:
                    chat.notices.append("Сессия завершена, машина отключается. Журнал сохранён на Диске.")
                time.sleep(8)
                break
    except KeyboardInterrupt:
        reason = "stopped"
    log.write({"event": "ended", "reason": reason, "minutes": round((time.monotonic() - session.start) / 60, 1)})
    demo.close()
    if reason == "timer" and not a.no_release:
        from google.colab import runtime
        runtime.unassign()
    else:
        print("Чат остановлен. Машина ещё работает: Среда выполнения → Отключиться и удалить среду выполнения.")
    return 0


if __name__ == "__main__":
    rc = main()
    if rc and "ipykernel" not in sys.modules:  # under %run a SystemExit would only print a traceback
        sys.exit(rc)
