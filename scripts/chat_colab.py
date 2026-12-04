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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

DRIVE = Path("/content/drive/MyDrive/gofman-chat")
WORK = Path("/content/gofman-chat")
BRAIN_HOME = Path("/content/brain")
BUN_BIN = Path("/root/.bun/bin")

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


# ---------- the block for the prompt ----------

def block_entries(pages: list[Page], max_words: int = 600) -> list[tuple[str, str]]:
    """(page slug, line) pairs, at most max_words in all; the title line counts too."""
    out: list[tuple[str, str]] = []
    words = len(BLOCK_INTRO.split())
    for p in pages:
        lines = [f"- «{m.quote}» (запись {media_date(m.media)}, {m.ts})" if m.quote else
                 f"- заметка: {m.text} (запись {media_date(m.media)}, {m.ts})" for m in p.moments if m.text]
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
                 new_tokens: int = 400, turns: int = 6):
    """Messages for this turn and the block entries that went in. Drops the oldest turns first, then block lines
    from the end; the current message always stays."""
    hist = list(history[-2 * turns:])
    ents = list(entries)

    def build():
        sys_msg = [{"role": "system", "content": render_block(ents)}] if ents else []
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
                 n_pages: int = 2, search_cmd: str = "search", clock=time.monotonic, words: dict | None = None):
        self.cmd, self.env, self.ids, self.words = cmd, env, ids, words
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

    def lookup(self, query: str) -> Recall:
        t0 = self.clock()

        def left() -> float:
            return self.budget_s - (self.clock() - t0)
        ok, out, err = self._run([self.search_cmd, query], left())
        if not ok:
            return Recall("fail", seconds=self.clock() - t0, log=err[-500:])
        slugs = parse_hits(out)
        if not slugs:
            return Recall("empty", seconds=self.clock() - t0)
        pick = [s for s in slugs if not s.startswith("media/")][:self.n_pages] or slugs[:1]
        with ThreadPoolExecutor(len(pick)) as ex:
            got = list(ex.map(lambda s: (s, self._run(["get", s], left())), pick))
        pages, logs = [], []
        for s, (ok, out, err) in got:
            if ok:
                p = parse_page(s, strip_notices(out), self.ids, words=self.words)
                if p.moments and (p.summary or any(m.text for m in p.moments)):
                    pages.append(p)
            else:
                logs.append(err[-300:])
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


# ---------- one chat turn (UI-free, tested with fakes) ----------

class Chat:
    """model needs .count(messages) -> int and .stream(messages) -> iterator of text pieces."""

    def __init__(self, model, brain: Brain | None, log: Log, session: Session, cfg: dict, model_tag: str):
        self.model, self.brain, self.log, self.session, self.cfg, self.tag = model, brain, log, session, cfg, model_tag
        self.history: list[dict] = []  # user/assistant only; never the block, never notes
        self.notices: list[str] = []
        self.lock = threading.Lock()

    def turn(self, user: str, brain_on: bool):
        """Yields the assistant text to show so far; the last yield carries the note."""
        self.session.touch()
        lim = self.cfg.get("limits", {})
        prev = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), None)
        recall, entries, q = None, [], query_for(prev, user)
        if brain_on and self.brain is not None:
            yield STATUS_BRAIN
            recall = self.brain.lookup(q)
            if recall.status == "ok":
                entries = block_entries(recall.pages, lim.get("block_words", 600))
        yield STATUS_WRITE
        msgs, used_entries = fit_messages(self.history, user, entries, self.model.count,
                                          lim.get("ctx", 4096), lim.get("new_tokens", 400), lim.get("turns", 6))
        used = pages_in(used_entries)
        text, err = "", None
        t0 = time.monotonic()
        try:
            for piece in self.model.stream(msgs):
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
                        "user": user, "answer": answer, "error": err, "gen_s": round(time.monotonic() - t0, 1)})
        self.session.touch()
        yield shown.strip()


# ---------- Colab side (not run by tests) ----------

def sh(cmd: str, log: Path | None = None) -> int:
    with (log.open("a") if log else open(os.devnull, "w")) as f:
        return subprocess.run(["bash", "-lc", cmd], stdout=f, stderr=subprocess.STDOUT).returncode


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
    shutil.rmtree(BRAIN_HOME, ignore_errors=True)
    if sh(f'env -i HOME=/root PATH={path} GBRAIN_FTS_LANGUAGE=russian gbrain backup restore "{archive}" '
          f'--into "{BRAIN_HOME}"', log):
        return "снимок мозга не восстановился"
    return None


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
        th = threading.Thread(target=run, daemon=True)
        th.start()
        for piece in streamer:
            yield piece
        th.join(5)
        if err:
            raise err[0]


def build_ui(chat: Chat, header: str, brain_default: bool, brain_ready: bool):
    import gradio as gr
    try:
        bot = gr.Chatbot(type="messages", height=520, show_label=False)
    except TypeError:
        bot = gr.Chatbot(height=520, show_label=False)
    skip = getattr(gr, "skip", None)

    def respond(msg, hist, brain_on):
        msg = (msg or "").strip()
        if not msg or chat.session.ended:
            yield hist, ""
            return
        hist = list(hist or []) + [{"role": "user", "content": msg}, {"role": "assistant", "content": ""}]
        for shown in chat.turn(msg, bool(brain_on) and brain_ready):
            hist[-1] = {"role": "assistant", "content": shown}
            yield hist, ""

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
        brain = gr.Checkbox(label="Мозг (экспериментально)", value=brain_default and brain_ready,
                            interactive=brain_ready)
        for ev in (box.submit, send.click):
            ev(respond, [box, bot, brain], [bot, box], concurrency_limit=1, concurrency_id="chat")
        gr.Timer(5).tick(notices, [bot], [bot], concurrency_limit=1, concurrency_id="chat")
    return demo


def read_conversations(path: Path) -> list[list[str]]:
    """Blocks separated by a blank line; each line one user message of that conversation."""
    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
    return [[l.strip() for l in b.splitlines() if l.strip()] for b in blocks if b.strip()]


def selftest(path: Path, model, brain: Brain | None, cfg: dict, tag: str, out: Path) -> int:
    """The agent's read before the owner's first session: every conversation with the brain off, then on."""
    out.unlink(missing_ok=True)
    log = Log(out)
    for conv in read_conversations(path):
        for brain_on in (False, True):
            chat = Chat(model, brain, log, Session(), cfg, tag)
            for msg in conv:
                last = list(chat.turn(msg, brain_on))[-1]
                print(f"\n### brain={'on' if brain_on else 'off'} | {msg}\n{last}", flush=True)
    print(f"SELFTEST done: {out}")
    return 0


def brain_at_start(flag: str | None, cfg: dict) -> bool:
    return cfg.get("brain_default", False) if flag is None else flag == "on"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["4b", "9b"], default=None)
    ap.add_argument("--drive", type=Path, default=DRIVE)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-release", action="store_true", help="do not unassign the VM at the end")
    ap.add_argument("--selftest", type=Path, help="no UI: run these conversations with the brain off and on")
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
    print(f"[3/5] загружаю модель {m['base']} + адаптер…", flush=True)
    model = ColabModel(adir / "adapter", m["load_4bit"], lim.get("ctx", 4096), lim.get("new_tokens", 400),
                       lim.get("repetition_penalty", 1.0))
    th.join()
    err = brain_err[0] if brain_err else "установка мозга не завершилась"
    ids = json.loads((a.drive / "ids.json").read_text(encoding="utf-8"))
    wf = a.drive / cfg.get("words_name", "words.json.gz")
    words = json.loads(gzip.decompress(wf.read_bytes()).decode("utf-8")) if wf.exists() else None
    print(f"  его слова из расшифровок: {len(words) if words else 'нет файла, в мозг идут заметки'}"
          + (" роликов" if words else ""), flush=True)
    env = {"HOME": "/root", "PATH": f"{BUN_BIN}:/usr/bin:/bin", "GBRAIN_HOME": str(BRAIN_HOME),
           "GBRAIN_FTS_LANGUAGE": "russian"}
    brain = None if err else Brain([str(BUN_BIN / "gbrain")], env, ids, lim.get("brain_s", 20),
                                   search_cmd=cfg.get("brain_cmd", "search"), words=words)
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
    if a.selftest:
        return selftest(a.selftest, model, brain, cfg, tag, WORK / f"selftest-{tag}.jsonl")
    session = Session(lim.get("idle_min", 20) * 60, lim.get("total_min", 60) * 60, lim.get("warn_min", 2) * 60)
    chat = Chat(model, brain, log, session, cfg, tag)
    header = (f"**{'9B' if tag == '9b' else '4B'}** · проба, обучена на {m.get('pairs', 444)} парах · "
              f"снимок мозга {cfg['snapshot_utc']}" + ("" if brain else " (недоступен)")
              + " · ответы сгенерированы, не слова автора")
    log.write({"event": "start", "model": tag, "base": m["base"], "snapshot": cfg["snapshot_utc"],
               "brain": err or "ok", "load_s": round(time.monotonic() - t_start)})
    demo = build_ui(chat, header, brain_at_start(a.brain, cfg), brain is not None)
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="0.0.0.0", server_port=a.port, share=False, prevent_thread_lock=True, inline=False,
                quiet=True)
    print(f"[5/5] готово за {(time.monotonic() - t_start) / 60:.1f} мин. Чат ниже; "
          f"сессия закончится сама через {lim.get('idle_min', 20)} мин без сообщений "
          f"или {lim.get('total_min', 60)} мин всего.", flush=True)
    from google.colab import output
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
