"""Write and score questions for answer segments through the DeepSeek API (deepseek-flash,
thinking off, JSON mode). Same output shape as scripts/questions_colab.py, run locally, no GPU.

Input:  exports/dataset/v1/segments.jsonl and build_info.json (scripts/build_dataset.py)
Output, in exports/questions/ (a stable folder: the dataset build never renames or rewrites it):
        questions.jsonl      appended, one line per attempt: {"id", "seg_sha", "prev_sha", "prompt_v",
                             "status", "questions": [{"q", "score"}], "followup", "followup_score"}
                             or, on failure, the same with "error". The latest line per id wins.
        questions_spend.json money spent over all runs (the cap's source of truth)
        questions_run.json   the last run's summary
        questions_errors.log unexpected per-segment exceptions (no request, header or transcript text)
        questions.lock       held by the one paid process (pid, host, runtime, start)

Two calls per segment, as in instruction back-translation (Humpback, Li et al. 2023):
generate 1-3 questions plus a follow-up from the previous segment, then score each question
(and the follow-up) 1-5 in a separate call. Both calls start with the same system prompt and the
segment, so the second hits DeepSeek's prefix cache. The speaker's words are never rewritten.
status: ok, abstained (no suitable question), low (every score <= 3) or malformed (unusable scores,
retried). `--regen-low` gives each low segment one more try with a reworded prompt (REGEN_V).

The questions come from an open-weights model's API, not from Claude: Anthropic's Usage Policy
forbids training models on Claude output.

Money (owner's cap, 2026-12-04): at most CEILING_USD = 4 over all runs together.
- One paid process at a time (questions.lock); a lock left by a dead process on this host and runtime
  is broken only with --break-stale-lock.
- Before every attempt the whole request is reserved at peak price (UTF-8 bytes of the request body
  as input tokens + max_tokens) and the ledger is saved; the reply settles it at its real usage.
  A reservation whose outcome is unknown (timeout, 5xx, killed process, incomplete usage) stays charged;
  only 400/401/403/429 (refused before any work) are released.
- Refuses to start during DeepSeek peak hours (UTC 01-04 and 06-10, Mon-Fri) unless --allow-peak,
  and stops taking new calls when a peak window opens mid-run (checked again right before sending).
- On 402 (balance) or 401/403 every worker stops; unprocessed segments stay missing.

Readiness: a segment is done when its latest valid record has the same text and context hashes and
the current prompt version. Errored or stale segments are retried, at most MAX_ERROR_RUNS times per
(text, context, prompt version).

Key: DEEPSEEK_API_KEY, else the file ~/.deepseek_key (the owner puts it there; never in the repo).
Order: run only after build_dataset.py on the final transcripts and speakers (refuses when
build_info.json's input hashes differ from data/speakers.tsv and data/transcripts_asr/*.md).

Usage: python scripts/questions_api.py --ids-file exports/dataset/v1/trial_ids.txt   # the trial set
       python scripts/questions_api.py --all                # everything left, cap 4 USD total
       python scripts/questions_api.py --all --max-usd 3    # stop at 3 USD total
       python scripts/questions_api.py --regen-low          # one retry of low-scored segments
       python scripts/questions_api.py --estimate --all     # print selection and cost, send nothing
Prints progress and `SUMMARY done= skipped= failed= missing= usd_total= stop=`.
Exit: 0 ok, 2 partial (rerun resumes), 3 refused by a guard (code on stderr), 4 auth/config/balance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import socket
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V1 = ROOT / "exports" / "dataset" / "v1"
QDIR = ROOT / "exports" / "questions"
IN, BUILD_INFO = V1 / "segments.jsonl", V1 / "build_info.json"
OUT, SPEND, RUN = QDIR / "questions.jsonl", QDIR / "questions_spend.json", QDIR / "questions_run.json"
ERRLOG, LOCK = QDIR / "questions_errors.log", QDIR / "questions.lock"
DATA = ROOT / "data"
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"  # = DeepSeek V4.1-Flash, api-docs.deepseek.com pricing page, read 2026-12-04
# list price per 1M tokens, off-peak (peak is double): api-docs.deepseek.com/quick_start/pricing
PRICE = {"hit": 0.003, "miss": 0.15, "out": 0.6}
PEAK_UTC = [(1, 4), (6, 10)]  # Mon-Fri
PEAK_FACTOR = 2.0
PRICE_SOURCE_DATE = "2026-12-04"  # prices and peak window read on this date; re-read if it is old
CEILING_USD = 4.0  # owner's cap over all runs; raising it needs the owner's yes and this line changed
MAX_ERROR_RUNS = 2
GEN_MAX_TOKENS, SCORE_MAX_TOKENS = 400, 60
DEFAULT_SEG_USD = 0.0004  # per segment at peak price, before anything is measured
MIN_SCORE = 4

SYSTEM = (
    "Ты помогаешь собрать обучающие диалоги из устной речи одного человека (расшифровки видео). "
    "Его слова не меняются; ты пишешь только реплики собеседника. Отвечай строго в JSON."
)
GEN = (
    "Представь, что фрагмент выше — ответ в интервью. Напиши от 1 до 3 разных вопросов, на которые "
    "он был бы естественным и полным ответом: например, вопрос о мнении, просьба объяснить, вопрос "
    "«как» или «почему». Вопросы задаёт собеседник, который не знает содержания ответа: до 25 слов, "
    "без имён людей, без пересказа ответа, без оценок. Если фрагмент не похож на ответ ни на какой "
    "вопрос (приветствие, песня, реклама, обрывок), верни пустой список.\n{fu_rule}\n"
    'Формат JSON: {{"questions": ["..."], "followup": "..."}}'
)
REGEN_HINT = ("\nПрошлые вопросы к этому фрагменту подошли плохо. Найди главную мысль фрагмента и спроси "
              "именно о ней, простыми словами, как спросил бы живой собеседник.")
FU_RULE = ("followup — короткая реплика собеседника (до 20 слов), которая после предыдущего фрагмента "
           "естественно подводит к этому; без имён. Предыдущий фрагмент:\n{prev}")
SCORE = (
    "Оцени каждый вопрос: насколько хорошо фрагмент выше отвечает на него, от 1 до 5. "
    "1 — ответ не про это; 2 — касается темы, но не отвечает; 3 — отвечает частично или вопрос "
    "выдаёт содержание ответа; 4 — хороший ответ на естественный вопрос; 5 — ответ полностью и по "
    "существу отвечает, вопрос звучит как живой вопрос собеседника.\nВопросы:\n{qs}\n{fu}"
    'Формат JSON: {{"scores": [числа в том же порядке], "followup_score": число или null}}'
)
FU_SCORE = ("Отдельно оцени той же шкалой реплику собеседника, после которой звучит фрагмент: "
            "«{fu}»\n")
PROMPT_V = hashlib.sha256((SYSTEM + GEN + FU_RULE + SCORE + FU_SCORE).encode()).hexdigest()[:12]
REGEN_V = PROMPT_V + "-r1"
VALID_V = {PROMPT_V, REGEN_V}


class Refused(Exception):
    """A guard refusal: stable code, message, and the fix on the last line."""

    def __init__(self, code: str, msg: str, fix: str, rc: int = 3):
        super().__init__(msg)
        self.code, self.msg, self.fix, self.rc = code, msg, fix, rc


def sha(text: str | None) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def input_digest(data: Path) -> dict:
    """Hashes of the build inputs: speakers.tsv and the transcript set (names and contents)."""
    h = hashlib.sha256()
    for p in sorted((data / "transcripts_asr").glob("*.md")):
        h.update(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return {"speakers_sha256": file_sha(data / "speakers.tsv"), "transcripts_digest": h.hexdigest()}


def key() -> tuple[str, str]:
    """(key, where it came from); the value is never printed."""
    k = os.environ.get("DEEPSEEK_API_KEY") or ""
    if k:
        return k, "DEEPSEEK_API_KEY"
    f = Path.home() / ".deepseek_key"
    if f.exists():
        k = f.read_text(encoding="utf-8").strip()
    if not k:
        raise Refused("QAPI_NO_KEY", "no DeepSeek key found", "set DEEPSEEK_API_KEY or put the key in ~/.deepseek_key", 4)
    return k, str(f)


def is_peak(t: datetime | None = None) -> bool:
    t = t or datetime.now(timezone.utc)
    return t.weekday() < 5 and any(a <= t.hour < b for a, b in PEAK_UTC)


def off_peak_at(t: datetime) -> datetime:
    """When the current peak window ends (t itself when off-peak)."""
    while is_peak(t):
        t = (t + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    return t


def parse_reply(text: str | None) -> dict | None:
    """The JSON object in a model reply, or None (blank, malformed, not an object)."""
    if not text or not text.strip():
        return None
    t = text.strip()
    m = re.search(r"\{.*\}", t, re.S)
    for cand in (t, m.group(0) if m else None):
        if cand:
            try:
                v = json.loads(cand)
                return v if isinstance(v, dict) else None
            except json.JSONDecodeError:
                pass
    return None


def valid_scores(v, n: int) -> list[int] | None:
    """Scores must be a list of n integers 1-5."""
    if not isinstance(v, list) or len(v) != n:
        return None
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, str)) or not re.fullmatch(r"[1-5]", str(x).strip()):
            return None
        out.append(int(str(x).strip()))
    return out


def usage_complete(u: dict | None) -> bool:
    return bool(u) and "completion_tokens" in u and (
        "prompt_cache_miss_tokens" in u or "prompt_tokens" in u)


def cost(usage: dict, factor: float) -> float:
    miss = usage.get("prompt_cache_miss_tokens")
    hit = usage.get("prompt_cache_hit_tokens", 0)
    if miss is None:  # no cache split reported: every prompt token a miss
        miss, hit = usage.get("prompt_tokens", 0), 0
    return factor * (hit * PRICE["hit"] + miss * PRICE["miss"] + usage.get("completion_tokens", 0) * PRICE["out"]) / 1e6


def reserve_cost(body_bytes: int, max_tokens: int) -> float:
    """Upper bound of one request: every byte of the body a cache-miss token, max output, peak price."""
    return PEAK_FACTOR * (body_bytes * PRICE["miss"] + max_tokens * PRICE["out"]) / 1e6


def runtime() -> str:
    if sys.platform == "win32":
        return "win32"
    d = os.environ.get("WSL_DISTRO_NAME")
    return f"wsl:{d}" if d else sys.platform


def pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunLock:
    """One paid process at a time, held from selection to journal close."""

    def __init__(self, path: Path, alive=pid_alive):
        self.path, self.alive, self.held = path, alive, False

    def info(self) -> dict:
        return {"pid": os.getpid(), "host": socket.gethostname(), "runtime": runtime(),
                "start": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    def acquire(self, break_stale: bool = False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(self.info(), f)
                self.held = True
                return
            except FileExistsError:
                try:
                    other = json.loads(self.path.read_text(encoding="utf-8") or "{}")
                except (OSError, json.JSONDecodeError):
                    other = {}
                me = self.info()
                stale = (other.get("host") == me["host"] and other.get("runtime") == me["runtime"]
                         and isinstance(other.get("pid"), int) and not self.alive(other["pid"]))
                desc = (f"pid {other.get('pid')} on {other.get('host')} ({other.get('runtime')}), "
                        f"started {other.get('start')}")
                if stale and break_stale:
                    self.path.unlink(missing_ok=True)
                    continue
                if stale:
                    raise Refused("QAPI_LOCK_STALE", f"a dead run left the lock: {desc}",
                                  "rerun with --break-stale-lock")
                raise Refused("QAPI_LOCKED", f"another paid run holds the lock: {desc}",
                              "wait for it to finish (a lock from another host or runtime is never judged stale)")
        raise Refused("QAPI_LOCKED", "lock could not be taken", "rerun")

    def release(self):
        if self.held:
            self.path.unlink(missing_ok=True)
            self.held = False


class Ledger:
    """Money over all runs, saved after every change. The run lock makes this process its only writer."""

    def __init__(self, path: Path, cap: float):
        self.path, self.cap = path, cap
        self.tlock = threading.Lock()
        self.n = 0
        self.d = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
            "usd_settled": 0.0, "open": {}, "tokens": {"hit": 0, "miss": 0, "out": 0}, "calls": 0}

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=1), encoding="utf-8")
        for i in range(5):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:  # Windows: a reader holds the file for a moment
                time.sleep(0.05 * (i + 1))
        os.replace(tmp, self.path)

    def total(self) -> float:
        with self.tlock:
            return self.d["usd_settled"] + sum(self.d["open"].values())

    def reserve(self, amount: float) -> tuple[str | None, str]:
        """(reservation id, "") or (None, "cap" | "headroom") when it would pass the cap."""
        with self.tlock:
            self.n += 1
            rid = f"{os.getpid()}-{threading.get_ident()}-{self.n}-{time.time_ns()}"
            if self.d["usd_settled"] + sum(self.d["open"].values()) + amount > self.cap:
                return None, ("cap" if self.d["usd_settled"] + amount > self.cap else "headroom")
            self.d["open"][rid] = amount
            self._save()
            return rid, ""

    def release(self, rid: str):
        """The request was never sent or was refused before any work: nothing charged."""
        with self.tlock:
            self.d["open"].pop(rid, None)
            self._save()

    def settle(self, rid: str, usage: dict | None, factor: float):
        """Replace the reservation by the real cost; without complete usage the reservation is charged."""
        with self.tlock:
            amount = self.d["open"].pop(rid, 0.0)
            if usage_complete(usage):
                self.d["usd_settled"] += cost(usage, factor)
                t = self.d["tokens"]
                t["hit"] += usage.get("prompt_cache_hit_tokens", 0)
                t["miss"] += usage.get("prompt_cache_miss_tokens", usage.get("prompt_tokens", 0))
                t["out"] += usage.get("completion_tokens", 0)
            else:
                self.d["usd_settled"] += amount
            self.d["calls"] += 1
            self._save()

    def charge_open(self):
        """Reservations left by dead runs stay charged. Call only while holding the run lock."""
        with self.tlock:
            if self.d["open"]:
                self.d["usd_settled"] += sum(self.d["open"].values())
                self.d["open"] = {}
                self._save()


class Stop:
    """Shared stop flag for all workers, with the first reason."""

    def __init__(self):
        self.ev, self.reason = threading.Event(), ""

    def set(self, reason: str):
        if not self.ev.is_set():
            self.reason = reason
            self.ev.set()

    def __bool__(self):
        return self.ev.is_set()


class Limiter:
    """Concurrency that halves on a run of 429s; at 1 and still throttled the run stops."""

    def __init__(self, n: int, stop: Stop):
        self.limit, self.active, self.c, self.stop = n, 0, threading.Condition(), stop
        self.throttled = 0

    def __enter__(self):
        with self.c:
            while self.active >= self.limit and not self.stop:
                self.c.wait(0.5)
            self.active += 1

    def __exit__(self, *a):
        with self.c:
            self.active -= 1
            self.c.notify_all()

    def on_429(self):
        with self.c:
            self.throttled += 1
            if self.throttled >= 10:
                self.throttled = 0
                if self.limit == 1:
                    self.stop.set("rate_limited")
                self.limit = max(1, self.limit // 2)

    def on_ok(self):
        with self.c:
            self.throttled = 0


def http_post(k: str, data: bytes, timeout: int = 180) -> dict:
    req = urllib.request.Request(URL, data, {"Authorization": f"Bearer {k}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


RELEASED_CODES = {400, 401, 403, 429}  # refused before any work: nothing billed


class Client:
    def __init__(self, k: str, ledger: Ledger, stop: Stop, limiter: Limiter, allow_peak: bool,
                 post=http_post, clock=None, sleep=time.sleep):
        self.k, self.ledger, self.stop, self.lim = k, ledger, stop, limiter
        self.allow_peak, self.post, self.sleep = allow_peak, post, sleep
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.tl = threading.local()

    @property
    def last_reason(self) -> str:
        return getattr(self.tl, "reason", "")

    def _peak_blocked(self) -> bool:
        if is_peak(self.clock()) and not self.allow_peak:
            self.stop.set("peak_window")
            return True
        return False

    def call(self, seg: str, task: str, max_tokens: int) -> dict | None:
        self.tl.reason = ""
        body = {"model": MODEL, "thinking": {"type": "disabled"}, "response_format": {"type": "json_object"},
                "max_tokens": max_tokens, "temperature": 0.7,
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": f"Фрагмент:\n{seg}\n\n{task}"}]}
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        for attempt in range(4):
            if self.stop or self._peak_blocked():
                self.tl.reason = "stopped"
                return None
            rid, why = self.ledger.reserve(reserve_cost(len(data), max_tokens))
            if rid is None:
                self.stop.set(why)
                self.tl.reason = "stopped"
                return None
            retry_after = None
            try:
                with self.lim:
                    if self.stop or self._peak_blocked():  # re-check right before sending
                        self.ledger.release(rid)
                        rid = None
                        self.tl.reason = "stopped"
                        return None
                    peak_at_send = is_peak(self.clock())
                    res = self.post(self.k, data)
                usage = res.get("usage") if isinstance(res, dict) else None
                factor = PEAK_FACTOR if (peak_at_send or is_peak(self.clock())) else 1.0
                self.ledger.settle(rid, usage, factor)
                rid = None
                self.lim.on_ok()
                out = parse_reply(res["choices"][0]["message"]["content"])
                if out is not None:
                    return out
                self.tl.reason = "no_valid_json"
            except urllib.error.HTTPError as e:
                if e.code in RELEASED_CODES:
                    self.ledger.release(rid)
                    rid = None
                self.tl.reason = f"http_{e.code}"
                if e.code == 402:
                    self.stop.set("balance")
                    return None
                if e.code in (401, 403):
                    self.stop.set(f"auth_{e.code}")
                    return None
                if e.code == 400:
                    return None
                if e.code == 429:
                    self.lim.on_429()
                    ra = e.headers.get("Retry-After") if e.headers else None
                    retry_after = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
            except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, TypeError, ValueError) as e:
                self.tl.reason = f"transport_{type(e).__name__}"  # outcome unknown: stays charged
            finally:
                if rid is not None:
                    self.ledger.settle(rid, None, PEAK_FACTOR)
            self.sleep(retry_after if retry_after is not None else (2 ** attempt) * (0.5 + random.random()))
        return None


def status_of(r: dict) -> str:
    """ok, abstained, low or malformed (older records carry no status field)."""
    if r.get("status"):
        return r["status"]
    if r.get("error") == "bad_scores":
        return "malformed"
    qs = r.get("questions") or []
    if not qs and not r.get("followup"):
        return "abstained"
    if qs and all((q.get("score") or 0) < MIN_SCORE for q in qs):
        return "low"
    return "ok"


def one(cl: Client, s: dict, prev: str | None, prompt_v: str = PROMPT_V) -> dict:
    rec = {"id": s["id"], "seg_sha": sha(s["text"]), "prev_sha": sha(prev), "prompt_v": prompt_v,
           "status": "", "questions": [], "followup": "", "followup_score": None}
    stage = "generate"
    try:
        gen = GEN + (REGEN_HINT if prompt_v == REGEN_V else "")
        g = cl.call(s["text"], gen.format(fu_rule=FU_RULE.format(prev=prev[-1500:]) if prev else
                                          "followup оставь пустым."), GEN_MAX_TOKENS)
        if not isinstance(g, dict):
            return {**rec, "status": "", "error": "stopped" if cl.stop else (cl.last_reason or "no_valid_json")}
        raw_qs = g.get("questions", [])
        qs = [q.strip() for q in (raw_qs if isinstance(raw_qs, list) else [])
              if isinstance(q, str) and q.strip().endswith("?") and len(q.split()) <= 35][:3]
        fu = g.get("followup", "")
        rec["followup"] = fu.strip() if prev and isinstance(fu, str) and 0 < len(fu.split()) <= 30 else ""
        if not qs and not rec["followup"]:
            return {**rec, "status": "abstained"}
        stage = "score"
        sc = cl.call(s["text"], SCORE.format(qs="\n".join(f"{i + 1}. {q}" for i, q in enumerate(qs)) or "(нет)",
                                             fu=FU_SCORE.format(fu=rec["followup"]) if rec["followup"] else ""),
                     SCORE_MAX_TOKENS)
        scores = valid_scores(sc.get("scores") if isinstance(sc, dict) else None, len(qs))
        if scores is None:
            return {**rec, "status": "malformed", "questions": [{"q": q, "score": 0} for q in qs],
                    "error": "stopped" if cl.stop else (cl.last_reason or "bad_scores")}
        rec["questions"] = [{"q": q, "score": x} for q, x in zip(qs, scores)]
        if rec["followup"]:
            fs = valid_scores([sc.get("followup_score")], 1)
            rec["followup_score"] = fs[0] if fs else None
        rec["status"] = status_of({**rec, "status": ""})
        return rec
    except Exception as e:
        e.stage = stage
        raise


def repair_journal(path: Path) -> int:
    """Cut a torn tail (killed run) back to the last complete JSON line; the tail is kept aside.
    Returns the number of bytes cut. Call only while holding the run lock."""
    if not path.exists():
        return 0
    b = path.read_bytes()
    keep = b.rfind(b"\n") + 1  # bytes after the last newline are a torn line
    while keep > 0:
        start = b.rfind(b"\n", 0, keep - 1) + 1
        line = b[start:keep - 1].strip()
        try:
            if line:
                json.loads(line.decode("utf-8"))
            break
        except (UnicodeDecodeError, json.JSONDecodeError):
            keep = start
    if keep == len(b):
        return 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    path.with_name(f"{path.name}.torn-{stamp}").write_bytes(b[keep:])
    with path.open("r+b") as f:
        f.truncate(keep)
    return len(b) - keep


def read_records(path: Path) -> list[dict]:
    """All records; a broken line is skipped with a warning (bytes are decoded leniently)."""
    if not path.exists():
        return []
    out = []
    for i, line in enumerate(path.read_bytes().split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line.decode("utf-8", errors="replace")))
        except json.JSONDecodeError:
            print(f"WARN {path.name}:{i} unreadable line skipped", file=sys.stderr)
    return out


def _ident(s: dict, prev: dict) -> tuple[str, str]:
    return sha(s["text"]), sha(prev.get(s["id"]))


def readiness(segs: list[dict], prev: dict, records: list[dict]) -> tuple[list[dict], set, set]:
    """(segments to run, ids done, ids given up after MAX_ERROR_RUNS errors on this identity).
    The latest valid record wins; a later failed regeneration does not undo a valid record."""
    latest_ok, errors = {}, {}
    for r in records:
        if "error" not in r:
            latest_ok[r["id"]] = r
        elif r.get("error") != "stopped":
            k = (r["id"], r.get("seg_sha"), r.get("prev_sha"), r.get("prompt_v"))
            errors[k] = errors.get(k, 0) + 1
    todo, done, failed = [], set(), set()
    for s in segs:
        h, ph = _ident(s, prev)
        r = latest_ok.get(s["id"])
        if r and r.get("seg_sha") == h and r.get("prev_sha") == ph and r.get("prompt_v") in VALID_V:
            done.add(s["id"])
        elif errors.get((s["id"], h, ph, PROMPT_V), 0) >= MAX_ERROR_RUNS:
            failed.add(s["id"])
        else:
            todo.append(s)
    return todo, done, failed


def regen_candidates(segs: list[dict], prev: dict, records: list[dict]) -> list[dict]:
    """Done segments whose latest valid record is low and that have had no regeneration attempt
    beyond MAX_ERROR_RUNS errors or one valid regeneration."""
    latest_ok, regen_tries = {}, {}
    for r in records:
        if "error" not in r:
            latest_ok[r["id"]] = r
        if r.get("prompt_v") == REGEN_V and r.get("error") != "stopped":
            k = (r["id"], r.get("seg_sha"), r.get("prev_sha"))
            regen_tries[k] = regen_tries.get(k, 0) + (MAX_ERROR_RUNS if "error" not in r else 1)
    out = []
    for s in segs:
        h, ph = _ident(s, prev)
        r = latest_ok.get(s["id"])
        if (r and r.get("seg_sha") == h and r.get("prev_sha") == ph and r.get("prompt_v") == PROMPT_V
                and status_of(r) == "low" and regen_tries.get((s["id"], h, ph), 0) < MAX_ERROR_RUNS):
            out.append(s)
    return out


def prev_map(segs: list[dict]) -> dict:
    return {s1["id"]: s0["text"] for s0, s1 in zip(segs, segs[1:])
            if s0["video_id"] == s1["video_id"] and s1["seq"] == s0["seq"] + 1}


def stale_inputs(data: Path = None, info_path: Path = None, seg_path: Path = None) -> list[str]:
    data, info_path, seg_path = data or DATA, info_path or BUILD_INFO, seg_path or IN
    if not seg_path.exists() or not info_path.exists():
        return [f"{seg_path.name} or {info_path.name} missing"]
    info = json.loads(info_path.read_text(encoding="utf-8")).get("inputs", {})
    now = input_digest(data)
    return [f"{k} changed since the build" for k in sorted(now) if info.get(k) != now[k]]


def per_segment_usd(ledger: Ledger, records: list[dict]) -> tuple[float, bool]:
    """(measured spend per attempted segment, measured?) from the ledger and the journal."""
    n = len({r["id"] for r in records if r.get("error") != "stopped"})
    if n and ledger.d["usd_settled"] > 0:
        return ledger.d["usd_settled"] / n, True
    return DEFAULT_SEG_USD, False


def log_error(path: Path, seg_id: str, e: BaseException, lock: threading.Lock):
    """Compact trace: segment id, stage, exception type and code frames; never request or text."""
    frames = "".join(f"  {Path(f.filename).name}:{f.lineno} in {f.name}\n"
                     for f in traceback.extract_tb(e.__traceback__, limit=6))  # no source text, no message
    retry = "yes" if not isinstance(e, (KeyError, TypeError, AttributeError)) else "no"
    with lock, path.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} id={seg_id} "
                f"stage={getattr(e, 'stage', '?')} retryable={retry} {type(e).__name__}\n{frames}\n")


def refuse(e: Refused) -> int:
    print(f"{e.code}: {e.msg}", file=sys.stderr)
    print(f"fix: {e.fix}", file=sys.stderr)
    return e.rc


def main(argv=None, post=http_post, clock=None) -> int:
    ap = argparse.ArgumentParser()
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--ids-file", type=Path, help="only these segment ids (e.g. trial_ids.txt)")
    sel.add_argument("--all", action="store_true", help="every segment not done yet")
    sel.add_argument("--regen-low", action="store_true", help="one more try for low-scored segments")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-usd", type=float, default=CEILING_USD, help="total over all runs, at most 4")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--allow-peak", action="store_true", help="run during DeepSeek peak hours (double price)")
    ap.add_argument("--break-stale-lock", action="store_true", help="take a lock left by a dead run")
    ap.add_argument("--estimate", action="store_true", help="print the selection and its cost; send nothing")
    a = ap.parse_args(argv)
    clock = clock or (lambda: datetime.now(timezone.utc))
    lock = RunLock(LOCK)
    try:
        if not (a.ids_file or a.all or a.regen_low):
            raise Refused("QAPI_NO_SELECTION", "a paid run needs an explicit selection",
                          "pass --ids-file <file>, --all or --regen-low")
        if not (math.isfinite(a.max_usd) and 0 < a.max_usd <= CEILING_USD):
            raise Refused("QAPI_CAP_ABOVE_CEILING", f"--max-usd {a.max_usd} must be > 0 and at most {CEILING_USD}",
                          f"pass --max-usd between 0 and {CEILING_USD} (raising the ceiling needs the owner's yes)")
        now = clock()
        if is_peak(now) and not a.allow_peak and not a.estimate:
            raise Refused("QAPI_PEAK", "DeepSeek peak hours (UTC 01-04, 06-10 Mon-Fri, double price)",
                          f"rerun after {off_peak_at(now).strftime('%Y-%m-%d %H:%M')} UTC, or pass --allow-peak")
        problems = stale_inputs()
        if problems:
            raise Refused("QAPI_STALE_INPUTS", "; ".join(problems), "python scripts/build_dataset.py")
        if not a.estimate:
            lock.acquire(a.break_stale_lock)
            cut = repair_journal(OUT)
            if cut:
                print(f"WARN journal tail of {cut} bytes cut and kept aside (killed run)", file=sys.stderr)
        segs = [json.loads(l) for l in IN.read_text(encoding="utf-8").splitlines() if l.strip()]
        prev = prev_map(segs)
        records = read_records(OUT)
        todo, done, failed = readiness(segs, prev, records)
        prompt_v = PROMPT_V
        if a.regen_low:
            todo, prompt_v = regen_candidates(segs, prev, records), REGEN_V
        elif a.ids_file:
            want = a.ids_file.read_text(encoding="utf-8").split()
            known = {s["id"] for s in segs}
            unknown = [i for i in want if i not in known]
            if unknown:
                print(f"WARN {len(unknown)} ids not in segments.jsonl (first: {unknown[:3]})", file=sys.stderr)
            wanted = set(want)
            print(f"selected={len(wanted & known)} already_done={len(wanted & done)} "
                  f"given_up={len(wanted & failed)} unknown={len(unknown)}")
            todo = [s for s in todo if s["id"] in wanted]
        if a.limit:
            todo = todo[:a.limit]
        ledger = Ledger(SPEND, a.max_usd)
        per_seg, measured = per_segment_usd(ledger, records)
        remaining = len(readiness(segs, prev, records)[0])
        print(f"todo={len(todo)} remaining_all={remaining} done={len(done)} given_up={len(failed)} "
              f"est_usd_todo={len(todo) * per_seg:.3f} est_usd_remaining={remaining * per_seg:.3f} "
              f"({'measured' if measured else 'assumed'} {per_seg:.5f}/segment) "
              f"usd_total={ledger.total():.3f} cap={a.max_usd} ceiling={CEILING_USD}", flush=True)
        if not todo:
            raise Refused("QAPI_NOTHING_SELECTED", "nothing to do in this selection",
                          "check the ids file, or everything selected is already done")
        if a.estimate:
            return 0
        k, key_source = key()
    except Refused as e:
        lock.release()
        return refuse(e)

    stop = Stop()
    ledger.charge_open()  # the run lock is held: every open reservation belongs to a dead run
    cl = Client(k, ledger, stop, Limiter(a.workers, stop), a.allow_peak, post=post, clock=clock)
    n_ok = n_fail = 0
    wlock, elock = threading.Lock(), threading.Lock()
    t0 = datetime.now(timezone.utc).isoformat()
    try:
        with OUT.open("a", encoding="utf-8") as out, ThreadPoolExecutor(a.workers) as pool:
            def job(s):
                nonlocal n_ok, n_fail
                if stop:
                    return
                try:
                    r = one(cl, s, prev.get(s["id"]), prompt_v)
                except Exception as e:  # one segment must not take the batch down
                    log_error(ERRLOG, s["id"], e, elock)
                    r = {"id": s["id"], "seg_sha": sha(s["text"]), "prev_sha": sha(prev.get(s["id"])),
                         "prompt_v": prompt_v, "status": "", "questions": [], "followup": "",
                         "error": f"exception:{type(e).__name__}"}
                if r.get("error") == "stopped":
                    return  # not attempted to the end: stays missing, retried next run
                with wlock:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                    out.flush()
                    n_fail += "error" in r
                    n_ok += "error" not in r
                    if (n_ok + n_fail) % 200 == 0:
                        print(f"{n_ok + n_fail}/{len(todo)} failed={n_fail} usd_total={ledger.total():.3f}",
                              flush=True)
            list(pool.map(job, todo))
    finally:
        missing = len(todo) - n_ok - n_fail
        summary = {"model": MODEL, "prompt_v": prompt_v, "started": t0,
                   "finished": datetime.now(timezone.utc).isoformat(), "done": n_ok, "failed": n_fail,
                   "missing": missing, "given_up": len(failed), "usd_total": round(ledger.total(), 4),
                   "stop": stop.reason or "none"}
        RUN.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        lock.release()
        errs = f" errors_log={ERRLOG.relative_to(ROOT)}" if ERRLOG.exists() else ""
        print(f"SUMMARY done={n_ok} skipped={len(done)} failed={n_fail} missing={missing} "
              f"usd_total={ledger.total():.3f} stop={stop.reason or 'none'}{errs}")
    if stop.reason.startswith("auth_") or stop.reason == "balance":
        print(f"QAPI_AUTH: DeepSeek refused the key from {key_source} ({stop.reason})", file=sys.stderr)
        print("fix: check the key and the balance at platform.deepseek.com, then rerun (done segments are skipped)",
              file=sys.stderr)
        return 4
    return 2 if n_fail or missing or stop else 0


if __name__ == "__main__":
    sys.exit(main())
