"""Participant 2: extract entities and relation triplets from transcripts.

Based on docs/handoff.md: section 2.1 item 3 (chunking with overlap),
2.2 (Pydantic schema) and 2.3 (SQLite cache keyed by chunk hash). Section 2.4
(contracting IDENTICAL_TO into one node) is NOT applied: identifications stay
separate edges.

The LLM is Claude Haiku 5.5 through the Anthropic Messages API (official SDK,
`messages.parse` with the Pydantic schema as structured output, thinking off,
low effort). Only validated answers are cached. A failed chunk is retried once,
then logged to data/failed_chunks.jsonl and skipped (the video is marked
partial). Every call, failed ones too, is priced at list price into
data/usage.jsonl; before each video the ledger is summed and the run stops at
--max-usd.

Credentials: the SDK's own resolution (ANTHROPIC_API_KEY, or an `ant auth login`
profile). When none is found on Windows, the key is read from ~/.gbrain/env in
the WSL distro `code`, or a token from `ant` there. The key is never printed.

Usage:
    python src/triplets.py --ids FBGxWFfxKBs,... [--max-usd 12]
Output: data/triplets/<video_id>.json, data/usage.jsonl, data/cache.sqlite,
        data/failed_chunks.jsonl
Exit codes: 0 all done, 2 budget exhausted or API unusable, 3 some chunks failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path

import anthropic
from pydantic import BaseModel, Field, ValidationError
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRANSCRIPTS = DATA / "transcripts"
OUT = DATA / "triplets"
CACHE = DATA / "cache.sqlite"
USAGE = DATA / "usage.jsonl"
FAILED = DATA / "failed_chunks.jsonl"
MODEL = "claude-haiku-5-5"
PRICE_PER_MTOK = {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125}  # list price, prompts <=100K
PROMPT_VERSION = "v2"
MAX_TOKENS = 8000
CHUNK_WORDS = 1100   # ~2000-2500 tokens of Russian text
OVERLAP_WORDS = 100  # ~200 tokens
LINE_RE = re.compile(r"^\[(\d+:\d{2}:\d{2})\] (.*)$")


class EntityCategory(str, Enum):
    PERSON = "PERSON"
    ORGANIZATION = "ORGANIZATION"
    LOCATION = "LOCATION"
    ARCHETYPE_MYTH = "ARCHETYPE_MYTH"
    CONCEPT = "CONCEPT"
    WORK = "WORK"  # films, books, songs the speaker refers to


class RelationType(str, Enum):
    IDENTICAL_TO = "IDENTICAL_TO"
    AFFILIATED_WITH = "AFFILIATED_WITH"
    PERSECUTES = "PERSECUTES"
    RELATIVE_OF = "RELATIVE_OF"
    SYMBOLIZES = "SYMBOLIZES"
    KNOWS = "KNOWS"
    WORKS_AS = "WORKS_AS"
    LOCATED_IN = "LOCATED_IN"
    OTHER = "OTHER"


class Entity(BaseModel):
    name: str = Field(min_length=1)
    category: EntityCategory
    aliases: list[str] = []


class Triplet(BaseModel):
    source: str = Field(min_length=1)
    relation: RelationType
    target: str = Field(min_length=1)
    quote: str = Field(min_length=3)
    ts: str = Field(description="timecode of the line where the quote starts, exactly as in brackets, e.g. 0:05:12")
    note: str = ""


class ExtractionResult(BaseModel):
    entities: list[Entity]
    triplets: list[Triplet]


SYSTEM = """Ты извлекаешь сущности и связи из расшифровки устного монолога на русском языке.
Рассказчик часто отождествляет людей: «X — это на самом деле Y», «он же», «под фамилией», «в другом обличии». Каждое такое отождествление — отдельная связь IDENTICAL_TO между двумя разными именами. Никогда не объединяй их в одну сущность.

Правила:
- Сущности: люди (PERSON), организации (ORGANIZATION), места (LOCATION), мифы/архетипы (ARCHETYPE_MYTH), понятия (CONCEPT), произведения (WORK). Имя пиши так, как оно звучит в тексте, в именительном падеже. Сам рассказчик — «Рассказчик».
- Связи: IDENTICAL_TO, AFFILIATED_WITH (служба, учреждение, организация), PERSECUTES (слежка, давление, провокации), RELATIVE_OF (родство, в т.ч. «так называемый отец»), SYMBOLIZES (символические и этимологические склейки), KNOWS (знакомство, учёба, соседство), WORKS_AS (профессия/должность — target это профессия), LOCATED_IN, OTHER (тогда опиши в note).
- quote — дословная цитата из текста (без метки времени), подтверждающая связь, до 200 символов.
- ts — метка времени строки, где начинается цитата, ровно как в тексте в квадратных скобках, например 0:05:12.
- Не выдумывай. Только то, что сказано в тексте."""


class BudgetExhausted(Exception):
    pass


def load_transcript(path: Path) -> tuple[dict, list[tuple[str, str]]]:
    text = path.read_text(encoding="utf-8")
    _, fm, body = text.split("---", 2)
    meta = {}
    for line in fm.strip().splitlines():
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip().strip('"')
    lines = []
    for line in body.strip().splitlines():
        m = LINE_RE.match(line)
        if m:
            lines.append((m.group(1), m.group(2)))
    return meta, lines


def chunk_lines(lines: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    chunks, cur, words = [], [], 0
    i = 0
    while i < len(lines):
        cur.append(lines[i])
        words += len(lines[i][1].split())
        i += 1
        if words >= CHUNK_WORDS:
            chunks.append(cur)
            back, w = 0, 0
            while back < len(cur) and w < OVERLAP_WORDS:
                back += 1
                w += len(cur[-back][1].split())
            cur = cur[-back:] if back < len(cur) else []
            words = sum(len(t.split()) for _, t in cur)
    if cur and (not chunks or cur != chunks[-1][-len(cur):]):
        chunks.append(cur)
    return chunks


def cache_db() -> sqlite3.Connection:
    con = sqlite3.connect(CACHE)
    con.execute("CREATE TABLE IF NOT EXISTS extraction (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
    return con


def _wsl(cmd: str) -> str:
    try:
        r = subprocess.run(["wsl", "-d", "code", "--exec", "sh", "-c", cmd], capture_output=True, text=True, timeout=60)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def make_client() -> anthropic.Anthropic:
    try:
        client = anthropic.Anthropic()
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return client
    except Exception:
        client = None
    if sys.platform == "win32":
        key = _wsl('[ -f ~/.gbrain/env ] && . ~/.gbrain/env && printf %s "$ANTHROPIC_API_KEY"')
        if key:
            return anthropic.Anthropic(api_key=key)
        token = _wsl("PATH=$PATH:/usr/local/bin command -v ant >/dev/null && ant auth print-credentials --access-token")
        if token:
            return anthropic.Anthropic(auth_token=token)
    else:
        env = Path.home() / ".gbrain" / "env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("ANTHROPIC_API_KEY="):
                    return anthropic.Anthropic(api_key=line.split("=", 1)[1].strip())
    if client is not None:
        return client  # may still resolve an `ant auth login` profile
    raise SystemExit("no Anthropic credential: set ANTHROPIC_API_KEY, run `ant auth login`, or put the key in ~/.gbrain/env (WSL code)")


def price(usage) -> float:
    if usage is None:
        return 0.0
    cr = getattr(usage, "cache_read_input_tokens", 0) or 0
    cw = getattr(usage, "cache_creation_input_tokens", 0) or 0
    return round((usage.input_tokens * PRICE_PER_MTOK["input"] + usage.output_tokens * PRICE_PER_MTOK["output"]
                  + cr * PRICE_PER_MTOK["cache_read"] + cw * PRICE_PER_MTOK["cache_write"]) / 1e6, 6)


def spent() -> float:
    if not USAGE.exists():
        return 0.0
    total = 0.0
    for line in USAGE.read_text(encoding="utf-8").splitlines():
        try:
            total += float(json.loads(line).get("usd") or 0)
        except (ValueError, AttributeError):
            pass
    return total


def log_usage(rec: dict) -> None:
    with USAGE.open("a", encoding="utf-8") as u:
        u.write(json.dumps({"participant": "triplets", "model": MODEL, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}, ensure_ascii=False) + "\n")


def call_llm(client: anthropic.Anthropic, body: str, ctx: dict) -> tuple[ExtractionResult | None, str]:
    """One API call. Returns (result, status) where status is ok | max_tokens | invalid | refusal | error:..."""
    t0 = time.time()
    try:
        resp = client.messages.parse(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM,
            thinking={"type": "disabled"},
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": "Текст:\n" + body}],
            output_format=ExtractionResult,
        )
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError, anthropic.BadRequestError) as e:
        log_usage({**ctx, "status": f"fatal:{type(e).__name__}", "usd": 0})
        raise SystemExit(f"STOP: API unusable ({type(e).__name__}: {str(e)[:200]})")
    except (anthropic.APIError, ValidationError, ValueError) as e:
        log_usage({**ctx, "status": f"error:{type(e).__name__}", "usd": 0, "secs": round(time.time() - t0, 1)})
        return None, f"error:{type(e).__name__}: {str(e)[:200]}"
    usd = price(resp.usage)
    status = "ok"
    if resp.stop_reason == "max_tokens":
        status = "max_tokens"
    elif resp.stop_reason == "refusal":
        status = "refusal"
    elif resp.parsed_output is None:
        status = "invalid"
    log_usage({**ctx, "status": status, "usd": usd, "secs": round(time.time() - t0, 1),
               "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens})
    return (resp.parsed_output if status == "ok" else None), status


def extract(client, con, chunk: list[tuple[str, str]], ctx: dict, depth: int = 0) -> ExtractionResult | None:
    """Cached extraction of one chunk; retry once; split in halves on max_tokens."""
    body = "\n".join(f"[{t}] {s}" for t, s in chunk)
    key = hashlib.sha256(f"{PROMPT_VERSION}|{MODEL}|{body}".encode()).hexdigest()
    row = con.execute("SELECT result FROM extraction WHERE key=?", (key,)).fetchone()
    if row:
        return ExtractionResult.model_validate_json(row[0])
    status = ""
    for attempt in (1, 2):
        res, status = call_llm(client, body, {**ctx, "attempt": attempt, "depth": depth})
        if res is not None:
            con.execute("INSERT OR REPLACE INTO extraction VALUES (?, ?)", (key, res.model_dump_json()))
            con.commit()
            return res
        if status == "max_tokens" and len(chunk) > 4 and depth < 2:
            half = len(chunk) // 2
            a = extract(client, con, chunk[:half], ctx, depth + 1)
            b = extract(client, con, chunk[half:], ctx, depth + 1)
            if a is None or b is None:
                return None
            return ExtractionResult(entities=a.entities + b.entities, triplets=a.triplets + b.triplets)
        if status == "refusal":
            break
        time.sleep(3)
    with FAILED.open("a", encoding="utf-8") as f:
        f.write(json.dumps({**ctx, "depth": depth, "status": status, "first_ts": chunk[0][0], "last_ts": chunk[-1][0]}) + "\n")
    return None


def locate(quote: str, ts: str, lines: list[tuple[str, str]]) -> tuple[str | None, int]:
    """Find the line where `quote` starts; prefer lines near `ts`. Returns (ts, score)."""
    idx = {t: i for i, (t, _) in enumerate(lines)}
    center = idx.get(ts)
    q = quote.strip().lower()[:120]
    best, best_score = None, 0
    rng = range(len(lines)) if center is None else range(max(0, center - 8), min(len(lines), center + 9))
    for i in rng:
        window = " ".join(t for _, t in lines[i:i + 4]).lower()
        s = fuzz.partial_ratio(q, window)
        if s > best_score:
            best, best_score = lines[i][0], s
    if best_score < 80 and center is not None:
        return locate(quote, "__none__", lines)
    return (best if best_score >= 80 else None), int(best_score)


def process_video(path: Path, con: sqlite3.Connection, client) -> dict:
    meta, lines = load_transcript(path)
    vid = meta["video_id"]
    chunks = chunk_lines(lines)
    all_entities, all_triplets, failed = [], [], 0
    for ci, chunk in enumerate(chunks):
        res = extract(client, con, chunk, {"video": vid, "chunk": ci})
        if res is None:
            failed += 1
            print(f"  {vid} chunk {ci + 1}/{len(chunks)} FAILED (logged)", flush=True)
            continue
        print(f"  {vid} chunk {ci + 1}/{len(chunks)} ok entities={len(res.entities)} triplets={len(res.triplets)}", flush=True)
        all_entities += [e.model_dump(mode="json") for e in res.entities]
        for t in res.triplets:
            found, score = locate(t.quote, t.ts, chunk)
            d = t.model_dump(mode="json")
            d.update({"ts_found": found, "ts_score": score, "chunk": ci})
            all_triplets.append(d)
    seen, uniq = set(), []
    for t in all_triplets:  # dedupe triplets coming from chunk overlaps
        k = (t["source"].lower(), t["relation"], t["target"].lower(), t["ts_found"] or t["ts"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(t)
    ents = {}
    for e in all_entities:
        ents.setdefault((e["name"], e["category"]), e)
    result = {"video_id": vid, "date": meta.get("date"), "title": meta.get("title"), "url": meta.get("url"),
              "model": MODEL, "prompt_version": PROMPT_VERSION, "chunks": len(chunks), "failed_chunks": failed,
              "partial": failed > 0, "entities": list(ents.values()), "triplets": uniq}
    (OUT / f"{vid}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def set_dirs(transcripts: Path, out: Path) -> None:
    global TRANSCRIPTS, OUT
    TRANSCRIPTS, OUT = transcripts, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--max-usd", type=float, default=12.0)
    ap.add_argument("--transcripts", type=Path, default=TRANSCRIPTS, help="folder with <date>_<id>.md transcripts")
    ap.add_argument("--out", type=Path, default=OUT, help="folder for <id>.json results")
    args = ap.parse_args()
    set_dirs(args.transcripts, args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    con = cache_db()
    client = make_client()
    ids = [i for i in args.ids.split(",") if i]
    partial = 0
    for n, vid in enumerate(ids, 1):
        s = spent()
        if s >= args.max_usd:
            print(f"STOP: reason=budget_exhausted spent=${s:.4f} cap=${args.max_usd:.2f}", file=sys.stderr)
            print(f"SUMMARY done={n - 1} remaining={len(ids) - n + 1} partial={partial} spent=${s:.4f}")
            return 2
        matches = list(TRANSCRIPTS.glob(f"*_{vid}.md"))
        if not matches:
            print(f"[{n}/{len(ids)}] {vid} no transcript, skipped")
            continue
        try:
            r = process_video(matches[0], con, client)
        except SystemExit as e:
            print(str(e), file=sys.stderr)
            print(f"SUMMARY done={n - 1} remaining={len(ids) - n + 1} partial={partial} spent=${spent():.4f}")
            return 2
        partial += int(r["partial"])
        ok = sum(1 for t in r["triplets"] if t["ts_found"])
        print(f"[{n}/{len(ids)}] {vid} entities={len(r['entities'])} triplets={len(r['triplets'])} with_timecode={ok} failed_chunks={r['failed_chunks']} spent=${spent():.4f}", flush=True)
    print(f"SUMMARY done={len(ids)} remaining=0 partial={partial} spent=${spent():.4f}")
    return 3 if partial else 0


if __name__ == "__main__":
    sys.exit(main())
