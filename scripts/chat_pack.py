"""Pack the private chat for Colab (plan revision 5): brain snapshot, scans, id map, config. Runs in WSL.

    python3 scripts/chat_pack.py [--archive PATH] [--out exports/chat/pack]

1. Snapshot: `~/gofman/graph/gb backup create` (the corpus wrapper: it refuses any brain but the corpus one).
   When the brain is busy, the newest earlier archive is reused only if its .meta.json says the wrapper made it.
   --archive reuses a named archive under the same rule.
2. Restore into a scratch root with no keys in the environment (`env -i`), export every page.
3. Secret scan: every exported page's text and the archive's bytes, for known key formats. One named exception:
   the `owner_token` of the backup's own writer-lock record (`"protocol":"kernel-v1"`), which is not a
   credential. Any other hit, or any restore/export error, stops the pack. Hits are reported by file or offset
   and pattern name, never by the matched bytes.
4. ids.json: media page slug (without trailing - or _) -> exact video_id from the page's frontmatter; every id
   must be in data/listing.tsv and no two slugs may collide.
5. --out gets: the archive, ids.json, words.json.gz (his transcript lines by video), chat_config.json, adapter-4b.tar, adapter-9b.tar, chat_colab.py.
   Copy that folder to Google Drive "My Drive/gofman-chat/" from Windows (docs/dataset.md, "Поговорить с моделью").
Exit 0 packed, 1 failed, 3 refused (secret hit, busy brain with no usable archive, bad id map).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from chat_colab import AUTHOR_SLUG, frontmatter, norm_slug  # noqa: E402

HOME = Path(os.environ.get("HOME", "/home/dev"))
GB = HOME / "gofman" / "graph" / "gb"
CHAT = HOME / "gofman" / "chat"
GBRAIN_REF = "github:garrytan/gbrain#c7d55c1"
BUN_VERSION = "1.4.5"
UNSLOTH_VERSION = "2026.12.3"
MODELS = {"4b": {"base": "unsloth/Qwen3.5-4B", "load_4bit": False, "run": "4b16-20261204T141816"},
          "9b": {"base": "unsloth/Qwen3.5-9B", "load_4bit": True, "run": "9b4-20261204T143329"},
          # step D (long-form monologues): trained on the agent's Colab run, kept in the WSL chat folder
          "9b-long": {"base": "unsloth/Qwen3.5-9B", "load_4bit": True, "run": "9b4long-20261205T052921",
                      "dir": CHAT / "out-v2-d", "tar": "adapter-9b-long.tar", "summary": "ft_summary.json"}}
# Voice in the chat (voice-in-chat plan, 2026-12-05): run 3, epoch 2 of the fine-tuned Qwen3-TTS, copied once to
# My Drive/gofman-voice/run3 (3.8 GB, never packed). max_chars: how much of an answer is voiced.
VOICE = {"dir": "gofman-voice/run3", "speaker": "author", "max_chars": 800, "batch": 8, "timeout_s": 240}
LIMITS = {"idle_min": 20, "total_min": 60, "warn_min": 2, "brain_s": 20, "block_words": 600, "turns": 6,
          "ctx": 4096, "new_tokens": 400, "repetition_penalty": 1.1}
PATTERNS = {
    "anthropic": rb"sk-ant-[A-Za-z0-9_-]{10,}",
    "openai": rb"sk-[A-Za-z0-9_-]{20,}",
    "voyage": rb"\bpa-[A-Za-z0-9_-]{20,}",
    "aws": rb"AKIA[0-9A-Z]{16}",
    "github": rb"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}",
    "named-secret": rb"(?i)(key|secret|token|password)[\"' :=]+[A-Za-z0-9+/_-]{24,}",
}
LOCK_EXCEPTION = re.compile(rb'"owner_token"\s*:\s*"[^"]*"')


class Refused(Exception):
    pass


def scan(data: bytes) -> list[tuple[int, str]]:
    """(offset, pattern) of every hit except the backup lock record's owner_token."""
    hits = []
    for name, pat in PATTERNS.items():
        for m in re.finditer(pat, data):
            win = data[max(0, m.start() - 600):m.end() + 600]
            lock = LOCK_EXCEPTION.search(data, max(0, m.start() - 20), m.end() + 1)
            if lock and lock.start() <= m.start() < lock.end() and b'"protocol":"kernel-v1"' in win \
                    and b'"subcommand":"backup"' in win:
                continue
            hits.append((m.start(), name))
    return sorted(set(hits))


def scan_pages(export_dir: Path) -> list[tuple[str, str]]:
    out = []
    for p in sorted(export_dir.rglob("*")):
        if p.is_file():
            out += [(p.relative_to(export_dir).as_posix(), name) for _, name in scan(p.read_bytes())]
    return out


def build_ids(media_dir: Path, listing: Path) -> dict[str, str]:
    known = {l.split("\t")[0] for l in listing.read_text(encoding="utf-8").splitlines() if l.strip()}
    ids: dict[str, str] = {}
    for p in sorted(media_dir.rglob("*.md")):
        vid = frontmatter(p.read_text(encoding="utf-8")).get("video_id")
        if not vid:
            continue
        if vid not in known:
            raise Refused(f"{p.name}: video_id not in {listing.name}")
        key = norm_slug("media/youtube/" + p.stem)
        if key in ids and ids[key] != vid:
            raise Refused(f"slug collision: {key}")
        ids[key] = vid
    return ids


LINE_RE = re.compile(r"^\[(\d+):(\d{2}):(\d{2})\] (.+)$", re.M)


def build_words(*dirs: Path) -> dict[str, list[list]]:
    """video_id -> [[second, line], ...] from transcript .md files; the first directory wins for a video
    (original captions before ASR)."""
    out: dict[str, list[list]] = {}
    for d in dirs:
        for f in sorted(d.glob("*.md")):
            fm = frontmatter(f.read_text(encoding="utf-8"))
            vid = fm.get("video_id")
            if vid and vid not in out:
                out[vid] = [[int(h) * 3600 + int(m) * 60 + int(x), t.strip()]
                            for h, m, x, t in LINE_RE.findall(f.read_text(encoding="utf-8"))]
    return out


def build_titles(export: Path) -> dict[str, str]:
    """Full page slug (category/name) -> title, for the chat's graph-edge lines."""
    out = {}
    for f in export.rglob("*.md"):
        t = frontmatter(f.read_text(encoding="utf-8")).get("title")
        if t:
            out[f.relative_to(export).with_suffix("").as_posix()] = t
    return out


def write_words(path: Path) -> int:
    words = build_words(ROOT / "data" / "transcripts", ROOT / "data" / "transcripts_asr")
    path.write_bytes(gzip.compress(json.dumps(words, ensure_ascii=False).encode("utf-8")))
    return len(words)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gbrain_env(home: Path | None = None) -> dict:
    env = {"HOME": str(HOME), "PATH": f"{HOME}/.bun/bin:/usr/bin:/bin", "GBRAIN_FTS_LANGUAGE": "russian"}
    if home:
        env["GBRAIN_HOME"] = str(home)
    return env


def run(cmd: list[str], env: dict | None = None, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)


def snapshot(given: Path | None) -> tuple[Path, dict]:
    """A wrapper-made archive and its meta."""
    if given is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = CHAT / f"brain-{stamp}"
        CHAT.mkdir(parents=True, exist_ok=True)
        r = run([str(GB), "backup", "create", "--output", str(out)])
        if r.returncode == 0 and out.exists():
            ver = run([str(GB), "--version"]).stdout.strip()
            meta = {"made_by": str(GB) + " backup create", "utc": stamp, "gbrain_version": ver,
                    "sha256": sha256(out), "brain_home": "/home/dev/gofman/graph-brain"}
            Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            return out, meta
        print(f"backup create failed (rc {r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}")
        olds = sorted(p for p in CHAT.glob("brain-*") if not p.name.endswith(".json"))
        olds = [p for p in olds if Path(str(p) + ".meta.json").exists()]
        if not olds:
            raise Refused("мозг сейчас пишется, а готового снимка нет: повторите через 10-15 минут")
        given = olds[-1]
        print(f"reusing {given.name}")
    mp = Path(str(given) + ".meta.json")
    if not mp.exists():
        raise Refused(f"{given.name} has no .meta.json from the corpus wrapper: попросите агента пересобрать архив")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    if "graph/gb" not in meta.get("made_by", "") or meta.get("sha256") != sha256(given):
        raise Refused(f"{given.name}: meta does not match (wrapper or sha256)")
    return given, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "exports" / "chat" / "pack")
    ap.add_argument("--default-model", choices=list(MODELS), default="9b-long")
    ap.add_argument("--brain-off", action="store_true", help="brain checkbox off by default (on since the agent's read, 2026-12-04)")
    a = ap.parse_args(argv)
    try:
        arc, meta = snapshot(a.archive)
        scratch, export = CHAT / "scratch-brain", CHAT / "scan-export"
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(export, ignore_errors=True)
        t = time.time()
        r = run(["env", "-i", *[f"{k}={v}" for k, v in gbrain_env().items()], "gbrain", "backup", "restore",
                 str(arc), "--into", str(scratch)])
        if r.returncode:
            raise Refused(f"restore failed: {r.stderr.strip()[-300:]}")
        restore_s = round(time.time() - t)
        r = run(["env", "-i", *[f"{k}={v}" for k, v in gbrain_env(scratch).items()], "gbrain", "export", "--dir",
                 str(export)])
        pages = [p for p in export.rglob("*.md")]
        if r.returncode or not pages:
            raise Refused(f"export failed: {r.stderr.strip()[-300:]}")
        hits = scan_pages(export) + [(f"{arc.name}@{o}", n) for o, n in scan(arc.read_bytes())]
        if hits:
            for where, name in hits[:20]:
                print(f"SECRET? {name} in {where}")
            raise Refused(f"{len(hits)} key-format hits: nothing packed")
        ids = build_ids(export / "media", ROOT / "data" / "listing.tsv")
        persons = [(len(re.findall(r"^- \[\[media/", p.read_text(encoding="utf-8"), re.M)), p)
                   for p in (export / "people").glob("*.md")]
        warm = frontmatter(max(persons)[1].read_text(encoding="utf-8"))["title"] if persons else "автор"
        a.out.mkdir(parents=True, exist_ok=True)
        for old in a.out.glob("brain-*"):
            if old.name != arc.name:
                old.unlink()
        if not (a.out / arc.name).exists() or sha256(a.out / arc.name) != meta["sha256"]:
            shutil.copyfile(arc, a.out / arc.name)
        models = {}
        for tag, m in MODELS.items():
            src = m["dir"] / m["tar"] if "dir" in m else ROOT / "exports" / "trial" / m["run"] / "adapter.tar"
            shutil.copyfile(src, a.out / f"adapter-{tag}.tar")
            s = json.loads((src.parent / m.get("summary", "summary.json")).read_text(encoding="utf-8"))
            models[tag] = {"base": m["base"], "load_4bit": m["load_4bit"], "adapter_tar": f"adapter-{tag}.tar",
                           "run_id": m["run"], "pairs": s.get("pairs")}
        for f in ("chat_colab.py", "tts_worker.py", "asr_worker.py"):
            shutil.copyfile(ROOT / "scripts" / f, a.out / f)
        n_words = write_words(a.out / "words.json.gz")
        titles = build_titles(export)
        (a.out / "titles.json").write_text(json.dumps(titles, ensure_ascii=False), encoding="utf-8")
        (a.out / "ids.json").write_text(json.dumps(ids, ensure_ascii=False, indent=0), encoding="utf-8")
        cats = {d.name: len(list(d.rglob("*.md"))) for d in export.iterdir() if d.is_dir()}
        cfg = {"snapshot_utc": datetime.strptime(meta["utc"], "%Y%m%dT%H%M%SZ").strftime("%Y-%m-%d %H:%M UTC"),
               "archive_name": arc.name, "archive_sha256": meta["sha256"], "gbrain_version": meta["gbrain_version"],
               "gbrain_ref": GBRAIN_REF, "bun_version": BUN_VERSION, "unsloth_version": UNSLOTH_VERSION,
               "brain_identity": {"made_by": meta["made_by"], "brain_home": meta.get("brain_home"), "pages": cats},
               "brain_cmd": "search", "brain_default": not a.brain_off,
               "author_slug": AUTHOR_SLUG, "chat_preset": "C", "warmup_query": warm,
               "latency_s_wsl": {"search": [3.6, 6.4], "get": 2.9, "restore": restore_s},
               "default_model": a.default_model, "models": models, "limits": LIMITS,
               "voice": VOICE}
        (a.out / "chat_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    except Refused as e:
        print(f"CHAT_REFUSED: {e}", file=sys.stderr)
        return 3
    print(f"PACK ok: {a.out} · archive {arc.name} · pages {sum(cats.values())} · ids {len(ids)} · "
          f"restore {restore_s} s · transcripts {n_words} · default {a.default_model}, brain {'off' if a.brain_off else 'on'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
