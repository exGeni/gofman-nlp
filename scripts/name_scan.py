"""Refuse to commit names of real people from the corpus (the repository is public).

Names: PERSON entities of the triplet extractor (data/triplets/*.json, names and aliases), plus
Natasha NER PER lemmas (proper nouns only) over data/transcripts_asr/*.md seen in at least 2 transcripts. Common words
are filtered by wordfreq (Zipf >= 4.5 in Russian is not a name). The set is cached in
data/names_cache.local.txt (git-ignored) under a key made of the sources' hashes. Words in
data/name_allowlist.local.txt (one per line: the channel's own public name, public figures) pass.

What is scanned: with no file arguments, the staged blobs (the bytes that go into the commit, read with
`git show :<path>`) of every added, copied, modified or renamed file under docs/, tests/, scripts/,
.githooks/, README* and TODOS.md. Every word of 4+ letters is lemmatised (Natasha morphology) and matched
case-insensitively by lemma and surface form. Each hit prints `file:line: word (lemma, source)`.

Fails closed: no name sources -> exit 1 with NAME_SCAN_NO_SOURCES (--allow-empty for CI only); natasha
missing, a git error or an unreadable blob -> exit 1.

Hook: `git config core.hooksPath .githooks` (the committed .githooks/pre-commit runs this scan with the
project's .venv interpreter and then any hook that was in .git/hooks/pre-commit).
Usage: python scripts/name_scan.py [--allow-empty] [files...]
Exit 0 clean, 1 a hit or an error.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "names_cache.local.txt"
ALLOW = DATA / "name_allowlist.local.txt"
WORD = re.compile(r"[А-Яа-яЁёA-Za-z]{4,}")
SCANNED = re.compile(r"^(docs|tests|scripts|\.githooks)/|^README|^TODOS\.md$")
TEXT_SUFFIXES = {".py", ".md", ".txt", ".tsv", ".json", ".jsonl", ".sh", ".toml", ".cfg", ".ini", ".yml", ".yaml", ""}
COMMON_ZIPF = 4.5
MIN_NER_FILES = 2
NAMES_V = "3"  # bump when the name rules change: the cache is rebuilt


class ScanError(Exception):
    pass


class Lemmer:
    def __init__(self):
        from natasha import MorphVocab, NewsEmbedding, NewsMorphTagger, NewsNERTagger, Segmenter
        self.seg, self.vocab = Segmenter(), MorphVocab()
        emb = NewsEmbedding()
        self.morph, self.ner = NewsMorphTagger(emb), NewsNERTagger(emb)

    def doc(self, text: str):
        from natasha import Doc
        d = Doc(text)
        d.segment(self.seg)
        d.tag_morph(self.morph)
        return d

    def lemmas(self, text: str) -> list[tuple[str, str]]:
        """(surface, lemma) for every word of 4+ letters, any case."""
        out = []
        for t in self.doc(text).tokens:
            if WORD.fullmatch(t.text):
                t.lemmatize(self.vocab)
                out.append((t.text, (t.lemma or t.text).lower()))
        return out

    def persons(self, text: str, common=lambda w: False) -> set[str]:
        """PER lemmas; a token whose surface form is a common word (a verb caught in a span) is skipped."""
        d = self.doc(text)
        d.tag_ner(self.ner)
        out = set()
        for s in d.spans:
            if s.type == "PER":
                for t in s.tokens:
                    if WORD.fullmatch(t.text) and t.pos == "PROPN" and not common(t.text.lower()):
                        t.lemmatize(self.vocab)
                        out.add((t.lemma or t.text).lower())
        return out


def sources() -> list[Path]:
    return sorted((DATA / "triplets").glob("*.json")) + sorted((DATA / "transcripts_asr").glob("*.md"))


def sources_key(src: list[Path]) -> str:
    h = hashlib.sha256(NAMES_V.encode())
    for p in src:
        h.update(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def build_names(lem: Lemmer) -> dict[str, str]:
    """lemma -> source ("triplets" or "ner")."""
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        zipf_frequency = lambda w, l: 0.0  # noqa: E731
    out = {}
    for p in sorted((DATA / "triplets").glob("*.json")):
        for e in json.loads(p.read_text(encoding="utf-8")).get("entities", []):
            if e.get("category") == "PERSON":
                for n in [e.get("name", "")] + list(e.get("aliases", [])):
                    for _, l in lem.lemmas(n):
                        out[l] = "triplets"
    seen = Counter()
    for p in sorted((DATA / "transcripts_asr").glob("*.md")):
        body = p.read_text(encoding="utf-8").split("---", 2)[-1]
        seen.update(lem.persons(re.sub(r"^\[\d+:\d{2}:\d{2}\] ", "", body, flags=re.M),
                                common=lambda w: zipf_frequency(w, "ru") >= COMMON_ZIPF))
    for l, n in seen.items():
        if n >= MIN_NER_FILES and l not in out:
            out[l] = "ner"
    return {n: s for n, s in out.items() if len(n) >= 4 and zipf_frequency(n, "ru") < COMMON_ZIPF}


def names(lem: Lemmer) -> dict[str, str]:
    src = sources()
    if not src:
        return {}
    key = sources_key(src)
    if CACHE.exists():
        lines = CACHE.read_text(encoding="utf-8").splitlines()
        if lines and lines[0] == f"# key={key}":
            return dict(l.split("\t", 1) for l in lines[1:] if "\t" in l)
    n = build_names(lem)
    CACHE.write_text(f"# key={key}\n" + "".join(f"{w}\t{s}\n" for w, s in sorted(n.items())), encoding="utf-8")
    return n


def git(*args: str) -> bytes:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    if r.returncode != 0:
        raise ScanError(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()[:200]}")
    return r.stdout


def staged() -> list[tuple[str, bytes]]:
    paths = [p.decode("utf-8") for p in git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR").split(b"\0")
             if p]
    return [(p, git("show", f":{p}")) for p in paths if SCANNED.search(p) and Path(p).suffix in TEXT_SUFFIXES]


def scan(items: list[tuple[str, bytes]], lem: Lemmer, bad: dict[str, str], allow: set[str]) -> list[str]:
    hits = []
    for name, blob in items:
        try:
            text = blob.decode("utf-8")
        except UnicodeDecodeError:
            raise ScanError(f"{name}: not UTF-8 text")
        for i, line in enumerate(text.splitlines(), 1):
            if not WORD.search(line):
                continue
            for surface, lemma in lem.lemmas(line):
                low = surface.lower()
                if (lemma in bad or low in bad) and lemma not in allow and low not in allow:
                    hits.append(f"{name}:{i}: {surface} ({lemma}, {bad.get(lemma) or bad.get(low)})")
    return hits


def main(argv: list[str]) -> int:
    allow_empty = "--allow-empty" in argv
    files = [a for a in argv if a != "--allow-empty"]
    try:
        items = [(f, Path(f).read_bytes()) for f in files] if files else staged()
        if not items:
            return 0
        try:
            lem = Lemmer()
        except ImportError:
            raise ScanError("natasha is not installed: pip install -r requirements.txt")
        bad = names(lem)
        if not bad:
            if allow_empty:
                print("name_scan: no name sources; --allow-empty given (CI only)", file=sys.stderr)
                return 0
            print("NAME_SCAN_NO_SOURCES: no names to check against: data/triplets/*.json and "
                  "data/transcripts_asr/*.md are missing or empty", file=sys.stderr)
            print("fix: sync data/ or run on the machine that holds it", file=sys.stderr)
            return 1
        allow = {l.strip().lower() for l in ALLOW.read_text(encoding="utf-8").splitlines() if l.strip()} \
            if ALLOW.exists() else set()
        hits = scan(items, lem, bad, allow)
    except (ScanError, OSError) as e:
        print(f"NAME_SCAN_ERROR: {e}", file=sys.stderr)
        return 1
    for h in hits:
        print(h)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
