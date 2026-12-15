"""Synthetic fixtures only: no real transcript text, no real video metadata."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

SYL = ["ба", "ло", "ки", "ру", "мен", "то", "сва", "ди", "по", "ня", "гре", "лу", "фа", "жо", "ще"]


def fake_words(rnd: random.Random, n: int) -> list[str]:
    return ["".join(rnd.choice(SYL) for _ in range(rnd.randint(2, 3))) for _ in range(n)]


def fake_lines(seed: int, n_lines: int, words_per_line: int = 12) -> list[str]:
    rnd = random.Random(seed)
    return [" ".join(fake_words(rnd, words_per_line)).capitalize() + "." for _ in range(n_lines)]


def write_video(src: Path, vid: str, date: str, lines: list[str], step_s: int = 5, bounds: bool = True,
                language: str = "ru", extra: str = "") -> Path:
    stem = f"{date.replace('-', '')}_{vid}"
    body = "\n".join(f"[{i * step_s // 3600}:{i * step_s % 3600 // 60:02d}:{i * step_s % 60:02d}] {l}"
                     for i, l in enumerate(lines))
    words = sum(len(l.split()) for l in lines)
    md = src / f"{stem}.md"
    md.write_text(f"---\nvideo_id: {vid}\ndate: {date}\ntitle: \"t {vid}\"\nduration_s: {len(lines) * step_s}\n"
                  f"source: test-asr\nlanguage: {language}\nwords: {words}\nlanguage_probes: ru,ru,ru\n{extra}---\n\n"
                  f"{body}\n", encoding="utf-8")
    if bounds:
        (src / f"{stem}.lines.tsv").write_text("".join(
            f"{i}\t{i * step_s * 1000}\t{i * step_s * 1000 + (step_s - 1) * 1000}\n" for i in range(len(lines))),
            encoding="utf-8")
    return md


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """A temp project with 40 synthetic videos (2010-2049, one per year) wired into build_dataset."""
    import build_dataset as bd
    data = tmp_path / "data"
    src = data / "transcripts_asr"
    src.mkdir(parents=True)
    listing = []
    for k in range(40):
        vid = f"v{k:03d}xxxxxxx"[:11]
        date = f"{2010 + k}-01-0{1 + k % 9}"
        write_video(src, vid, date, fake_lines(k, 30))
        listing.append(f"{vid}\t{30 * 5}\tt {vid}")
    (data / "listing.tsv").write_text("\n".join(listing) + "\n", encoding="utf-8")
    out = tmp_path / "exports" / "dataset" / "v1"
    for name, val in {"DATA": data, "SRC": src, "LISTING": data / "listing.tsv", "SPEAKERS": data / "speakers.tsv",
                      "AUDIO_ORIG": data / "audio_orig", "AUDIO_TRACKS": data / "audio_tracks.tsv",
                      "ORIG_UNCHECKED": data / "audio_orig_unchecked.txt", "OUT": out,
                      "SPLITS_FILE": data / "splits.tsv", "SOLO_OFF": data / "solo_off.local.txt",
                      "VOICE_SOURCES": data / "voice_sources.tsv",
                      "QFILE": tmp_path / "exports" / "questions" / "questions.jsonl",
                      "REPORTS": tmp_path / "reports"}.items():
        monkeypatch.setattr(bd, name, val)
    import questions_api as qa
    monkeypatch.setattr(qa, "SPEND", tmp_path / "exports" / "questions" / "questions_spend.json")
    write_speakers(data, 0.8)
    assert bd.main(["--splits-only", "--init-splits"]) == 0
    return bd, tmp_path


def write_speakers(data: Path, sim: float, only: dict | None = None) -> None:
    """data/speakers.tsv with one score per sidecar line; `only` maps stem -> {line_id: sim}."""
    rows = []
    for side in sorted((data / "transcripts_asr").glob("*.lines.tsv")):
        stem = side.name.removesuffix(".lines.tsv")
        for l in side.read_text(encoding="utf-8").splitlines():
            i, s, e = l.split("\t")[:3]
            v = (only or {}).get(stem, {}).get(int(i), sim)
            if v is not None:
                rows.append(f"{stem}\t{i}\t{s}\t{e}\t{v}\tx\n")
    (data / "speakers.tsv").write_text("".join(rows), encoding="utf-8")
