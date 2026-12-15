"""Merge a downloaded asr_status.tsv into data/asr_status.tsv instead of overwriting it.

Rows are attempts (video_id, status, audio_dir, engine, utc, ...): a row is the same attempt when its
(video_id, utc) matches, so a re-download adds only new attempts and keeps the history of older VMs.
The merged file is sorted by utc, then video_id, and written through a temporary file.
Usage: python scripts/merge_status.py <downloaded asr_status.tsv> [target, default data/asr_status.tsv]
Prints `MERGED kept= added= total=`. Exit 0, 1 on a malformed row (fewer than 5 columns).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parent.parent / "data" / "asr_status.tsv"


def rows(p: Path) -> list[list[str]]:
    if not p.exists():
        return []
    out = []
    for n, l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not l.strip():
            continue
        r = l.split("\t")
        if len(r) < 5:
            raise ValueError(f"{p}:{n}: {len(r)} columns, need at least 5")
        out.append(r)
    return out


def merge(old: list[list[str]], new: list[list[str]]) -> tuple[list[list[str]], int]:
    seen = {(r[0], r[4]) for r in old}
    add = [r for r in new if (r[0], r[4]) not in seen and not seen.add((r[0], r[4]))]
    return sorted(old + add, key=lambda r: (r[4], r[0])), len(add)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 1
    src, dst = Path(argv[0]), Path(argv[1]) if len(argv) > 1 else TARGET
    try:
        old, new = rows(dst), rows(src)
    except ValueError as e:
        print(f"STATUS_MALFORMED: {e}", file=sys.stderr)
        return 1
    merged, added = merge(old, new)
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes("".join("\t".join(r) + "\n" for r in merged).encode("utf-8"))
    os.replace(tmp, dst)
    print(f"MERGED kept={len(old)} added={added} total={len(merged)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
