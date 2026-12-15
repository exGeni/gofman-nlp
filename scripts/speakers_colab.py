"""Find speech that is not the channel's main voice, per transcript line.

Runs on the Colab VM. Input per video: /content/out/<engine>/<stem>.md and <stem>.lines.tsv
(line_id, start_ms, end_ms from asr_colab.py); the audio file the ASR used: /content/audio_orig/
when the transcript says `audio_track: original`, else /content/audio/.
Each line of 1.5 s or longer gets a speaker embedding (SpeechBrain ECAPA, Apache-2.0, no token),
cut at its own bounds, so a dropped line in between never leaks another voice in.
Embeddings are saved per video in /content/spk_emb/ as they are made: a disconnect loses at
most one video, and a rerun continues. A cached video counts only when its audio sha256, the hash of
its line bounds and the speaker model all match; otherwise it is recomputed (the count is printed
before the model loads). --ids only recomputes those videos' embeddings.

The main voice is the centroid of the train videos' line embeddings (--train-ids, from
exports/dataset/v1/splits.tsv) after dropping the 20 % farthest from the first centroid, so
held-out videos never shape what is kept for training. Each line's cosine to it is written. The
centroid and speakers.tsv always come from every transcript's embeddings, never from an --ids subset;
transcripts without embeddings are listed in /content/speakers_missing.tsv with the reason.

Output: /content/speakers.tsv  stem, line_id, start_ms, end_ms, similarity, text (first 60 chars)
        /content/speakers_summary.tsv  stem, lines, speech_s, other_voice_s, other_share
Usage: python speakers_colab.py --engine auto --train-ids /content/train_ids.txt [--ids a,b] [--threshold 0.40]
Pip line (Colab): speechbrain. Prints `SUMMARY lines= videos= below= missing_bounds=`.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

AUDIO = Path("/content/audio")
AUDIO_ORIG = Path("/content/audio_orig")
OUT = Path("/content/out")
EMB = Path("/content/spk_emb")
SR = 16000
MIN_S = 1.5
MODEL = "speechbrain/spkrec-ecapa-voxceleb"
LINE = re.compile(r"^\[(\d+):(\d{2}):(\d{2})\] (.*)$")


def load_pcm(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-f", "s16le",
                          "-ac", "1", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def read_md(md: Path) -> tuple[dict, list[str]]:
    head, body = md.read_text(encoding="utf-8").split("---", 2)[1:]
    meta = {}
    for l in head.strip().splitlines():
        k, _, v = l.partition(":")
        meta[k.strip()] = v.strip()
    return meta, [m[4] for m in (LINE.match(l) for l in body.splitlines()) if m]


def lines_of(md: Path) -> list[tuple[int, int, int, str]] | None:
    """(line_id, start_ms, end_ms, text) for lines of MIN_S or longer, or None without bounds."""
    side = md.with_name(md.stem + ".lines.tsv")
    if not side.exists():
        return None
    _, texts = read_md(md)
    out = []
    for l in side.read_text(encoding="utf-8").splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        i, s, e = (int(x) for x in l.split("\t")[:3])
        if e - s >= MIN_S * 1000 and i < len(texts):
            out.append((i, s, min(e, s + 30000), texts[i]))
    return out


def audio_for(md: Path) -> Path | None:
    meta, _ = read_md(md)
    base = AUDIO_ORIG if meta.get("audio_track") == "original" else AUDIO
    return next(base.glob(md.stem + ".*"), None)


def file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cache_key(md: Path, src: Path | None, model_rev: str) -> dict:
    side = md.with_name(md.stem + ".lines.tsv")
    rows = [l for l in side.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")] \
        if side.exists() else []
    return {"audio_sha": file_sha(src) if src else "",
            "bounds_hash": hashlib.sha256("\n".join(r.split("\t")[0] + "\t" + r.split("\t")[1] + "\t"
                                                    + r.split("\t")[2] for r in rows).encode()).hexdigest(),
            "model_rev": model_rev}


def cached_ok(f: Path, key: dict) -> bool:
    if not f.exists():
        return False
    z = np.load(f)
    return all(k in z.files and str(z[k]) == v for k, v in key.items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="auto")
    ap.add_argument("--ids", default="")
    ap.add_argument("--train-ids", required=True, help="file with one train video id per line")
    ap.add_argument("--threshold", type=float, default=0.40)
    a = ap.parse_args()
    src_dir = OUT / a.engine
    if not src_dir.is_dir() or not any(src_dir.glob("*.md")):
        ap.error(f"no transcripts in {src_dir}: run asr_colab.py first")
    if not Path(a.train_ids).exists():
        ap.error(f"{a.train_ids} missing: upload exports/dataset/v1/train_ids.txt")
    if not AUDIO.is_dir() and not AUDIO_ORIG.is_dir():
        ap.error(f"no audio in {AUDIO} or {AUDIO_ORIG}")
    import speechbrain
    model_rev = f"{MODEL}@speechbrain-{speechbrain.__version__}"
    train = set(Path(a.train_ids).read_text().split())
    all_mds = sorted(src_dir.glob("*.md"))
    mds = all_mds
    if a.ids:
        want = set(a.ids.split(","))
        mds = [m for m in all_mds if m.stem.split("_", 1)[1] in want]
    EMB.mkdir(exist_ok=True)
    todo = []
    for md in mds:
        key = cache_key(md, audio_for(md), model_rev)
        if a.ids or not cached_ok(EMB / f"{md.stem}.npz", key):
            todo.append((md, key))
    print(f"embeddings to compute: {len(todo)} of {len(mds)} videos", flush=True)
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    enc = EncoderClassifier.from_hparams(source=MODEL, run_opts={"device": "cuda"}, savedir="/content/ecapa")
    missing_bounds = 0
    for md, key in todo:
        done = EMB / f"{md.stem}.npz"
        rows = lines_of(md)
        src = audio_for(md)
        if rows is None or src is None:
            missing_bounds += rows is None
            print(f"{md.stem} SKIP bounds={rows is not None} audio={src}", flush=True)
            continue
        pcm = load_pcm(src)
        ids, se, embs = [], [], []
        for i, s, e, _ in rows:
            wav = torch.from_numpy(pcm[s * SR // 1000:e * SR // 1000].copy()).unsqueeze(0).to("cuda")
            if wav.shape[1] < MIN_S * SR:
                continue
            with torch.no_grad():
                emb = enc.encode_batch(wav).squeeze().float().cpu().numpy()
            ids.append(i); se.append((s, e)); embs.append(emb / np.linalg.norm(emb))
        tmp = EMB / f"{md.stem}.tmp.npz"
        np.savez(tmp, ids=np.array(ids, int), se=np.array(se, int).reshape(-1, 2),
                 emb=np.array(embs, np.float32).reshape(-1, 192), src=str(src), **key)
        tmp.replace(done)
        print(f"{md.stem} lines={len(ids)} audio={src}", flush=True)

    recs = []  # (stem, line_id, start_ms, end_ms, text, emb)
    missing = []
    for md in all_mds:  # the reference voice always comes from every transcript, never an --ids subset
        f = EMB / f"{md.stem}.npz"
        if not f.exists():
            missing.append((md.stem, "no bounds" if lines_of(md) is None else "no audio or not computed"))
            continue
        z = np.load(f)
        _, texts = read_md(md)
        for i, (s, e), v in zip(z["ids"], z["se"], z["emb"]):
            recs.append((md.stem, int(i), int(s), int(e), texts[int(i)] if int(i) < len(texts) else "", v))
    if not recs:
        print("SUMMARY lines=0")
        return 2
    E = np.stack([r[5] for r in recs])
    is_train = np.array([r[0].split("_", 1)[1] in train for r in recs])
    if not is_train.any():
        sys.exit("no train lines: check --train-ids")
    c = E[is_train].mean(0)
    sims = E @ (c / np.linalg.norm(c))
    keep = is_train & (sims >= np.quantile(sims[is_train], 0.2))
    c = E[keep].mean(0)
    sims = E @ (c / np.linalg.norm(c))
    with open("/content/speakers.tsv", "w", encoding="utf-8") as f:
        for (stem, i, s, e, text, _), sim in zip(recs, sims):
            f.write(f"{stem}\t{i}\t{s}\t{e}\t{sim:.3f}\t{text[:60]}\n")
    by = {}
    for (stem, i, s, e, _, _), sim in zip(recs, sims):
        d = by.setdefault(stem, [0, 0.0, 0.0])
        d[0] += 1
        d[1] += (e - s) / 1000
        if sim < a.threshold:
            d[2] += (e - s) / 1000
    with open("/content/speakers_summary.tsv", "w", encoding="utf-8") as f:
        for stem, (n, sp, oth) in sorted(by.items()):
            f.write(f"{stem}\t{n}\t{sp:.0f}\t{oth:.0f}\t{oth / max(sp, 1):.3f}\n")
    with open("/content/speakers_missing.tsv", "w", encoding="utf-8") as f:
        f.writelines(f"{stem}\t{why}\n" for stem, why in missing)
    print(f"SUMMARY lines={len(recs)} videos={len(by)} below={int((sims < a.threshold).sum())} "
          f"missing_bounds={missing_bounds} without_embeddings={len(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
