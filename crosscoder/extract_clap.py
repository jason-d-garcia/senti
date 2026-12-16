"""CLAP (laion/larger_clap_music) embeddings of the Music4All 15k subset, in the same clip format as extract_m4a.py
(10 s clips at a 5 s hop; lyrics windows of 158 BERT tokens at a 120-token stride, cycled over clips), so train.py and
round4.py run on it unchanged. 'audio' = CLAP audio embedding of the clip, 'lyrics' = CLAP text embedding of the
lyric window (CLAP's text encoder truncates at 77 tokens). Both are the projected 512-d joint-space features.

    python crosscoder/extract_clap.py embed --sub SUB --shard 0 --n-shards 4   # GPU
    python crosscoder/extract_clap.py merge --sub SUB                            # -> SUB/acts_clap.npz
"""
from __future__ import annotations

import argparse
import csv
import tarfile
from pathlib import Path

import numpy as np

CLIP, HOP, SR = 10.0, 5.0, 48000
MODEL = "laion/larger_clap_music"


def embed(a):
    import tempfile
    import torch
    from transformers import BertTokenizer, ClapModel, ClapProcessor
    from extract import decode
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub = Path(a.sub); (sub / "clap_shards").mkdir(exist_ok=True)
    songs = list(csv.DictReader(open(sub / "songs.csv")))[a.shard::a.n_shards]
    if a.limit: songs = songs[:a.limit]
    tar = tarfile.open(sub / "m4a.tar"); mem = {m.name: m for m in tar.getmembers()}
    model = ClapModel.from_pretrained(MODEL).to(dev).eval(); proc = ClapProcessor.from_pretrained(MODEL)
    btok = BertTokenizer.from_pretrained("bert-base-cased")
    A, L, M = [], [], []
    with torch.no_grad():
        for n, s in enumerate(songs):
            text = tar.extractfile(mem[f"{s['id']}.txt"]).read().decode("utf-8", "ignore")
            with tempfile.NamedTemporaryFile(suffix=".mp3") as tmp:
                tmp.write(tar.extractfile(mem[f"{s['id']}.mp3"]).read()); tmp.flush()
                wav = decode(Path(tmp.name), SR)
            starts = [i * HOP for i in range(int((len(wav) / SR - CLIP) // HOP) + 1)]
            ids = btok(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            if not starts or len(ids) < 10: continue
            wins = list(range(0, max(len(ids) - 158, 0) + 1, 120))[:8]
            chunks = [btok.decode(ids[w:w + 158]) for w in wins]
            chunks = [chunks[k % len(chunks)] for k in range(len(starts))]
            ti = proc(text=chunks, return_tensors="pt", padding=True, truncation=True, max_length=77).to(dev)
            L.append(model.get_text_features(**ti).float().cpu().numpy())
            waves = [wav[int(t * SR):int((t + CLIP) * SR)] for t in starts]
            ai = proc(audios=waves, sampling_rate=SR, return_tensors="pt").to(dev)
            A.append(model.get_audio_features(**ai).float().cpu().numpy())
            M += [(int(s["song"]), t, len(btok(c, add_special_tokens=False)["input_ids"])) for t, c in zip(starts, chunks)]
            if n % 500 == 0: print(f"shard {a.shard}: {n}/{len(songs)}", flush=True)
    np.savez(sub / "clap_shards" / f"acts_clap_{a.shard}.npz", audio=np.concatenate(A).astype(np.float16),
             lyrics=np.concatenate(L).astype(np.float16), lyrics_pred=np.zeros((len(M), 2), np.float32), meta=np.array(M, dtype=np.float64))


def merge(a):
    sub = Path(a.sub); d = [np.load(p) for p in sorted((sub / "clap_shards").glob("acts_clap_*.npz"))]
    cat = {k: np.concatenate([x[k] for x in d]) for k in ["audio", "lyrics", "lyrics_pred", "meta"]}
    o = np.lexsort((cat["meta"][:, 1], cat["meta"][:, 0])); np.savez(sub / "acts_clap.npz", **{k: v[o] for k, v in cat.items()})
    print(f"{len(o)} clips from {len(set(cat['meta'][:, 0]))} songs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["embed", "merge"]); ap.add_argument("--sub", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n-shards", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); {"embed": embed, "merge": merge}[a.step](a)
