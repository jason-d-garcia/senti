"""Paired activations for a Music4All subset (same models and clip sizes as extract.py).

Music4All ships whole-song lyrics as text, so no Whisper: each 10 s audio clip (5 s hop) is paired with one
160-token lyric window (stride 120) of the same song, in order and wrapping round (within-song pairing).
Labels: Spotify valence and energy from id_metadata.csv, rescaled to [-1, 1] and written into the fused_v / fused_a
columns that analyze.py reads; the genre list goes into a `genres` column.

    python crosscoder/extract_m4a.py subset --root M4A_DIR --n 15000 --out SUB    # pick English songs, pack one tar
    python crosscoder/extract_m4a.py embed --sub SUB --bert va_model_state.bin --shard 0 --n-shards 4  # GPU
    python crosscoder/extract_m4a.py merge --sub SUB
On BYU ORC, follow BYU_ORC_AGENTS.md at the repo top level. Lyrics and audio never leave the cluster/scratch.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
from pathlib import Path

CLIP, HOP, SR, LAYER = 10.0, 5.0, 24000, 6


def read_tsv(p):
    return list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"))


def subset(a):
    import random
    root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    info = {r["id"]: r for r in read_tsv(root / "id_information.csv")}
    meta = {r["id"]: r for r in read_tsv(root / "id_metadata.csv")}
    lang = {r["id"]: r.get("lang", "") for r in read_tsv(root / "id_lang.csv")}
    genres = {r["id"]: r.get("genres", "") for r in read_tsv(root / "id_genres.csv")}
    ids = sorted(i for i in info if lang.get(i) == "en" and i in meta and (root / "audios" / f"{i}.mp3").exists()
                 and (root / "lyrics" / f"{i}.txt").exists())
    if a.ids:                               # explicit list (full-set chunks), kept in the given order
        keep = set(ids); ids = [i for i in open(a.ids).read().split() if i in keep]
    else:
        random.Random(42).shuffle(ids); ids = ids[:a.n]
    with tarfile.open(out / "m4a.tar", "w") as tar, open(out / "songs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["song", "id", "title", "artist", "genres", "fused_v", "fused_a", "lyrics_v", "lyrics_a", "audio_v", "audio_a"])
        for k, i in enumerate(ids):
            tar.add(root / "audios" / f"{i}.mp3", arcname=f"{i}.mp3")
            tar.add(root / "lyrics" / f"{i}.txt", arcname=f"{i}.txt")
            v, e = 2 * float(meta[i]["valence"]) - 1, 2 * float(meta[i]["energy"]) - 1
            w.writerow([k + a.offset, i, info[i].get("song", ""), info[i].get("artist", ""), genres.get(i, ""), v, e, v, e, v, e])
    print(f"{len(ids)} English songs packed")


def embed(a):
    import numpy as np
    import torch
    from torch import nn
    from transformers import AutoModel, BertModel, BertTokenizer, Wav2Vec2FeatureExtractor
    from extract import decode
    import tempfile
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub = Path(a.sub); (sub / "shards").mkdir(exist_ok=True)
    songs = list(csv.DictReader(open(sub / "songs.csv")))[a.shard::a.n_shards]
    if a.limit: songs = songs[:a.limit]
    tar = tarfile.open(sub / "m4a.tar"); mem = {m.name: m for m in tar.getmembers()}
    proc = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
    mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).to(dev).eval()

    class VARegressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = BertModel.from_pretrained("bert-base-cased")
            self.drop = nn.Dropout(p=0.3)
            self.out = nn.Linear(self.bert.config.hidden_size, 2)
    tok = BertTokenizer.from_pretrained("bert-base-cased")
    va = VARegressor(); va.load_state_dict(torch.load(a.bert, map_location="cpu")); va.to(dev).eval()
    A, L, M = [], [], []
    with torch.no_grad():
        for n, s in enumerate(songs):
            text = tar.extractfile(mem[f"{s['id']}.txt"]).read().decode("utf-8", "ignore")
            with tempfile.NamedTemporaryFile(suffix=".mp3") as tmp:
                tmp.write(tar.extractfile(mem[f"{s['id']}.mp3"]).read()); tmp.flush()
                wav = decode(Path(tmp.name), SR)
            starts = [i * HOP for i in range(int((len(wav) / SR - CLIP) // HOP) + 1)]
            ids = tok(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            if not starts or len(ids) < 10: continue
            wins = list(range(0, max(len(ids) - 158, 0) + 1, 120))[:8]
            chunks = [[tok.cls_token_id] + ids[w:w + 158] + [tok.sep_token_id] for w in wins]
            chunks = [chunks[k % len(chunks)] for k in range(len(starts))]
            ml = max(map(len, chunks))
            x = torch.tensor([c + [0] * (ml - len(c)) for c in chunks], device=dev)
            L.append(va.bert(input_ids=x, attention_mask=(x != 0).long())["pooler_output"].float().cpu().numpy())
            waves = [wav[int(t * SR):int((t + CLIP) * SR)] for t in starts]
            xi = proc(waves, sampling_rate=SR, return_tensors="pt", padding=True)["input_values"].to(dev)
            A.append(mert(xi, output_hidden_states=True).hidden_states[LAYER].mean(1).float().cpu().numpy())
            M += [(int(s["song"]), t, len(c) - 2) for t, c in zip(starts, chunks)]
            if n % 500 == 0: print(f"shard {a.shard}: {n}/{len(songs)}", flush=True)
    np.savez(sub / "shards" / f"acts_m4a_{a.shard}.npz", audio=np.concatenate(A).astype(np.float16),
             lyrics=np.concatenate(L).astype(np.float16), lyrics_pred=np.zeros((len(M), 2), np.float32),
             meta=np.array(M, dtype=np.float64))


def merge(a):
    """--sub may list several dirs (comma-separated): the subset plus full-set chunks; --merged-out names the output."""
    import numpy as np
    subs = [Path(x) for x in a.sub.split(",")]
    d = [np.load(p) for s in subs for p in sorted((s / "shards").glob("acts_m4a_*.npz"))]
    cat = {k: np.concatenate([x[k] for x in d]) for k in ["audio", "lyrics", "lyrics_pred", "meta"]}
    out = Path(a.merged_out) if a.merged_out else subs[0] / "acts_m4a.npz"
    if len(subs) > 1:                       # one songs table; chunks can skip ids, so renumber songs 0..N-1
        rows = [r for s in subs for r in csv.DictReader(open(s / "songs.csv"))]
        rows.sort(key=lambda r: int(r["song"]))
        new_id = {int(r["song"]): k for k, r in enumerate(rows)}
        cat["meta"][:, 0] = [new_id[int(x)] for x in cat["meta"][:, 0]]
        for k, r in enumerate(rows): r["song"] = k
        with open(out.with_name(out.stem + "_songs.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    o = np.lexsort((cat["meta"][:, 1], cat["meta"][:, 0]))
    np.savez(out, **{k: v[o] for k, v in cat.items()})
    print(f"{len(o)} clips from {len(set(cat['meta'][:, 0]))} songs -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["subset", "embed", "merge"])
    p.add_argument("--root"); p.add_argument("--out"); p.add_argument("--n", type=int, default=15000)
    p.add_argument("--sub"); p.add_argument("--bert", default="va_model_state.bin")
    p.add_argument("--shard", type=int, default=0); p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ids"); p.add_argument("--merged-out"); p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    {"subset": subset, "embed": embed, "merge": merge}[a.step](a)
