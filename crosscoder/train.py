"""Train crosscoders and per-model SAEs over a grid of dictionary sizes and sparsity penalties.

    python crosscoder/train.py --acts $CCDATA/acts_10s.npz --out $CCDATA/runs/10s \
        --kinds cc cc_shuffled sae_lyrics sae_audio --feats 512 1024 2048 4096 --lams 0.02 0.05 0.1 0.2 0.5

kinds: cc           crosscoder on paired (lyrics, audio) clips
       cc_shuffled  null: same, but each clip's lyrics come from a different song (pairing destroyed)
       sae_lyrics / sae_audio   one-source SAEs with the same objective
Clips with fewer than --min-words words are dropped. Songs are split 80/10/10 (seeded), so no song's clips
appear in two splits. Each source is centred and scaled so that E||x||^2 = 1 on train, which makes MSE = FVU.
Each run writes <out>/<kind>_F<feats>_lam<lam>_s<seed>.pt (fp16 weights + normalisation) and a line in metrics.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from models import CrossCoder


def artist_of(songs_csv: str) -> dict:
    import csv
    return {int(r["song"]): r["artist"].strip().lower() for r in csv.DictReader(open(songs_csv))}


def load(acts: str, min_words: int, seed: int, artist_split: str | None = None):
    """Song-level 80/10/10 split; with artist_split (a songs.csv), artist-level instead (no artist in two splits)."""
    d = np.load(acts)
    meta = d["meta"]; keep = meta[:, 2] >= min_words
    X = {"lyrics": d["lyrics"][keep].astype(np.float32), "audio": d["audio"][keep].astype(np.float32)}
    meta = meta[keep]; song = meta[:, 0].astype(int)
    grp = artist_of(artist_split) if artist_split else {}
    key = np.array([grp.get(s, f"song{s}") for s in song]) if artist_split else song
    u = np.unique(key); rng = np.random.default_rng(seed); rng.shuffle(u)
    n = len(u); part = {s: 0 for s in u[: int(.8 * n)]} | {s: 1 for s in u[int(.8 * n): int(.9 * n)]} | {s: 2 for s in u[int(.9 * n):]}
    split = np.array([part[s] for s in key])
    norm = {}
    for k, x in X.items():
        mu = x[split == 0].mean(0); sc = np.sqrt(((x[split == 0] - mu) ** 2).sum(1).mean())
        X[k] = (x - mu) / sc; norm[k] = (mu, sc)
    return X, meta, split, norm


def shuffle_pairs(song: np.ndarray, split: np.ndarray, rng) -> np.ndarray:
    """Index permutation that gives every clip the lyrics of a clip from another song in the same split."""
    idx = np.arange(len(song))
    for s in range(3):
        m = np.where(split == s)[0]
        for _ in range(20):
            p = rng.permutation(m)
            if (song[p] != song[m]).mean() > 0.99: break
        idx[m] = p
    return idx


def shuffle_songs(song: np.ndarray, split: np.ndarray, rng) -> np.ndarray:
    """Song-level null: every clip of song s takes its lyrics from song s' (a fixed partner in the same split), clip k
    of s from clip k mod n(s') of s'. Keeps within-song repetition, so the null can memorise songs as well as the
    real model can; only the cross-model pairing is broken."""
    idx = np.arange(len(song))
    clips = {}
    for i, s_ in enumerate(song): clips.setdefault(s_, []).append(i)
    for sp in range(3):
        u = np.unique(song[split == sp]); partner = dict(zip(u, np.roll(rng.permutation(u), 1)))
        for s_ in u:
            src, dst = clips[partner[s_]], clips[s_]
            for k, i in enumerate(dst): idx[i] = src[k % len(src)]
    return idx


def shuffle_songs_matched(song, split, rng, songs_csv, by):
    """Song-level null with matched partners: same first genre ('genre') or same genre + Spotify valence x energy
    quintile bin ('mood'), always a different artist. Songs with no such partner keep a random partner."""
    import csv
    rows = {int(r["song"]): r for r in csv.DictReader(open(songs_csv))}
    us = np.unique(song); g = {s_: (rows[s_]["genres"].split(",")[0].strip() if rows[s_]["genres"] else "none") for s_ in us}
    if by == "mood":
        v = np.array([float(rows[s_]["fused_v"]) for s_ in us]); e = np.array([float(rows[s_]["fused_a"]) for s_ in us])
        qv, qe = np.quantile(v, [.2, .4, .6, .8]), np.quantile(e, [.2, .4, .6, .8])
        g = {s_: f"{g[s_]}|{np.digitize(vv, qv)}|{np.digitize(ee, qe)}" for s_, vv, ee in zip(us, v, e)}
    art = {s_: rows[s_]["artist"].strip().lower() for s_ in us}
    clips = {}
    for i, s_ in enumerate(song): clips.setdefault(s_, []).append(i)
    idx = np.arange(len(song)); n_matched = 0
    for sp in range(3):
        u = np.unique(song[split == sp]); groups = {}
        for s_ in u: groups.setdefault(g[s_], []).append(s_)
        partner = {}
        for mem in groups.values():
            mem = list(rng.permutation(mem))
            for k, s_ in enumerate(mem):
                for off in range(1, min(len(mem), 6)):
                    c = mem[(k + off) % len(mem)]
                    if art[c] != art[s_]: partner[s_] = c; n_matched += 1; break
        rest = [s_ for s_ in u if s_ not in partner]; perm = rng.permutation(u)
        for s_, c in zip(rest, perm[: len(rest)]): partner[s_] = c
        for s_ in u:
            src, dst = clips[partner[s_]], clips[s_]
            for k, i in enumerate(dst): idx[i] = src[k % len(src)]
    print(f"matched-{by} null: {n_matched} of {len(us)} songs got a matched partner", flush=True)
    return idx


def run(kind, F, lam, seed, X, split, song, a, dev):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    if kind == "sae_lyrics": srcs = [X["lyrics"]]
    elif kind == "sae_audio": srcs = [X["audio"]]
    elif kind in ("cc", "cc_drop") or False: srcs = [X["lyrics"], X["audio"]]
    elif kind in ("cc_drop_genreshuf", "cc_genreshuf"): srcs = [X["lyrics"][shuffle_songs_matched(song, split, rng, a.artist_split, "genre")], X["audio"]]
    elif kind in ("cc_drop_moodshuf", "cc_moodshuf"): srcs = [X["lyrics"][shuffle_songs_matched(song, split, rng, a.artist_split, "mood")], X["audio"]]
    elif "_pf_" in kind:                     # partner map from a file (round4.py pairs): lyrics of a matched other song
        pm = np.load(a.pair_file); key = kind.split("_pf_")[1]
        partner = dict(zip(pm["song"].tolist(), pm[key].tolist())); clips = {}
        for i, s_ in enumerate(song): clips.setdefault(int(s_), []).append(i)
        idx = np.arange(len(song)); split = split.copy()
        for s_, dst in clips.items():
            p_ = partner.get(s_, -1)
            if p_ < 0 or p_ not in clips: split[dst] = 3; continue    # unmatched songs are left out
            src = clips[p_]
            for k, i in enumerate(dst): idx[i] = src[k % len(src)]
        print(f"{kind}: {(split < 3).sum()} of {len(split)} clips matched", flush=True)
        srcs = [X["lyrics"][idx], X["audio"]]
    elif kind in ("cc_songshuf", "cc_drop_songshuf"): srcs = [X["lyrics"][shuffle_songs(song, split, rng)], X["audio"]]
    else: srcs = [X["lyrics"][shuffle_pairs(song, split, rng)], X["audio"]]
    T = [torch.tensor(s, device=dev) for s in srcs]
    tr, va = np.where(split == 0)[0], np.where(split == 1)[0]
    m = CrossCoder([s.shape[1] for s in srcs], F, seed=seed).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr, betas=(0.9, 0.999))
    steps_per_epoch = max(1, len(tr) // a.batch); total = a.epochs * steps_per_epoch; warm = int(.05 * total)
    best, best_state, step = 1e9, None, 0

    def evaluate(ix, bs=8192):
        """Batched (the full Music4All set does not fit on a 16 GB GPU at once): FVU, mean L0, which features fired."""
        ix = torch.tensor(ix, device=dev)
        with torch.no_grad():
            mu = [t[ix].mean(0) for t in T]
            sse, var, l0 = [0.0] * len(T), [0.0] * len(T), 0.0
            fired = torch.zeros(F, dtype=torch.bool, device=dev)
            for i in range(0, len(ix), bs):
                xs = [t[ix[i:i + bs]] for t in T]; f, xh = m(xs)
                for j, (p, x) in enumerate(zip(xh, xs)):
                    sse[j] += ((p - x) ** 2).sum().item(); var[j] += ((x - mu[j]) ** 2).sum().item()
                l0 += (f > 0).float().sum().item(); fired |= (f > 0).any(0)
        return [a / b for a, b in zip(sse, var)], l0 / len(ix), fired

    def val_loss(bs=8192):
        with torch.no_grad():
            return sum(m.loss([t[torch.tensor(va[i:i + bs], device=dev)] for t in T], lam)[0].item() * len(va[i:i + bs])
                       for i in range(0, len(va), bs)) / len(va)

    for ep in range(a.epochs):
        perm = torch.tensor(rng.permutation(tr), device=dev)
        for i in range(steps_per_epoch):
            b = perm[i * a.batch:(i + 1) * a.batch]
            l = lam * min(1.0, step / max(warm, 1))
            xs = [t[b] for t in T]
            if "drop" in kind and rng.random() < .5:      # modality dropout: encode from one model, decode both
                j = int(rng.integers(2)); inp = [x * 2 if k == j else torch.zeros_like(x) for k, x in enumerate(xs)]
                f = m.encode(inp); xh = m.decode(f)
                loss = sum(((p_ - x) ** 2).sum(-1).mean() for p_, x in zip(xh, xs)) + l * (f * m.dec_norms().sum(0)).sum(-1).mean()
            else:
                loss, _ = m.loss(xs, l)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); step += 1
        if (ep + 1) % 10 == 0 or ep == a.epochs - 1:
            vl = val_loss()
            if vl < best and step > warm:
                best = vl; best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    fvu, l0, _ = evaluate(va)
    _, _, alive = evaluate(tr)
    rec = {"kind": kind, "F": F, "lam": lam, "seed": seed, "val_loss": best, "fvu": fvu, "l0": l0,
           "dead_frac": 1 - alive.float().mean().item(), "n_train": len(tr), "n_val": len(va)}
    if kind.startswith("cc") and len(T) == 2:          # cross-reconstruction: encode one model only, decode the other
        with torch.no_grad():
            vi = torch.tensor(va, device=dev); xs = [t[vi] for t in T]; cr = []
            for j in (0, 1):
                inp = [x * 2 if k == j else torch.zeros_like(x) for k, x in enumerate(xs)]
                o = 1 - j; p_ = m.decode(m.encode(inp))[o]
                cr.append((((p_ - xs[o]) ** 2).sum() / ((xs[o] - xs[o].mean(0)) ** 2).sum()).item())
        rec["cross_fvu_lyr2aud_aud2lyr"] = [cr[0], cr[1]]
    if kind.startswith("cc"):
        n = m.dec_norms().detach()
        r = (n[0] / (n[0] + n[1] + 1e-12))[alive].cpu().numpy()
        rec |= {"n_alive": int(alive.sum()), "n_lyrics_only": int((r > .9).sum()), "n_audio_only": int((r < .1).sum()),
                "n_shared": int(((r >= .3) & (r <= .7)).sum()), "rel_norm_hist": np.histogram(r, 20, (0, 1))[0].tolist()}
    return m, rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--acts", required=True); p.add_argument("--out", required=True)
    p.add_argument("--kinds", nargs="+", default=["cc", "cc_shuffled", "sae_lyrics", "sae_audio"])
    p.add_argument("--feats", nargs="+", type=int, default=[512, 1024, 2048, 4096])
    p.add_argument("--lams", nargs="+", type=float, default=[0.02, 0.05, 0.1, 0.2, 0.5])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--epochs", type=int, default=200); p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--min-words", type=int, default=3)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--pair-file", default=None, help="npz from round4.py pairs (kinds cc_pf_<key>, cc_drop_pf_<key>)")
    p.add_argument("--artist-split", default=None, help="songs.csv: split by artist instead of by song")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, meta, split, norm = load(a.acts, a.min_words, a.split_seed, a.artist_split)
    song = meta[:, 0].astype(int)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f"{len(meta)} clips, split sizes {np.bincount(split)}, device {dev}", flush=True)
    for kind in a.kinds:
        for F in a.feats:
            for lam in a.lams:
                for seed in a.seeds:
                    tag = f"{kind}_F{F}_lam{lam:g}_s{seed}"
                    if (out / f"{tag}.pt").exists(): continue
                    t0 = time.time(); m, rec = run(kind, F, lam, seed, X, split, song, a, dev)
                    rec["secs"] = round(time.time() - t0, 1); rec["tag"] = tag
                    torch.save({"state": {k: v.half().cpu() for k, v in m.state_dict().items()}, "rec": rec,
                                "norm": {k: (v[0].tolist(), float(v[1])) for k, v in norm.items()},
                                "split_seed": a.split_seed, "min_words": a.min_words, "artist_split": a.artist_split}, out / f"{tag}.pt")
                    with open(out / "metrics.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")
                    print(json.dumps({k: rec[k] for k in rec if k != "rel_norm_hist"}), flush=True)


if __name__ == "__main__":
    main()
