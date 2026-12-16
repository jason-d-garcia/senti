"""Two follow-ups to "the shared features are genre": each writes a new acts .npz that train.py / analyze.py run on as is.

residual  Hierarchical / stacked step: take a trained crosscoder, subtract the part of each model's activation that
          its *shared* features reconstruct (the genre-like layer), and keep what is left. A second crosscoder on this
          residual can only find shared structure the first layer did not already explain.
              python crosscoder/followup.py residual --acts A.npz --ckpt runs/m4a/cc_F4096_lam0.2_s0.pt --out R.npz
genre     Control: keep only songs whose first Music4All genre tag is one of --genres, so genre cannot be the
          shared signal; one file per genre.
              python crosscoder/followup.py genre --acts A.npz --songs songs.csv --genres rock pop "indie rock" --out-dir G/
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from analyze import load_model, song_mean, probe, pearson_cols
from train import load


def raw_norm(acts, ckpt):
    """Raw activations (all clips) normalised with the checkpoint's own train statistics."""
    d = np.load(acts); ck = torch.load(ckpt, map_location="cpu")
    X = {k: (d[k].astype(np.float32) - np.array(ck["norm"][k][0], np.float32)) / ck["norm"][k][1] for k in ["lyrics", "audio"]}
    return d, X


def encode_all(m, X, dev, bs=8192):
    m = m.to(dev); out = []
    with torch.no_grad():
        for i in range(0, len(X["lyrics"]), bs):
            out.append(m.encode([torch.tensor(X["lyrics"][i:i + bs], device=dev), torch.tensor(X["audio"][i:i + bs], device=dev)]).cpu().numpy())
    return np.concatenate(out)


def classes(m, F_codes):
    n = m.dec_norms().detach().cpu().numpy(); rel = n[0] / (n.sum(0) + 1e-12); alive = (F_codes > 0).any(0)
    return rel, alive, alive & (rel >= .3) & (rel <= .7)


def residual(a):
    ck = torch.load(a.ckpt, map_location="cpu")
    X, meta, split, _ = load(a.acts, 0, ck["split_seed"])          # every clip; train.py applies min-words again
    m, _ = load_model(a.ckpt)
    n = m.dec_norms().detach().numpy(); rel = n[0] / (n.sum(0) + 1e-12)
    shared = torch.tensor((rel >= a.lo) & (rel <= a.hi))
    out = {}
    with torch.no_grad():
        for src, j in [("lyrics", 0), ("audio", 1)]:
            parts = []
            for i in range(0, len(meta), 8192):
                xs = [torch.tensor(X["lyrics"][i:i + 8192]), torch.tensor(X["audio"][i:i + 8192])]
                f = m.encode(xs) * shared                            # shared features only
                parts.append((xs[j] - f @ m.W_dec[j]).numpy())       # remove what they reconstruct (no bias: centred)
            out[src] = np.concatenate(parts)
    for k in out:
        kept = 1 - (out[k] ** 2).sum(1).mean() / (X[k] ** 2).sum(1).mean()
        print(f"{k}: shared layer explains {kept:.1%} of variance; {int(shared.sum())} shared features removed")
    np.savez(a.out, lyrics=out["lyrics"].astype(np.float16), audio=out["audio"].astype(np.float16),
             lyrics_pred=np.zeros((len(meta), 2), np.float32), meta=meta)


def genre(a):
    d = np.load(a.acts); meta = d["meta"]
    g = {int(r["song"]): (r["genres"].split(",")[0].strip() if r["genres"] else "") for r in csv.DictReader(open(a.songs))}
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    first = np.array([g.get(int(s), "") for s in meta[:, 0]])
    u, c = np.unique(first[first != ""], return_counts=True)
    for k in np.argsort(-c)[:15]: print(f"{u[k]:25s} {len(set(meta[first == u[k], 0])):6d} songs")
    names = [u[k] for k in np.argsort(-c)[:a.top]] if a.top else a.genres
    for name in names:
        keep = first == name
        np.savez(out / f"acts_{name.replace(' ', '_')}.npz", **{k: d[k][keep] for k in ["audio", "lyrics", "lyrics_pred", "meta"]})
        print(f"{name}: {keep.sum()} clips, {len(set(meta[keep, 0]))} songs")


def norm_title(t):
    import re
    t = t.lower().split(" - ")[0]
    t = re.sub(r"[\(\[].*?[\)\]]", "", t)
    return re.sub(r"[^a-z0-9]", "", t)


def dedup(a):
    """Collapse versions of one song (remasters, live takes, covers, re-releases). Two songs are versions of each other
    if their song-mean lyrics embeddings are near-identical (cos > --cos-any, i.e. the same lyric text), or if their
    normalised titles match and cos > --cos-title. One song per group is kept (the one with most clips)."""
    d = np.load(a.acts); meta = d["meta"]; song = meta[:, 0].astype(int)
    rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}
    n_s = max(rows) + 1
    L, has = song_mean(d["lyrics"].astype(np.float32), song, n_s)
    ids = np.where(has)[0]; E = torch.tensor(L[ids]); E = E / (E.norm(dim=1, keepdim=True) + 1e-8)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); E = E.to(dev)
    parent = list(range(len(ids)))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(i, j): parent[find(i)] = find(j)
    n_pairs = 0
    for i in range(0, len(ids), 4096):
        S = E[i:i + 4096] @ E.T
        r, c = torch.where(S > a.cos_any)
        for x, y in zip((r + i).tolist(), c.tolist()):
            if x < y: union(x, y); n_pairs += 1
    keys = {}
    for k, s_ in enumerate(ids): keys.setdefault(norm_title(rows[int(s_)]["title"]), []).append(k)
    n_title = 0
    for key, g in keys.items():
        if len(g) < 2 or sum(ch.isalpha() for ch in key) < 3: continue
        S = (E[g] @ E[g].T).cpu().numpy()
        for x in range(len(g)):
            for y in range(x + 1, len(g)):
                if S[x, y] > a.cos_title: union(g[x], g[y]); n_title += 1
    groups = {}
    for k in range(len(ids)): groups.setdefault(find(k), []).append(ids[k])
    n_clips = np.bincount(song, minlength=n_s)
    keep_song = np.zeros(n_s, bool)
    for g in groups.values(): keep_song[max(g, key=lambda s_: n_clips[s_])] = True
    big = sorted(groups.values(), key=len, reverse=True)[:8]
    for g in big: print(len(g), " | ".join(f"{rows[int(s_)]['title']} - {rows[int(s_)]['artist']}" for s_ in g[:5]))
    keep = keep_song[song]
    print(f"{n_pairs} near-identical-lyrics pairs, {n_title} title pairs; {len(ids)} songs -> {keep_song.sum()} "
          f"({len(ids) - keep_song.sum()} versions removed); {keep.sum()} of {len(keep)} clips kept")
    np.savez(a.out, **{k: d[k][keep] for k in ["audio", "lyrics", "lyrics_pred", "meta"]})


def project(a):
    """Project the top-k directions spanned by the first crosscoder's shared features (activation-weighted decoder
    vectors, per model) out of that model's activations, so a new crosscoder cannot reuse them."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, X = raw_norm(a.acts, a.ckpt); m, _ = load_model(a.ckpt)
    sub = np.random.default_rng(0).choice(len(X["lyrics"]), min(60000, len(X["lyrics"])), replace=False)
    Fs = encode_all(m, {k: v[sub] for k, v in X.items()}, dev)
    rel, alive, shared = classes(m.cpu(), Fs)
    w = Fs.mean(0)[shared]
    for k in a.k:
        out = {}
        for src, j in [("lyrics", 0), ("audio", 1)]:
            D = m.W_dec[j].detach().numpy()[shared] * w[:, None]
            U, sv, Vt = np.linalg.svd(D, full_matrices=False); V = Vt[:k].T
            out[src] = X[src] - (X[src] @ V) @ V.T
            print(f"k={k} {src}: top-{k} directions hold {(sv[:k]**2).sum() / (sv**2).sum():.1%} of the shared features' "
                  f"weighted decoder energy; removing them removes {1 - (out[src]**2).sum() / (X[src]**2).sum():.1%} of variance")
        np.savez(Path(a.out_dir) / f"acts_proj_k{k}.npz", lyrics=out["lyrics"].astype(np.float16), audio=out["audio"].astype(np.float16),
                 lyrics_pred=d["lyrics_pred"], meta=d["meta"])


def stack(a):
    """Hierarchical step: group clips by which of the first crosscoder's shared features they use (k-means on the
    clip's shared-feature code), then train a new crosscoder inside each group. Each level conditions on the
    shared structure the level above found, so the next level can only find finer shared structure."""
    from sklearn.cluster import MiniBatchKMeans
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, X = raw_norm(a.acts, a.ckpt); m, _ = load_model(a.ckpt)
    Fc = encode_all(m, X, dev); rel, alive, shared = classes(m.cpu(), Fc)
    S = Fc[:, shared] if a.on == "shared" else Fc[:, alive]; act = S.sum(1) > 0
    Z = S[act] / np.linalg.norm(S[act], axis=1, keepdims=True)
    lab = np.full(len(S), -1); lab[act] = MiniBatchKMeans(a.k, random_state=0, n_init=3, batch_size=8192).fit_predict(Z)
    rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}
    meta = d["meta"]; out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    print(f"clustering on {a.on} features ({S.shape[1]}); {int(shared.sum())} shared; {(~act).sum()} clips use none of them")
    for c in range(-1, a.k):
        keep = lab == c; songs_c = set(meta[keep, 0].tolist())
        g = {}
        for s_ in songs_c:
            for t in (rows[int(s_)]["genres"] or "?").split(",")[:1]: g[t] = g.get(t, 0) + 1
        top_g = ", ".join(f"{k} {v / len(songs_c):.0%}" for k, v in sorted(g.items(), key=lambda x: -x[1])[:4])
        sv = np.array([float(rows[int(s_)]["fused_v"]) for s_ in songs_c]); sa = np.array([float(rows[int(s_)]["fused_a"]) for s_ in songs_c])
        print(f"cluster {c}: {keep.sum()} clips, {len(songs_c)} songs, mean valence {sv.mean():+.2f} energy {sa.mean():+.2f}; {top_g}")
        if keep.sum() >= a.min_clips and c >= 0:
            np.savez(out / f"acts_c{c}.npz", **{k: d[k][keep] for k in ["audio", "lyrics", "lyrics_pred", "meta"]})


def codes(a):
    """Crosscoder on the crosscoder: the inputs of the second level are the first level's own feature activations,
    lyrics-specific features (relative norm > --hi) as one source and audio-specific ones (< --lo) as the other
    (shared/mixed features left out, so nothing is shared by construction). A level-2 shared feature is then a
    systematic pairing between features each model holds privately."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, X = raw_norm(a.acts, a.ckpt); m, _ = load_model(a.ckpt)
    Fc = encode_all(m, X, dev); rel, alive, shared = classes(m.cpu(), Fc)
    L, A = alive & (rel > a.hi), alive & (rel < a.lo)
    print(f"level-2 inputs: {int(L.sum())} lyrics-specific and {int(A.sum())} audio-specific level-1 features; "
          f"mean active per clip {(Fc[:, L] > 0).sum(1).mean():.1f} / {(Fc[:, A] > 0).sum(1).mean():.1f}")
    np.savez(a.out, lyrics=Fc[:, L].astype(np.float16), audio=Fc[:, A].astype(np.float16), lyrics_pred=d["lyrics_pred"], meta=d["meta"])


def subset(a):
    """Random song subsets of --acts with about --n-clips clips each (size-matched controls for the stacking levels)."""
    d = np.load(a.acts); song = d["meta"][:, 0].astype(int); u, cnt = np.unique(song, return_counts=True)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for n in a.n_clips:
        for r in range(a.reps):
            rng = np.random.default_rng(1000 * r + n % 997); o = rng.permutation(len(u))
            take = set(u[o[: np.searchsorted(np.cumsum(cnt[o]), n) + 1]].tolist())
            keep = np.array([s_ in take for s_ in song])
            np.savez(out / f"acts_rand{n // 1000}k_r{r}.npz", **{k: d[k][keep] for k in ["audio", "lyrics", "lyrics_pred", "meta"]})
            print(f"rand{n // 1000}k_r{r}: {keep.sum()} clips, {len(take)} songs")


def meta_sae(a):
    """Meta-SAE (Bussmann et al. 2024): a TopK SAE on the first crosscoder's decoder directions (both models
    concatenated, unit norm), splitting each feature into a few reusable meta-features. Then: which feature classes
    each meta-feature draws on, and how its song-level activation relates to valence and energy, against a null in
    which feature-to-meta-feature assignments are shuffled."""
    import json
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, X = raw_norm(a.acts, a.ckpt); m, _ = load_model(a.ckpt)
    Fc = encode_all(m, X, dev); rel, alive, shared = classes(m.cpu(), Fc)
    V = torch.cat([m.W_dec[0].detach(), m.W_dec[1].detach()], 1)[torch.tensor(alive)]
    V = (V / V.norm(dim=1, keepdim=True)).to(dev); n, D = V.shape; M, K = a.meta_f, a.topk
    g = torch.Generator().manual_seed(0)
    Wd = torch.randn(M, D, generator=g); Wd = (Wd / Wd.norm(dim=1, keepdim=True)).to(dev).requires_grad_()
    We = Wd.detach().T.clone().requires_grad_(); be = torch.zeros(M, device=dev, requires_grad=True); bd = torch.zeros(D, device=dev, requires_grad=True)
    opt = torch.optim.Adam([Wd, We, be, bd], lr=1e-3)
    def code(x):
        pre = torch.relu((x - bd) @ We + be); v, i = pre.topk(K, dim=1)
        return torch.zeros_like(pre).scatter_(1, i, v)
    for step in range(a.meta_steps):
        b = V[torch.randint(0, n, (512,), device=dev)]
        loss = ((code(b) @ Wd + bd - b) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): Wd /= Wd.norm(dim=1, keepdim=True)
    with torch.no_grad():
        C = code(V); fvu = (((C @ Wd + bd - V) ** 2).sum() / ((V - V.mean(0)) ** 2).sum()).item()
    C = C.cpu().numpy()                                          # [alive features, M]
    song = d["meta"][:, 0].astype(int); rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}; n_s = max(rows) + 1
    Sf, has = song_mean(Fc[:, alive], song, n_s)                 # song-mean level-1 activations
    yv = np.array([float(rows[s]["fused_v"]) if s in rows else np.nan for s in range(n_s)]); ya = np.array([float(rows[s]["fused_a"]) if s in rows else np.nan for s in range(n_s)])
    cls = np.where(rel[alive] > .9, "lyrics_only", np.where(rel[alive] < .1, "audio_only", np.where((rel[alive] >= .3) & (rel[alive] <= .7), "shared", "mixed")))
    def meta_acts(Cm): return Sf @ Cm                            # song-level meta-feature activation
    u = np.unique(song); rng = np.random.default_rng(42); rng.shuffle(u); te_songs = set(u[int(.9 * len(u)):].tolist())
    te = np.array([s in te_songs for s in range(n_s)]) & has; tr = has & ~te
    res = {"n_level1_alive": int(n), "meta_features": M, "topk": K, "fvu": fvu, "probes": {}}
    for name, Cm in [("meta", C), ("meta_null", C[rng.permutation(n)])]:
        A = meta_acts(Cm)
        res["probes"][name] = {"valence": probe(A[tr], yv[tr], A[te], yv[te]), "energy": probe(A[tr], ya[tr], A[te], ya[te]),
                               "median_abs_r": float(np.median(np.maximum(np.abs(pearson_cols(A[has], yv[has])), np.abs(pearson_cols(A[has], ya[has])))))}
    A = meta_acts(C); r_v = pearson_cols(A[has], yv[has]); r_a = pearson_cols(A[has], ya[has])
    top = []
    for j in np.argsort(-np.maximum(np.abs(r_v), np.abs(r_a)))[:15]:
        mem = C[:, j] > 0
        mix = {c: int((cls[mem] == c).sum()) for c in ["shared", "lyrics_only", "audio_only", "mixed"]}
        ts = np.argsort(-A[:, j])[:6]
        top.append({"meta": int(j), "n_members": int(mem.sum()), "class_mix": mix, "r_valence": float(r_v[j]), "r_energy": float(r_a[j]),
                    "top_songs": [f"{rows[int(s)]['title']} - {rows[int(s)]['artist']}" for s in ts if int(s) in rows]})
    res["top_meta_features"] = top
    sh_meta = [(C[cls == "shared"][:, j] > 0).sum() / max(1, (C[:, j] > 0).sum()) for j in range(M)]
    res["frac_meta_features_mostly_shared"] = float(np.mean(np.array(sh_meta) > .5))
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out_dir) / "meta_sae.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "top_meta_features"}, indent=1))
    for t in top[:8]: print(t)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["residual", "genre", "dedup", "project", "stack", "meta", "codes", "subset"])
    p.add_argument("--n-clips", type=int, nargs="+", default=[40000, 15000, 6000]); p.add_argument("--reps", type=int, default=2)
    p.add_argument("--on", choices=["shared", "all"], default="all")
    p.add_argument("--cos-any", type=float, default=.995); p.add_argument("--cos-title", type=float, default=.9)
    p.add_argument("--k", type=int, nargs="+", default=[6]); p.add_argument("--min-clips", type=int, default=12000)
    p.add_argument("--meta-f", type=int, default=512); p.add_argument("--topk", type=int, default=4)
    p.add_argument("--meta-steps", type=int, default=20000)
    p.add_argument("--acts", required=True); p.add_argument("--ckpt"); p.add_argument("--out")
    p.add_argument("--lo", type=float, default=.3); p.add_argument("--hi", type=float, default=.7)
    p.add_argument("--songs"); p.add_argument("--genres", nargs="*"); p.add_argument("--out-dir")
    p.add_argument("--top", type=int, default=0, help="use the N most common first genres instead of --genres")
    a = p.parse_args()
    if a.step == "stack": a.k = a.k[0]
    {"residual": residual, "genre": genre, "dedup": dedup, "project": project, "stack": stack, "meta": meta_sae, "codes": codes, "subset": subset}[a.step](a)
