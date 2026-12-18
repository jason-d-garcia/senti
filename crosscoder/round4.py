"""Round 4: three experiments looking for cross-model emotion structure, judged by held-out agreement rather than by
decoder norms (designs proposed by an independent agent; see RESEARCH_LOG.md). All use artist-disjoint splits.

exp1  CCA on song-mean activations with a ladder of pairing nulls:
        a random partner song | b same genre | c same genre + same Spotify valence x energy bin |
        c2 same genre + same BERT-predicted valence x arousal bin | d real pairing.
      b-a = genre, c-b = mood-mediated, d-c = topic/identity. Then: do the shared variates carry emotion beyond
      random / PCA projections of the same size (Spotify and zero-shot human labels)? Repeated after genre removal.
exp2  Is BERT's own valence/arousal readout more predictable from MERT than other lyrics directions?
exp3  Held-out per-feature agreement between the lyrics-only and audio-only encoder halves of trained crosscoders
      (modality-dropout crosscoders vs plain ones, each with a song-level null twin).

    python crosscoder/round4.py exp1 --acts dedup.npz --songs songs.csv --cat-acts acts_10s.npz --cat-songs cat_songs.csv \
        --study senti_ratings.csv --bert va_model_state.bin --out r4_exp1.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from analyze import song_mean


# ------------------------------------------------------------------ data
def load_songs(acts, songs_csv, min_words=3, seed=42):
    d = np.load(acts); meta = d["meta"]; keep = meta[:, 2] >= min_words; song = meta[keep, 0].astype(int)
    rows = {int(r["song"]): r for r in csv.DictReader(open(songs_csv))}; n_s = max(rows) + 1
    L, has = song_mean(d["lyrics"][keep].astype(np.float32), song, n_s); A, _ = song_mean(d["audio"][keep].astype(np.float32), song, n_s)
    ids = np.where(has)[0]
    art = np.array([rows[s]["artist"].strip().lower() for s in ids])
    # artist-level split, identical to train.load(..., artist_split=...)
    key_all = np.array([rows[s]["artist"].strip().lower() for s in song])
    u = np.unique(key_all); rng = np.random.default_rng(seed); rng.shuffle(u); n = len(u)
    part = {a: 0 for a in u[: int(.8 * n)]} | {a: 1 for a in u[int(.8 * n): int(.9 * n)]} | {a: 2 for a in u[int(.9 * n):]}
    split = np.array([part[a] for a in art])
    genre = np.array([(rows[s]["genres"].split(",")[0].strip() if rows[s]["genres"] else "none") for s in ids])
    genres_all = np.array([rows[s]["genres"] or "none" for s in ids])
    sv = np.array([float(rows[s]["fused_v"]) for s in ids]); se = np.array([float(rows[s]["fused_a"]) for s in ids])
    titles = {rows[s]["title"].strip().lower() for s in ids[split == 0]}
    return dict(L=L[ids].astype(np.float64), A=A[ids].astype(np.float64), art=art, split=split, genre=genre, genres_all=genres_all, v=sv, e=se,
                train_titles=titles, ids=ids)


def load_catalogue(cat_acts, cat_songs, study, train_titles):
    d = np.load(cat_acts); meta = d["meta"]; kw = meta[:, 2] >= 3; song = meta[kw, 0].astype(int)
    rows = list(csv.DictReader(open(cat_songs))); n_s = len(rows)
    L, has = song_mean(d["lyrics"][kw].astype(np.float32), song, n_s); A, _ = song_mean(d["audio"][kw].astype(np.float32), song, n_s)
    acc = defaultdict(list)
    for r in csv.DictReader(open(study)):
        if r.get("skipped") == "true" or not r["v"]: continue
        acc[r["song"]].append((float(r["v"]), float(r["a"])))
    key = {f"{s['title']}|{s['artist']}": i for i, s in enumerate(rows)}
    idx, hv, ha = [], [], []
    for k, v in acc.items():
        i = key.get(k)
        if i is None or not has[i] or rows[i]["title"].strip().lower() in train_titles: continue
        idx.append(i); m = np.mean(v, 0); hv.append(m[0]); ha.append(m[1])
    idx = np.array(idx)
    return dict(L=L[idx].astype(np.float64), A=A[idx].astype(np.float64), hv=np.array(hv), ha=np.array(ha), n=len(idx))


def bert_readout(path):
    import torch
    sd = torch.load(path, map_location="cpu")
    return sd["out.weight"].float().numpy().astype(np.float64), sd["out.bias"].float().numpy().astype(np.float64)


class Whiten:
    def __init__(self, X, k):
        self.mu = X.mean(0); U, S, Vt = np.linalg.svd(X - self.mu, full_matrices=False)
        self.P = Vt[:k].T / (S[:k] / np.sqrt(len(X)))
    def __call__(self, X): return (X - self.mu) @ self.P


def residualize(Xtr, Ctr, X, C):
    B = np.linalg.lstsq(np.c_[Ctr, np.ones(len(Ctr))], Xtr, rcond=None)[0]
    return X - np.c_[C, np.ones(len(C))] @ B


def onehot(genre, vocab):
    return (genre[:, None] == np.array(vocab)[None]).astype(np.float64)


def ridge_r(Xtr, ytr, Xte, yte):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(Xtr); m = RidgeCV(alphas=np.logspace(-2, 5, 15)).fit(s.transform(Xtr), ytr)
    return m, s, float(np.corrcoef(m.predict(s.transform(Xte)), yte)[0, 1])


def boot_ci(a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed); r = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a)); r.append(np.corrcoef(a[i], b[i])[0, 1])
    return [float(np.quantile(r, .025)), float(np.quantile(r, .975))]


# ------------------------------------------------------------------ CCA
def cca_fit(X, Y, r):
    n = len(X); Cxx = X.T @ X / n + r * np.eye(X.shape[1]); Cyy = Y.T @ Y / n + r * np.eye(Y.shape[1]); Cxy = X.T @ Y / n
    def isqrt(C):
        w, V = np.linalg.eigh(C); return V @ np.diag(w ** -.5) @ V.T
    Kx, Ky = isqrt(Cxx), isqrt(Cyy); U, S, Vt = np.linalg.svd(Kx @ Cxy @ Ky)
    return Kx @ U, Ky @ Vt.T


def cca_test(Wx, Wy, X, Y, k=32):
    a, b = X @ Wx[:, :k], Y @ Wy[:, :k]
    return [float(np.corrcoef(a[:, i], b[:, i])[0, 1]) for i in range(k)]


def partners(idx, groups, art, rng):
    """For each song in idx, a partner in the same group (any if groups is None) by a different artist; -1 if none."""
    out = np.full(len(idx), -1)
    g = np.zeros(len(idx), int) if groups is None else groups[idx]
    for gv in np.unique(g):
        pos = np.where(g == gv)[0]
        if len(pos) < 2: continue
        for _ in range(5):                                         # a few shuffles; keep the first different-artist hit
            perm = rng.permutation(pos); cand = np.roll(perm, 1)
            for p, c in zip(perm, cand):
                if out[p] < 0 and art[idx[p]] != art[idx[c]]: out[p] = idx[c]
    return out


def exp1(a):
    S = load_songs(a.acts, a.songs); C = load_catalogue(a.cat_acts, a.cat_songs, a.study, S["train_titles"])
    W, b = bert_readout(a.bert)
    tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
    vocab = [g for g, _ in sorted(defaultdict(int, {g: (S["genre"][tr] == g).sum() for g in np.unique(S["genre"][tr])}).items(), key=lambda x: -x[1])[:30]]
    gid = {g: i for i, g in enumerate(vocab)}; G = np.array([gid.get(g, len(vocab)) for g in S["genre"]])
    qv = np.quantile(S["v"][tr], [.2, .4, .6, .8]); qe = np.quantile(S["e"][tr], [.2, .4, .6, .8])
    spot_bin = G * 25 + np.digitize(S["v"], qv) * 5 + np.digitize(S["e"], qe)
    bv = S["L"] @ W[0] + b[0]; ba = S["L"] @ W[1] + b[1]
    qbv = np.quantile(bv[tr], [.2, .4, .6, .8]); qba = np.quantile(ba[tr], [.2, .4, .6, .8])
    bert_bin = G * 25 + np.digitize(bv, qbv) * 5 + np.digitize(ba, qba)
    res = {"n_songs": {"train": len(tr), "val": len(va), "test": len(te)}, "n_catalogue_study": C["n"], "settings": {}}
    full = np.array(["|".join(sorted(t.strip() for t in rows_g.split(","))) for rows_g in S["genres_all"]])
    fv = {g: i for i, g in enumerate(np.unique(full))}; GF = np.array([fv[g] for g in full])
    fine_bert_bin = GF * 25 + np.digitize(bv, qbv) * 5 + np.digitize(ba, qba)
    for setting in a.settings:
        Lx, Ax = S["L"].copy(), S["A"].copy(); Lc, Ac = C["L"].copy(), C["A"].copy()
        if setting == "genre_energy_removed":     # refutation: remove genre and Spotify energy from both sides
            OH = np.c_[onehot(S["genre"], vocab), S["e"]]
            Lx, Ax = residualize(Lx[tr], OH[tr], Lx, OH), residualize(Ax[tr], OH[tr], Ax, OH)
        if setting == "genre_removed":
            OH = onehot(S["genre"], vocab)
            Lx, Ax = residualize(Lx[tr], OH[tr], Lx, OH), residualize(Ax[tr], OH[tr], Ax, OH)
            # catalogue songs have no Music4All genre tags: leave as is (zero-shot on raw catalogue)
        wl, wa = Whiten(Lx[tr], a.k), Whiten(Ax[tr], a.k)
        X, Y = wl(Lx), wa(Ax); Xc, Yc = wl(Lc), wa(Ac)
        # choose ridge on validation, real pairing
        best = max(a.ridges, key=lambda r: sum(cca_test(*cca_fit(X[tr], Y[tr], r), X[va], Y[va])[:10]))
        out = {"ridge": best, "rungs": {}}
        rungs = {"a_random": None, "b_genre": G, "c_genre_spotify_mood": spot_bin, "c2_genre_bert_mood": bert_bin,
                 "b2_full_tagset": GF, "c3_full_tagset_bert_mood": fine_bert_bin}
        for name, grp in list(rungs.items()) + [("d_real", "real")]:
            vals = []
            for seed in range(a.seeds):
                rng = np.random.default_rng(seed)
                if isinstance(grp, str): ptr, pte = tr, te
                else:
                    ptr, pte = partners(tr, grp, S["art"], rng), partners(te, grp, S["art"], rng)
                okr, oke = ptr >= 0, pte >= 0
                # audio of song s is paired with lyrics of its partner: X (lyrics) from partner, Y (audio) from s
                if not isinstance(grp, str):
                    Wx, Wy = cca_fit(X[ptr[okr]], Y[tr][okr], best)
                    cc = cca_test(Wx, Wy, X[pte[oke]], Y[te][oke])
                else:
                    Wx, Wy = cca_fit(X[tr], Y[tr], best); cc = cca_test(Wx, Wy, X[te], Y[te])
                vals.append(cc)
                if isinstance(grp, str): break
            v = np.array(vals)
            out["rungs"][name] = {"top10_sum_mean": float(v[:, :10].sum(1).mean()), "top10_sum_sd": float(v[:, :10].sum(1).std()),
                                  "first8_mean": v.mean(0)[:8].round(4).tolist(),
                                  "pairs_train": int((ptr >= 0).sum()) if not isinstance(grp, str) else len(tr),
                                  "pairs_test": int((pte >= 0).sum()) if not isinstance(grp, str) else len(te)}
        # emotion content of the real-pairing canonical variates vs same-size random / PCA projections
        Wx, Wy = cca_fit(X[tr], Y[tr], best); k = a.kprobe; rng = np.random.default_rng(0)
        probes = {}
        for side, Z, Zc, Wz in [("lyrics", X, Xc, Wx), ("audio", Y, Yc, Wy)]:
            feats = {"cca": Wz[:, :k], "pca": np.eye(Z.shape[1])[:, :k]}
            rand = [np.linalg.qr(rng.standard_normal((Z.shape[1], k)))[0] for _ in range(20)]
            for tgt, y, hy in [("spotify_valence", S["v"], C["hv"]), ("spotify_energy", S["e"], C["ha"])]:
                row = {}
                for fn, P in feats.items():
                    m, s, r = ridge_r(Z[tr] @ P, y[tr], Z[te] @ P, y[te])
                    hp = m.predict(s.transform(Zc @ P))
                    row[fn] = {"test_r": r, "human_r": float(np.corrcoef(hp, hy)[0, 1]), "human_ci": boot_ci(hp, hy)}
                rr = [ridge_r(Z[tr] @ P, y[tr], Z[te] @ P, y[te]) for P in rand]
                row["random"] = {"test_r": float(np.mean([x[2] for x in rr])), "test_r_sd": float(np.std([x[2] for x in rr])),
                                 "human_r": float(np.mean([np.corrcoef(x[0].predict(x[1].transform(Zc @ P)), hy)[0, 1] for x, P in zip(rr, rand)]))}
                probes[f"{side}/{tgt}"] = row
        out["probes_k%d" % k] = probes
        res["settings"][setting] = out
        print(setting, json.dumps({n_: (v_["top10_sum_mean"], v_["top10_sum_sd"]) for n_, v_ in out["rungs"].items()}), flush=True)
        print(setting, json.dumps({k_: {f: round(v2["test_r"], 3) for f, v2 in v_.items()} for k_, v_ in probes.items()}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp4
def exp4(a):
    """Mood-pair CCA: fit CCA only on (lyrics of partner, audio of song) pairs matched on full genre tag set + BERT
    mood bin, different artist, with genre (+ optionally Spotify energy) regressed out. Any shared direction it finds
    cannot come from song/artist identity. Then: what do its top variates encode, on held-out real pairs and on the
    human study? Control: the same fit on b2 (genre-only matched) pairs."""
    S = load_songs(a.acts, a.songs, seed=a.split_seed); C = load_catalogue(a.cat_acts, a.cat_songs, a.study, S["train_titles"])
    W, b = bert_readout(a.bert)
    tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
    vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]
    full = np.array(["|".join(sorted(t.strip() for t in g.split(","))) for g in S["genres_all"]])
    fv = {g: i for i, g in enumerate(np.unique(full))}; GF = np.array([fv[g] for g in full])
    bv = S["L"] @ W[0] + b[0]; ba = S["L"] @ W[1] + b[1]
    qbv = np.quantile(bv[tr], [.2, .4, .6, .8]); qba = np.quantile(ba[tr], [.2, .4, .6, .8])
    groups = {"mood_pairs": GF * 25 + np.digitize(bv, qbv) * 5 + np.digitize(ba, qba), "genre_only_pairs": GF}
    if a.valence_only:   # valence-specific: partners share genre + arousal bin; one group matches valence too
        groups = {"valence_pairs": GF * 25 + np.digitize(bv, qbv) * 5 + np.digitize(ba, qba), "arousal_only_pairs": GF * 5 + np.digitize(ba, qba)}
    res = {}
    for setting in a.settings:
        OH = onehot(S["genre"], vocab) if setting == "genre_removed" else np.c_[onehot(S["genre"], vocab), S["e"]]
        Lx, Ax = residualize(S["L"][tr], OH[tr], S["L"], OH), residualize(S["A"][tr], OH[tr], S["A"], OH)
        wl, wa = Whiten(Lx[tr], a.k), Whiten(Ax[tr], a.k); X, Y = wl(Lx), wa(Ax); Xc, Yc = wl(C["L"]), wa(C["A"])
        out = {}
        for gname, grp in groups.items():
            ptr = partners(tr, grp, S["art"], np.random.default_rng(0)); ok = ptr >= 0
            Wx, Wy = cca_fit(X[ptr[ok]], Y[tr][ok], 0.1)
            k = a.kprobe; row = {"real_pair_test_cc_first8": np.round(cca_test(Wx, Wy, X[te], Y[te], k), 3).tolist()}
            u, v = X[te] @ Wx[:, :k], Y[te] @ Wy[:, :k]
            row["corr_with_bert_va_lyr_side"] = [[round(float(np.corrcoef(u[:, i], t[te])[0, 1]), 3) for t in (bv, ba)] for i in range(k)]
            row["corr_with_spotify_ve_audio_side"] = [[round(float(np.corrcoef(v[:, i], t[te])[0, 1]), 3) for t in (S["v"], S["e"])] for i in range(k)]
            uc, vc = Xc @ Wx[:, :k], Yc @ Wy[:, :k]
            row["human_corr_v_a_lyr_side"] = [[round(float(np.corrcoef(uc[:, i], h)[0, 1]), 3) for h in (C["hv"], C["ha"])] for i in range(k)]
            row["human_corr_v_a_audio_side"] = [[round(float(np.corrcoef(vc[:, i], h)[0, 1]), 3) for h in (C["hv"], C["ha"])] for i in range(k)]
            for side, Z, Zc, Wz in [("lyrics", X, Xc, Wx), ("audio", Y, Yc, Wy)]:
                for tgt, y, hy in [("valence", S["v"], C["hv"]), ("energy", S["e"], C["ha"])]:
                    m, sc, r = ridge_r(Z[tr] @ Wz[:, :k], y[tr], Z[te] @ Wz[:, :k], y[te]); hp = m.predict(sc.transform(Zc @ Wz[:, :k]))
                    row[f"probe_{side}_{tgt}"] = {"test_r": r, "human_r": float(np.corrcoef(hp, hy)[0, 1]), "human_ci": boot_ci(hp, hy)}
            # top/bottom test songs of variate 1 (lyrics side + audio side averaged)
            z = (u[:, 0] / u[:, 0].std() + v[:, 0] / v[:, 0].std()) / 2; o = np.argsort(z)
            rows = {int(r_["song"]): r_ for r_ in csv.DictReader(open(a.songs))}
            nm = lambda i: f"{rows[int(S['ids'][te][i])]['title']} - {rows[int(S['ids'][te][i])]['artist']}"
            row["variate1_low"] = [nm(i) for i in o[:10]]; row["variate1_high"] = [nm(i) for i in o[-10:]]
            out[gname] = row
            print(setting, gname, json.dumps({k_: v_ for k_, v_ in row.items() if not k_.startswith("variate")}), flush=True)
        res[setting] = out
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp6: within-song dynamics / spectra
def exp6(a):
    """Jason's signal-analysis idea, in the one place it is well defined: time. Catalogue clips are 5 s windows at a
    2.5 s hop with Whisper-aligned lyrics, so lyrics and audio are paired in time. Each clip is projected onto the
    mood-pair CCA variates (fit on Music4All exactly as exp4, genre removed), giving a lyrics-side and an audio-side
    time series per song. Tests: (1) pooled within-song correlation of the two series (song means removed);
    (2) DFT cross-spectral coherence per frequency bin, on songs whose every clip has words. Nulls: circular time
    shifts of the lyrics series within each song (keeps each song's spectrum, breaks alignment) and other songs'
    series of the same length."""
    S = load_songs(a.acts, a.songs, seed=a.split_seed); W, b = bert_readout(a.bert)
    tr = np.where(S["split"] == 0)[0]
    vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]
    full = np.array(["|".join(sorted(t.strip() for t in g.split(","))) for g in S["genres_all"]])
    fv = {g: i for i, g in enumerate(np.unique(full))}; GF = np.array([fv[g] for g in full])
    bv = S["L"] @ W[0] + b[0]; ba = S["L"] @ W[1] + b[1]
    qbv = np.quantile(bv[tr], [.2, .4, .6, .8]); qba = np.quantile(ba[tr], [.2, .4, .6, .8])
    OH = onehot(S["genre"], vocab)
    Lx, Ax = residualize(S["L"][tr], OH[tr], S["L"], OH), residualize(S["A"][tr], OH[tr], S["A"], OH)
    wl, wa = Whiten(Lx[tr], a.k), Whiten(Ax[tr], a.k); X, Y = wl(Lx), wa(Ax)
    res = {}
    for gname, grp in [("mood_pairs", GF * 25 + np.digitize(bv, qbv) * 5 + np.digitize(ba, qba)), ("genre_only_pairs", GF)]:
        ptr = partners(tr, grp, S["art"], np.random.default_rng(0)); ok = ptr >= 0
        Wx, Wy = cca_fit(X[ptr[ok]], Y[tr][ok], 0.1)
        d = np.load(a.cat_acts); meta = d["meta"]; song = meta[:, 0].astype(int); words = meta[:, 2]
        U = wl(d["lyrics"].astype(np.float64)) @ Wx[:, :4]; V = wa(d["audio"].astype(np.float64)) @ Wy[:, :4]
        out = {}
        for j in range(4):
            series = []
            for s_ in np.unique(song):
                i = np.where(song == s_)[0]; i = i[np.argsort(meta[i, 1])]
                series.append((U[i, j], V[i, j], words[i] >= 1))
            # (1) pooled within-song correlation on clips with words
            def pooled(ser):
                xs, ys = [], []
                for u, v, w in ser:
                    if w.sum() >= 4: xs.append(u[w] - u[w].mean()); ys.append(v[w] - v[w].mean())
                x, y = np.concatenate(xs), np.concatenate(ys); return float(np.corrcoef(x, y)[0, 1]), len(xs)
            r, n = pooled(series)
            shifts = [pooled([(np.roll(u, k), v, np.roll(w, k) & w) for u, v, w in series])[0] for k in range(1, 10)]
            rng = np.random.default_rng(0); perm = rng.permutation(len(series))
            other = pooled([(series[p][0], v, series[p][2] & w) for (u, v, w), p in zip(series, perm)
                            if len(series[p][0]) == len(u)])[0]
            # (2) cross-spectral coherence on fully worded songs (equal length only)
            L = int(np.median([len(u) for u, _, _ in series]))
            full_ = [(u, v) for u, v, w in series if len(u) == L and w.all()]
            def coh(pairs_):
                Fu = np.array([np.fft.rfft(u - u.mean()) for u, _ in pairs_]); Fv = np.array([np.fft.rfft(v - v.mean()) for _, v in pairs_])
                Sxy = (Fu * np.conj(Fv)).mean(0); Sxx = (np.abs(Fu) ** 2).mean(0); Syy = (np.abs(Fv) ** 2).mean(0)
                return (np.abs(Sxy) ** 2 / (Sxx * Syy + 1e-12))[1:]
            c_real = coh(full_) if len(full_) >= 20 else None
            c_null = [coh([(np.roll(u, k), v) for u, v in full_]) for k in range(1, L)] if c_real is not None else []
            out[f"variate{j + 1}"] = {"within_song_r": r, "n_songs": n, "circular_shift_null_r": np.round(shifts, 3).tolist(),
                                      "other_song_null_r": other,
                                      "coherence_by_freq_cycles_per_song": None if c_real is None else np.round(c_real, 3).tolist(),
                                      "coherence_shift_null_max": None if c_real is None else np.round(np.max(c_null, 0), 3).tolist(),
                                      "n_fully_worded_songs": len(full_), "clips_per_song": L}
            print(gname, j + 1, json.dumps(out[f"variate{j + 1}"]), flush=True)
        res[gname] = out
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp7: SAE inside the shared space
def topk_sae(Z, F, k, seed, epochs=60):
    import torch
    torch.manual_seed(seed); Zt = torch.tensor(Z, dtype=torch.float32); d = Z.shape[1]
    W = torch.nn.Parameter(torch.randn(F, d) / d ** .5); be = torch.nn.Parameter(torch.zeros(F)); bd = torch.nn.Parameter(torch.zeros(d))
    opt = torch.optim.Adam([W, be, bd], lr=3e-3); g = torch.Generator().manual_seed(seed)
    def enc(x):
        a = (x - bd) @ (W / W.norm(dim=1, keepdim=True)).T + be
        v, i = a.topk(k, dim=1); return torch.zeros_like(a).scatter(1, i, torch.relu(v))
    for _ in range(epochs):
        for b in torch.randperm(len(Zt), generator=g).split(512):
            x = Zt[b]; Wn = W / W.norm(dim=1, keepdim=True)
            loss = ((enc(x) @ Wn + bd - x) ** 2).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Wn = (W / W.norm(dim=1, keepdim=True)).numpy().astype(np.float64)
        return Wn, lambda x: enc(torch.tensor(x, dtype=torch.float32)).detach().numpy().astype(np.float64), bd.detach().numpy()


def exp7(a):
    """Jason's composition idea: is a genre (higher-order concept) a sparse combination of smaller shared concepts
    (e.g. punk = 'angry' + 'guitar')? Shared space = mean of the two models' top-d canonical variates (real-pairing
    CCA, genre kept). A TopK SAE is trained on it (train songs). On held-out songs:
      - label every atom: r with BERT valence/arousal (lyrics model's own emotion readout), Spotify valence/energy,
        and the genres it is most enriched in;
      - decompose every genre centroid with nonnegative greedy pursuit over the atoms: R2 with 1, 2, 3 atoms;
      - reuse: in how many genres' top-3 does each atom appear (composition needs atoms shared across genres).
    Controls: (i) random unit atoms, same count; (ii) the same SAE trained on a single model's top-d PCA space
    (lyrics only, audio only): composition should be cross-model only if (iii) beats them; (iv) seed stability
    (atom matching across two seeds); (v) random song groups of each genre's size (centroid R2 baseline)."""
    S = load_songs(a.acts, a.songs, seed=a.split_seed); W, b = bert_readout(a.bert)
    tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
    if a.moodpair_space:   # genre regressed out, CCA fit only on mood-matched pairs of different songs (as exp4)
        vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]; OH = onehot(S["genre"], vocab)
        Lr, Ar = residualize(S["L"][tr], OH[tr], S["L"], OH), residualize(S["A"][tr], OH[tr], S["A"], OH)
        wl, wa = Whiten(Lr[tr], a.k), Whiten(Ar[tr], a.k); X, Y = wl(Lr), wa(Ar)
        full = np.array(["|".join(sorted(t.strip() for t in g.split(","))) for g in S["genres_all"]])
        fv = {g: i for i, g in enumerate(np.unique(full))}; GF = np.array([fv[g] for g in full])
        bv0 = S["L"] @ W[0] + b[0]; ba0 = S["L"] @ W[1] + b[1]
        q1, q2 = np.quantile(bv0[tr], [.2, .4, .6, .8]), np.quantile(ba0[tr], [.2, .4, .6, .8])
        ptr = partners(tr, GF * 25 + np.digitize(bv0, q1) * 5 + np.digitize(ba0, q2), S["art"], np.random.default_rng(0)); ok = ptr >= 0
        Wx, Wy = cca_fit(X[ptr[ok]], Y[tr][ok], 0.1); d = a.dshared
    else:
        wl, wa = Whiten(S["L"][tr], a.k), Whiten(S["A"][tr], a.k); X, Y = wl(S["L"]), wa(S["A"])
        Wx, Wy = cca_fit(X[tr], Y[tr], 1e-3); d = a.dshared
    spaces = {"shared_cca": (X @ Wx[:, :d] + Y @ Wy[:, :d]) / 2,
              "lyrics_pca": X[:, :d], "audio_pca": Y[:, :d]}
    bv = S["L"] @ W[0] + b[0]; ba = S["L"] @ W[1] + b[1]
    gen = S["genre"]; top = [g for g in sorted(np.unique(gen[tr]), key=lambda g: -(gen[tr] == g).sum())[:30]]
    def pursue(c, D, kmax=3):
        from scipy.optimize import nnls
        sel, out = [], []
        for _ in range(kmax):
            best = None
            for j in range(len(D)):
                if j in sel: continue
                coef, rn = nnls(D[sel + [j]].T, c)
                if best is None or rn < best[1]: best = (j, rn)
            sel.append(best[0]); out.append(1 - best[1] ** 2 / (c @ c))
        return sel, out
    res = {"d_shared": d, "genres": top}
    for name, Z in spaces.items():
        mu, sd = Z[tr].mean(0), Z[tr].std(0); Z = (Z - mu) / sd
        for F in a.sae_f:
            Dw, enc, bd = topk_sae(Z[tr], F, a.topk, 0)
            Dw1, _, _ = topk_sae(Z[tr], F, a.topk, 1)
            Ct = enc(Z[te]); live = (Ct > 0).mean(0) > 0.002
            cos = np.abs(Dw @ Dw1.T).max(1)
            gm = Z[te].mean(0)
            rows, use = {}, defaultdict(int)
            R = {"sae": [], "random_atoms": [], "random_groups": []}
            rng = np.random.default_rng(0); Dr = rng.standard_normal(Dw.shape); Dr /= np.linalg.norm(Dr, axis=1, keepdims=True)
            for g in top:
                m = te[gen[te] == g]
                if len(m) < 30: continue
                c = Z[m].mean(0) - gm
                sel, r2 = pursue(c, Dw[live] if live.sum() else Dw); idx = np.where(live)[0][sel] if live.sum() else np.array(sel)
                _, r2r = pursue(c, Dr)
                grp = rng.choice(te, len(m), replace=False); _, r2g = pursue(Z[grp].mean(0) - gm, Dw[live])
                R["sae"].append(r2); R["random_atoms"].append(r2r); R["random_groups"].append(r2g)
                for j in idx: use[int(j)] += 1
                rows[g] = {"n_test": int(len(m)), "atoms": [int(j) for j in idx], "r2_1_2_3": np.round(r2, 3).tolist(),
                           "random_atoms_r2_1_2_3": np.round(r2r, 3).tolist()}
            def rr(x, y): return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else 0.0
            atoms = {}
            for j in sorted(use, key=lambda j: -use[j]):
                f = Ct[:, j]; on = f > 0
                enr = sorted(((float((gen[te][on] == g).mean() / max((gen[te] == g).mean(), 1e-9)), g) for g in top), reverse=True)[:3]
                atoms[j] = {"used_by_n_genres": use[j], "firing": float(on.mean()),
                            "r_bert_valence": rr(f, bv[te]), "r_bert_arousal": rr(f, ba[te]),
                            "r_spotify_valence": rr(f, S["v"][te]), "r_spotify_energy": rr(f, S["e"][te]),
                            "enriched_genres": [[g, round(e, 1)] for e, g in enr], "seed_match_cos": float(cos[j])}
            M = {k_: np.array(v_).mean(0).round(3).tolist() for k_, v_ in R.items()}
            emo = [abs(v_["r_bert_arousal"]) for v_ in atoms.values()]
            res[f"{name}_F{F}"] = {"mean_r2_1_2_3": M, "n_live": int(live.sum()), "seed_stability_median_cos": float(np.median(cos[live])),
                                   "atoms_used_by_2plus_genres": int(sum(v_ >= 2 for v_ in use.values())), "n_atoms_used": len(use),
                                   "median_abs_r_bert_arousal_used_atoms": float(np.median(emo)) if emo else None,
                                   "genres": rows, "atoms": {str(k_): v_ for k_, v_ in atoms.items()}}
            print(name, F, json.dumps({k_: v_ for k_, v_ in res[f"{name}_F{F}"].items() if k_ not in ("genres", "atoms")}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp8: remove emotion-word directions
def exp8(a):
    """Jason's question: do emotion words give directions whose removal takes out the shared emotion structure, and
    how does plain vector removal compare with a frequency-domain removal?
    (a) Vector removal. The 240 emotion words (emotion_words.py, template sentences) go through Senti's BERT; in the
        lyrics model's whitened song-mean space we take (i) 2 directions, positive-minus-negative valence words and
        high-minus-low arousal words, and (ii) the 16 category centroids minus the grand mean (rank 15). Each set is
        projected out of the lyrics side, then we re-measure: real-pair CCA (top-10 sum), the mood-pair rung (genre
        removed; partners share full tag set + BERT mood bin), and held-out probes of Spotify valence/energy from the
        lyrics side. Controls: random directions of the same count (10 draws) and the same construction with the
        word labels shuffled (10 draws); reference: BERT's own V/A readout directions.
    (b) Frequency-domain removal. Feature indices have no order, so the only frequency axis is time (catalogue 5 s
        clips). The DC component (song mean) and the AC part are separated and the cross-model correlation of the
        arousal variate is measured in each: removing DC is a high-pass filter, removing AC a low-pass filter."""
    import torch
    from emotion_words import WORDS, bert
    words, quad_v, quad_a, cat = [], [], [], []
    for c, (v, ar, ws) in WORDS.items():
        for w in ws.split(): words.append(w); quad_v.append(v); quad_a.append(ar); cat.append(c)
    quad_v, quad_a, cat = np.array(quad_v), np.array(quad_a), np.array(cat)
    E, _ = bert(words, a.bert, torch.device("cuda" if torch.cuda.is_available() else "cpu")); E = E["template"].astype(np.float64)
    S = load_songs(a.acts, a.songs, seed=a.split_seed); Wb, bb = bert_readout(a.bert)
    tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
    vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]
    full = np.array(["|".join(sorted(t.strip() for t in g.split(","))) for g in S["genres_all"]])
    fv = {g: i for i, g in enumerate(np.unique(full))}; GF = np.array([fv[g] for g in full])
    bv = S["L"] @ Wb[0] + bb[0]; ba = S["L"] @ Wb[1] + bb[1]
    qbv = np.quantile(bv[tr], [.2, .4, .6, .8]); qba = np.quantile(ba[tr], [.2, .4, .6, .8])
    mood = GF * 25 + np.digitize(bv, qbv) * 5 + np.digitize(ba, qba)
    OH = onehot(S["genre"], vocab)
    wl, wa = Whiten(S["L"][tr], a.k), Whiten(S["A"][tr], a.k); X0, Y = wl(S["L"]), wa(S["A"])
    Xg0, Yg = wl(residualize(S["L"][tr], OH[tr], S["L"], OH)), wa(residualize(S["A"][tr], OH[tr], S["A"], OH))
    Ew = wl(E)                                     # words in the same whitened lyrics space
    ptr = partners(tr, mood, S["art"], np.random.default_rng(0)); pte = partners(te, mood, S["art"], np.random.default_rng(1))
    okr, oke = ptr >= 0, pte >= 0

    def dirs(qv, qa, ct):
        d2 = np.stack([Ew[qv == "+"].mean(0) - Ew[qv == "-"].mean(0), Ew[qa == "high"].mean(0) - Ew[qa == "low"].mean(0)])
        cents = np.stack([Ew[ct == c].mean(0) for c in np.unique(ct)]) - Ew.mean(0)
        return {"va_2dirs": d2, "category_15dirs": cents}

    def remove(Z, D):
        Q = np.linalg.qr(D.T)[0][:, :np.linalg.matrix_rank(D)]; return Z - (Z @ Q) @ Q.T

    def measure(D):
        X = X0 if D is None else remove(X0, D); Xg = Xg0 if D is None else remove(Xg0, D)
        Wx, Wy = cca_fit(X[tr], Y[tr], 1e-3); real = float(np.sum(cca_test(Wx, Wy, X[te], Y[te])[:10]))
        Wx, Wy = cca_fit(Xg[ptr[okr]], Yg[tr][okr], 0.1); moodr = float(np.sum(cca_test(Wx, Wy, Xg[pte[oke]], Yg[te][oke])[:10]))
        pv = ridge_r(X[tr], S["v"][tr], X[te], S["v"][te])[2]; pe = ridge_r(X[tr], S["e"][tr], X[te], S["e"][te])[2]
        pbv = ridge_r(X[tr], ba[tr], X[te], ba[te])[2]
        return {"real_cca_top10": real, "mood_pair_cca_top10": moodr, "lyr_probe_spotify_valence": pv,
                "lyr_probe_spotify_energy": pe, "lyr_probe_bert_arousal": pbv}

    res = {"none": measure(None), "bert_readout_2dirs": measure((np.linalg.pinv(wl.P) @ Wb.T).T)}
    print("none", json.dumps(res["none"]), flush=True); print("bert_readout_2dirs", json.dumps(res["bert_readout_2dirs"]), flush=True)
    real = dirs(quad_v, quad_a, cat); rng = np.random.default_rng(0)
    for key, D in real.items():
        r = measure(D); rnd = [measure(rng.standard_normal(D.shape)) for _ in range(a.draws)]
        shf = []
        for _ in range(a.draws):
            pi = rng.permutation(len(words)); shf.append(measure(dirs(quad_v[pi], quad_a[pi], cat[pi])[key]))
        agg = lambda L: {k_: [float(np.mean([x[k_] for x in L])), float(np.std([x[k_] for x in L]))] for k_ in L[0]}
        res[key] = {"emotion_words": r, "random_dirs_mean_sd": agg(rnd), "shuffled_word_labels_mean_sd": agg(shf)}
        print(key, json.dumps(res[key]), flush=True)
    # (b) frequency split on the catalogue time series, using the real-pair CCA arousal-ish variates
    if a.cat_acts:
        Wx, Wy = cca_fit(X0[tr], Y[tr], 1e-3)
        d = np.load(a.cat_acts); meta = d["meta"]; song = meta[:, 0].astype(int)
        U = wl(d["lyrics"].astype(np.float64)) @ Wx[:, :4]; V = wa(d["audio"].astype(np.float64)) @ Wy[:, :4]
        Um, has = song_mean(U, song, song.max() + 1); Vm, _ = song_mean(V, song, song.max() + 1)
        out = {}
        for j in range(4):
            dc = float(np.corrcoef(Um[has, j], Vm[has, j])[0, 1])
            ac = float(np.corrcoef(U[:, j] - Um[song, j], V[:, j] - Vm[song, j])[0, 1])
            out[f"variate{j + 1}"] = {"dc_song_mean_r": dc, "ac_within_song_r": ac,
                                      "dc_share_of_lyrics_var": float(Um[song, j].var() / U[:, j].var()),
                                      "dc_share_of_audio_var": float(Vm[song, j].var() / V[:, j].var())}
        res["frequency_split"] = out; print("frequency_split", json.dumps(out), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp9: graph Fourier transform of the codes
def exp9(a):
    """Graph Fourier transform of crosscoder codes. Nodes = live features; edges = co-activation across training
    songs (cosine of song-mean activations, symmetric kNN). Basis = eigenvectors of the normalized Laplacian, ordered
    by eigenvalue (low = smooth over the co-activation graph = broad, high = sharp = specific). Each held-out song's
    code is transformed and split into equal-size frequency bands. Questions: which band carries genre (top-30 first
    tags, ridge classifier accuracy), Spotify valence/energy and BERT arousal (ridge r)? How concentrated is each
    genre centroid's spectrum? Controls: the same basis with node labels permuted (random graph, same spectrum),
    a random orthonormal basis, and the song-level-null crosscoder's own graph."""
    import torch
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import laplacian
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.preprocessing import StandardScaler
    from analyze import load_model
    from train import load
    rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}; n_s = max(rows) + 1
    Wb, bb = bert_readout(a.bert)
    res = {}
    for pair in a.pairs:                                   # name:ckpt
        name, ck = pair.split(":")
        c = torch.load(ck, map_location="cpu"); X, meta, split, _ = load(a.acts, c["min_words"], c["split_seed"], c.get("artist_split"))
        song = meta[:, 0].astype(int); m, _ = load_model(ck); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m = m.to(dev)
        F_ = []
        with torch.no_grad():
            for i in range(0, len(song), 8192):
                F_.append(m.encode([torch.tensor(X["lyrics"][i:i + 8192], device=dev), torch.tensor(X["audio"][i:i + 8192], device=dev)]).cpu().numpy())
        Fs, has = song_mean(np.concatenate(F_), song, n_s); Ls, _ = song_mean(X["lyrics"], song, n_s)
        ss = np.full(n_s, -1); ss[song] = split; tr, te = np.where(has & (ss == 0))[0], np.where(has & (ss == 2))[0]
        live = (Fs[tr] > 0).sum(0) >= 20; Fs = Fs[:, live].astype(np.float64); n = Fs.shape[1]
        sc = StandardScaler().fit(Fs[tr]); Z = sc.transform(Fs)
        A = Z[tr] / (np.linalg.norm(Z[tr], axis=0) + 1e-12); C = np.clip(A.T @ A, 0, None); np.fill_diagonal(C, 0)
        k = a.knn; idx = np.argsort(-C, 1)[:, :k]; Wg = np.zeros_like(C)
        np.put_along_axis(Wg, idx, np.take_along_axis(C, idx, 1), 1); Wg = np.maximum(Wg, Wg.T)
        Lap = laplacian(csr_matrix(Wg), normed=True).toarray(); lam, U = np.linalg.eigh(Lap)
        rng = np.random.default_rng(0)
        bases = {"graph": U, "graph_nodes_permuted": U[rng.permutation(n)], "random_orthonormal": np.linalg.qr(rng.standard_normal((n, n)))[0]}
        gen = np.array([(rows[s_]["genres"].split(",")[0].strip() if rows[s_]["genres"] else "none") for s_ in range(n_s)], dtype=object)
        top = sorted(set(gen[tr]), key=lambda g: -(gen[tr] == g).sum())[:30]
        yv = np.array([float(rows[s_]["fused_v"]) for s_ in range(n_s)]); ye = np.array([float(rows[s_]["fused_a"]) for s_ in range(n_s)])
        out = {"n_live": int(n), "knn": k, "eigenvalues_quantiles": np.quantile(lam, [0, .1, .25, .5, .75, .9, 1]).round(3).tolist()}
        bands = np.array_split(np.arange(n), a.bands)
        trg, teg = tr[np.isin(gen[tr], top)], te[np.isin(gen[te], top)]
        for bname, B in bases.items():
            G = Z @ B; row = {"bands": []}
            for bi, ix in enumerate(bands):
                Gb = G[:, ix]
                clf = RidgeClassifierCV(alphas=np.logspace(-1, 4, 6)).fit(Gb[trg], gen[trg].astype(str))
                acc = float((clf.predict(Gb[teg]) == gen[teg].astype(str)).mean())
                rv = ridge_r(Gb[tr], yv[tr], Gb[te], yv[te])[2]; re_ = ridge_r(Gb[tr], ye[tr], Gb[te], ye[te])[2]
                row["bands"].append({"band": bi, "genre_acc": acc, "spotify_valence_r": rv, "spotify_energy_r": re_,
                                     "energy_share": float((G[te][:, ix] ** 2).sum() / (G[te] ** 2).sum())})
            # genre-centroid spectra: fraction of each centroid's energy in its top 5% of components, and in band 0
            conc, low = [], []
            for g in top:
                cg = Z[te[gen[te] == g]].mean(0) - Z[te].mean(0); sp = (cg @ B) ** 2
                conc.append(float(np.sort(sp)[::-1][: max(1, n // 20)].sum() / sp.sum())); low.append(float(sp[bands[0]].sum() / sp.sum()))
            row["genre_centroid_top5pct_energy"] = float(np.mean(conc)); row["genre_centroid_lowband_energy"] = float(np.mean(low))
            row["chance_genre_acc"] = float(max((gen[teg] == g).mean() for g in top))
            out[bname] = row
            print(name, bname, json.dumps(row), flush=True)
        # what the lowest graph modes are: top songs and correlations
        modes = []
        for j in range(1, 6):
            gj = Z[te] @ U[:, j]; o = np.argsort(gj)
            nm = lambda t: f"{rows[int(te[t])]['title']} - {rows[int(te[t])]['artist']}"
            modes.append({"mode": j, "eig": float(lam[j]), "r_valence": float(np.corrcoef(gj, yv[te])[0, 1]), "r_energy": float(np.corrcoef(gj, ye[te])[0, 1]),
                          "low": [nm(t) for t in o[:5]], "high": [nm(t) for t in o[-5:]]})
        out["low_modes"] = modes
        res[name] = out
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp10: one emotion's SAE "engram" and erasure
def exp10(a):
    """Jason's last idea. Music4All Last.fm tags give emotion families (sad, calm, love, dark, energetic, happy;
    regex families built from id_tags.csv into emo_tags.csv). Work in the cross-model space: u = lyrics-side and
    v = audio-side top-d real-pairing canonical variates (song means, artist split).
    For each emotion E:
      engram: a TopK SAE trained only on E-tagged training songs (shared coords (u+v)/2); its m atoms that best
              separate E from non-E songs on validation (AUC) are E's engram; erase = project their decoder span out of
              both u and v.
      LEACE:  for whitened variates, linear concept erasure of a binary concept = remove the class-mean-difference
              direction (fit on train), separately in u and v.
    Measured on held-out songs after erasure: detection AUC of every emotion family (selectivity), cross-model
    canonical correlation (top-10 sum, refit on train), Spotify valence/energy probes, BERT arousal.
    Controls: the same pipelines with E replaced by a random song set of the same size (5 draws); the SAE on a
    size-matched random subset; and erasing m random directions."""
    S = load_songs(a.acts, a.songs, seed=a.split_seed); W, b = bert_readout(a.bert)
    rows = {int(r["song"]): r["id"] for r in csv.DictReader(open(a.songs))}
    tg = {r["id"]: r for r in csv.DictReader(open(a.tags))}; fams = [k for k in next(iter(tg.values())) if k != "id"]
    T = np.array([[int(tg[rows[int(s_)]][f]) if rows[int(s_)] in tg else 0 for f in fams] for s_ in S["ids"]])
    tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
    wl, wa = Whiten(S["L"][tr], a.k), Whiten(S["A"][tr], a.k); X, Y = wl(S["L"]), wa(S["A"])
    Wx, Wy = cca_fit(X[tr], Y[tr], 1e-3); d = a.dshared
    U0, V0 = X @ Wx[:, :d], Y @ Wy[:, :d]; mu_u, sd_u, mu_v, sd_v = U0[tr].mean(0), U0[tr].std(0), V0[tr].mean(0), V0[tr].std(0)
    U0, V0 = (U0 - mu_u) / sd_u, (V0 - mu_v) / sd_v
    ba = S["L"] @ W[1] + b[1]
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression

    def auc(Z, y):
        if y[tr].sum() < 10 or y[te].sum() < 5: return None
        m = LogisticRegression(C=1.0, max_iter=500).fit(Z[tr], y[tr]); return float(roc_auc_score(y[te], m.decision_function(Z[te])))

    def measure(U, V):
        Wu, Wv = cca_fit(U[tr], V[tr], 1e-3); cc = float(np.sum(cca_test(Wu, Wv, U[te], V[te], 10)))
        Zc = np.c_[U, V]
        return {"cca_top10": cc, **{f"auc_{f}": auc(Zc, T[:, j]) for j, f in enumerate(fams)},
                "u_spotify_valence_r": ridge_r(U[tr], S["v"][tr], U[te], S["v"][te])[2],
                "v_spotify_energy_r": ridge_r(V[tr], S["e"][tr], V[te], S["e"][te])[2],
                "u_bert_arousal_r": ridge_r(U[tr], ba[tr], U[te], ba[te])[2]}

    def proj_out(M, D):
        Q = np.linalg.qr(np.atleast_2d(D).T)[0]; return M - (M @ Q) @ Q.T

    def engram(pos_mask, seed):
        Z = (U0 + V0) / 2; trn = tr[pos_mask[tr]]
        Dw, enc, _ = topk_sae(Z[trn], a.sae_f[0], a.topk, seed)
        Cv = enc(Z[va]); yv = pos_mask[va]
        sc = [roc_auc_score(yv, Cv[:, j]) if Cv[:, j].std() > 0 else .5 for j in range(len(Dw))]
        pick = np.argsort(sc)[::-1][: a.m_atoms]
        return Dw[pick], [float(sc[j]) for j in pick], Dw, enc

    res = {"families": fams, "n_tagged": {f: int(T[:, j].sum()) for j, f in enumerate(fams)}, "none": measure(U0, V0)}
    print("none", json.dumps(res["none"]), flush=True)
    rng = np.random.default_rng(0)
    for j, f in enumerate(fams):
        pos = T[:, j].astype(bool)
        if pos[tr].sum() < 100: continue
        out = {"n_train": int(pos[tr].sum())}
        D, scs, Dfull, enc = engram(pos, 0); out["engram_atom_val_auc"] = scs
        # what the engram atoms are: correlations on held-out songs among all songs
        Zte = enc(((U0 + V0) / 2)[te]); lab = []
        for k_, (dvec, sc_) in enumerate(zip(D, scs)):
            jj = int(np.argmax(np.abs(Dfull @ dvec))); f_ = Zte[:, jj]
            lab.append({"auc": sc_, "r_bert_arousal": float(np.corrcoef(f_, ba[te])[0, 1]) if f_.std() > 0 else 0.0,
                        "r_spotify_valence": float(np.corrcoef(f_, S["v"][te])[0, 1]) if f_.std() > 0 else 0.0,
                        "r_spotify_energy": float(np.corrcoef(f_, S["e"][te])[0, 1]) if f_.std() > 0 else 0.0,
                        "top_genres": [g for g, _ in sorted(((g, ((S["genre"][te][f_ > 0] == g).mean() + 1e-9) / ((S["genre"][te] == g).mean() + 1e-9)) for g in np.unique(S["genre"][te]) if (S["genre"][te] == g).sum() >= 30), key=lambda x: -x[1])[:3]]})
        out["engram_atoms"] = lab
        out["engram_erased"] = measure(proj_out(U0, D), proj_out(V0, D))
        du = U0[tr][pos[tr]].mean(0) - U0[tr][~pos[tr]].mean(0); dv = V0[tr][pos[tr]].mean(0) - V0[tr][~pos[tr]].mean(0)
        out["leace_erased"] = measure(proj_out(U0, du), proj_out(V0, dv))
        ctrl_e, ctrl_l, ctrl_r = [], [], []
        for r_ in range(a.draws):
            rp = np.zeros(len(pos), bool)
            for sp in (tr, va, te): rp[rng.choice(sp, int(pos[sp].sum()), replace=False)] = True
            Dr, _, _, _ = engram(rp, r_ + 1); ctrl_e.append(measure(proj_out(U0, Dr), proj_out(V0, Dr)))
            du_r = U0[tr][rp[tr]].mean(0) - U0[tr][~rp[tr]].mean(0); dv_r = V0[tr][rp[tr]].mean(0) - V0[tr][~rp[tr]].mean(0)
            ctrl_l.append(measure(proj_out(U0, du_r), proj_out(V0, dv_r)))
            Rd = rng.standard_normal((a.m_atoms, d)); ctrl_r.append(measure(proj_out(U0, Rd), proj_out(V0, Rd)))
        agg = lambda L: {k_: (float(np.mean([x[k_] for x in L if x[k_] is not None])) if any(x[k_] is not None for x in L) else None) for k_ in L[0]}
        out["control_engram_random_songs"] = agg(ctrl_e); out["control_leace_random_songs"] = agg(ctrl_l); out["control_random_dirs"] = agg(ctrl_r)
        res[f] = out
        print(f, json.dumps({k_: v_ for k_, v_ in out.items() if k_ != "engram_atoms"}), flush=True)
        print(f, "atoms", json.dumps(lab), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp11: the LEACE emotion directions, in depth
def exp11(a):
    """Deeper tests of the round-10 finding (one LEACE direction per emotion tag in the cross-model CCA space).
    Per split seed (artist splits), in the top-d canonical variates u (lyrics) and v (audio), standardized:
      1. erasure: cross-model CCA drop for each emotion vs (a) random songs of the same size and (b) random songs with
         the same first-genre distribution (genre-matched null), and again with genre one-hots regressed out first;
      2. distinctness: cosines between emotion directions; R2 of each direction from BERT's V/A readout and Spotify
         V/E regression directions;
      3. cross-model alignment: canonical coordinates are paired, so cos(d_u, d_v) asks whether an emotion sits on
         the same shared axis in both models; zero-shot transfer: classifier fit on u (lyrics) of train songs scored
         on v (audio) of test songs (and the reverse); controls: random-song and genre-matched directions;
      4. one-sided erasure: erase from u only; does v still detect it, and how much CCA is lost;
      5. human study: catalogue study songs projected on each direction (lyrics side, audio side) vs human V/A."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    rows_id = {int(r["song"]): r["id"] for r in csv.DictReader(open(a.songs))}
    tg = {r["id"]: r for r in csv.DictReader(open(a.tags))}; fams = [k for k in next(iter(tg.values())) if k not in ("id", "year", "popularity")]
    Wb, bb = bert_readout(a.bert); res = {"families": fams, "seeds": {}, "match_by": a.match_by}
    for seed in a.seeds_split:
        S = load_songs(a.acts, a.songs, seed=seed)
        T = np.array([[int(tg[rows_id[int(s_)]][f]) if rows_id[int(s_)] in tg else 0 for f in fams] for s_ in S["ids"]]).astype(bool)
        tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
        wl, wa = Whiten(S["L"][tr], a.k), Whiten(S["A"][tr], a.k); X, Y = wl(S["L"]), wa(S["A"])
        Wx, Wy = cca_fit(X[tr], Y[tr], 1e-3); d = a.dshared
        U, V = X @ Wx[:, :d], Y @ Wy[:, :d]; mu, sdu, mv, sdv = U[tr].mean(0), U[tr].std(0), V[tr].mean(0), V[tr].std(0)
        U, V = (U - mu) / sdu, (V - mv) / sdv
        if a.cat_acts:
            C = load_catalogue(a.cat_acts, a.cat_songs, a.study, S["train_titles"])
            Uc, Vc = ((wl(C["L"]) @ Wx[:, :d]) - mu) / sdu, ((wa(C["A"]) @ Wy[:, :d]) - mv) / sdv
        vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]; OH = onehot(S["genre"], vocab)
        Ug, Vg = residualize(U[tr], OH[tr], U, OH), residualize(V[tr], OH[tr], V, OH)
        if a.ref_acts:                  # other embedding space (CLAP): BERT V/A from the BERT x MERT acts of the same songs
            R_ = load_songs(a.ref_acts, a.songs, seed=seed); pos = {int(x): i for i, x in enumerate(R_["ids"])}
            LB = np.array([R_["L"][pos[int(x)]] if int(x) in pos else R_["L"].mean(0) for x in S["ids"]])
        else: LB = S["L"]
        bv, ba = LB @ Wb[0] + bb[0], LB @ Wb[1] + bb[1]
        reg = lambda Z, y: np.linalg.lstsq(np.c_[Z[tr], np.ones(len(tr))], y[tr], rcond=None)[0][:-1]
        ref = {"bert_valence": reg(U, bv), "bert_arousal": reg(U, ba), "spotify_valence_v": reg(V, S["v"]), "spotify_energy_v": reg(V, S["e"])}
        rng = np.random.default_rng(seed)
        mkey = S["genre"].astype(object)
        if a.match_by != "genre":      # stronger null: same first genre AND decade (AND popularity tercile)
            def g(s_, k_, dflt=""):
                r_ = tg.get(rows_id[int(s_)]); return r_[k_] if r_ and r_.get(k_) else dflt
            yr = np.array([int(float(g(s_, "year", "0")) // 10) for s_ in S["ids"]])
            mkey = np.array([f"{ge}|{y}" for ge, y in zip(S["genre"], yr)], dtype=object)
            if a.match_by == "genre_decade_pop":
                pp = np.array([float(g(s_, "popularity", "0")) for s_ in S["ids"]]); qp = np.quantile(pp[tr], [1 / 3, 2 / 3])
                mkey = np.array([f"{k_}|{t}" for k_, t in zip(mkey, np.digitize(pp, qp))], dtype=object)

        def cca10(A_, B_): Wu, Wv = cca_fit(A_[tr], B_[tr], 1e-3); return float(np.sum(cca_test(Wu, Wv, A_[te], B_[te], 10)))
        def po(M, v_): q = v_ / np.linalg.norm(v_); return M - np.outer(M @ q, q)
        def md(Z, m): return Z[tr][m[tr]].mean(0) - Z[tr][~m[tr]].mean(0)
        def rand_mask(m, genre_matched):
            out = np.zeros(len(m), bool)
            for sp in (tr, va, te):
                if not genre_matched: out[rng.choice(sp, int(m[sp].sum()), replace=False)] = True; continue
                for g_ in np.unique(mkey[sp][m[sp]]):
                    need = int((mkey[sp][m[sp]] == g_).sum()); pool = sp[(mkey[sp] == g_) & ~m[sp]]
                    if len(pool): out[rng.choice(pool, min(need, len(pool)), replace=False)] = True
            return out
        def xfer(m, A_, B_):     # fit on A_ (train), score B_ (test)
            if m[te].sum() < 5: return None
            clf = LogisticRegression(max_iter=500).fit(A_[tr], m[tr]); return float(roc_auc_score(m[te], clf.decision_function(B_[te])))
        def auc(Z, m): return xfer(m, Z, Z)
        base = {"cca": cca10(U, V), "cca_genre_removed": cca10(Ug, Vg)}
        out = {"base": base, "emotions": {}}
        dirs_u, dirs_v = {}, {}
        for j, f in enumerate(fams):
            m = T[:, j]; du, dv = md(U, m), md(V, m); dirs_u[f], dirs_v[f] = du, dv
            e = {"n": int(m.sum()),
                 "cca_drop": base["cca"] - cca10(po(U, du), po(V, dv)),
                 "cca_drop_genre_removed": base["cca_genre_removed"] - cca10(po(Ug, md(Ug, m)), po(Vg, md(Vg, m))),
                 "cca_drop_lyrics_side_only": base["cca"] - cca10(po(U, du), V),
                 "auc_v_after_u_only_erasure": auc(V, m), "auc_u": auc(U, m), "auc_v": auc(V, m),
                 "cos_u_v": float(du @ dv / np.linalg.norm(du) / np.linalg.norm(dv)),
                 "xfer_lyrics_to_audio": xfer(m, U, V), "xfer_audio_to_lyrics": xfer(m, V, U),
                 "xfer_genre_removed_l2a": xfer(m, Ug, Vg),
                 "cos_with_refs": {k_: float(du @ r_ / np.linalg.norm(du) / np.linalg.norm(r_)) if k_.startswith("bert") else
                                   float(dv @ r_ / np.linalg.norm(dv) / np.linalg.norm(r_)) for k_, r_ in ref.items()},
                 "human": {} if not a.cat_acts else {f"{side}_{h}": float(np.corrcoef(Zc @ dd, C[hk])[0, 1]) for side, Zc, dd in [("lyr", Uc, du), ("aud", Vc, dv)]
                           for h, hk in [("valence", "hv"), ("arousal", "ha")]}}
            ctl = {"random": [], "genre_matched": []}
            for kind in ctl:
                for _ in range(a.draws):
                    r_ = rand_mask(m, kind == "genre_matched"); ru, rv = md(U, r_), md(V, r_)
                    ctl[kind].append({"cca_drop": base["cca"] - cca10(po(U, ru), po(V, rv)),
                                      "cca_drop_genre_removed": base["cca_genre_removed"] - cca10(po(Ug, md(Ug, r_)), po(Vg, md(Vg, r_))),
                                      "cos_u_v": float(ru @ rv / np.linalg.norm(ru) / np.linalg.norm(rv)),
                                      "xfer_lyrics_to_audio": xfer(r_, U, V), "xfer_genre_removed_l2a": xfer(r_, Ug, Vg)})
            e["controls"] = {k_: {kk: [float(np.mean([x[kk] for x in v_ if x[kk] is not None] or [np.nan])), float(np.std([x[kk] for x in v_ if x[kk] is not None] or [np.nan]))] for kk in v_[0]} for k_, v_ in ctl.items()}
            out["emotions"][f] = e
            print(seed, f, json.dumps(e), flush=True)
        out["cos_between_emotions_u"] = {f"{f1}|{f2}": round(float(dirs_u[f1] @ dirs_u[f2] / np.linalg.norm(dirs_u[f1]) / np.linalg.norm(dirs_u[f2])), 3)
                                         for i1, f1 in enumerate(fams) for f2 in fams[i1 + 1:]}
        out["cos_between_emotions_v"] = {f"{f1}|{f2}": round(float(dirs_v[f1] @ dirs_v[f2] / np.linalg.norm(dirs_v[f1]) / np.linalg.norm(dirs_v[f2])), 3)
                                         for i1, f1 in enumerate(fams) for f2 in fams[i1 + 1:]}
        print(seed, "cos_u", json.dumps(out["cos_between_emotions_u"]), flush=True)
        res["seeds"][str(seed)] = out
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp12: label-free discovery of shared axes
def exp12(a):
    """Discover shared lyrics-audio axes without labels, then name them afterwards. Song means; genre (top-30 first
    tags), release decade and popularity regressed out of both models; artist split; whiten; CCA on real pairs.
    For each of the top components: held-out canonical correlation vs a CCA fit on matched pairs of *different*
    songs (same genre + decade + popularity tercile, different artist; tests whether the axis is about the song
    itself or about its covariate cell), on 2 split seeds with component matching across seeds.
    Naming (post hoc, held-out songs): Last.fm tags most enriched at each end (tags with >= 40 test songs),
    correlations with BERT V/A and Spotify valence/energy/danceability/acousticness-free metadata, and top songs."""
    import re
    tags = {r["id"]: [t.strip() for t in r["tags"].split(",") if t.strip()] for r in csv.DictReader(open(a.tag_tsv), delimiter="\t")}
    md = {r["id"]: r for r in csv.DictReader(open(a.meta_tsv), delimiter="\t")}
    rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}
    Wb, bb = bert_readout(a.bert); res = {}
    comps_by_seed = {}
    for seed in a.seeds_split:
        S = load_songs(a.acts, a.songs, seed=seed); tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
        ids = [rows[int(s_)]["id"] for s_ in S["ids"]]
        fget = lambda k_, dflt=0.0: np.array([float(md[i][k_]) if i in md and md[i][k_] not in ("", None) else dflt for i in ids])
        year, pop = fget("release", 2000), fget("popularity", 0)
        vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]
        dec = (year // 10).astype(int); dvoc = sorted(set(dec[tr]))
        Cv = np.c_[onehot(S["genre"], vocab), onehot(dec, dvoc), pop]
        Lr, Ar = residualize(S["L"][tr], Cv[tr], S["L"], Cv), residualize(S["A"][tr], Cv[tr], S["A"], Cv)
        wl, wa = Whiten(Lr[tr], a.k), Whiten(Ar[tr], a.k); X, Y = wl(Lr), wa(Ar)
        Wx, Wy = cca_fit(X[tr], Y[tr], 1e-2); K = a.ncomp
        real = cca_test(Wx, Wy, X[te], Y[te], K)
        qp = np.quantile(pop[tr], [1 / 3, 2 / 3]); key = np.array([f"{g}|{d}|{t}" for g, d, t in zip(S["genre"], dec, np.digitize(pop, qp))])
        kid = {k_: i for i, k_ in enumerate(np.unique(key))}; grp = np.array([kid[k_] for k_ in key])
        ptr = partners(tr, grp, S["art"], np.random.default_rng(0)); pte = partners(te, grp, S["art"], np.random.default_rng(1))
        ok, ok2 = ptr >= 0, pte >= 0
        Mx, My = cca_fit(X[ptr[ok]], Y[tr][ok], 1e-2); matched = cca_test(Mx, My, X[pte[ok2]], Y[te][ok2], K)
        # real-pair components evaluated on matched pairs (does the axis survive swapping in another song of the same cell?)
        real_on_matched = cca_test(Wx, Wy, X[pte[ok2]], Y[te][ok2], K)
        U, V = X @ Wx[:, :K], Y @ Wy[:, :K]; Z = (U / U[tr].std(0) + V / V[tr].std(0)) / 2
        comps_by_seed[seed] = Wx[:, :K]
        bv, ba = S["L"] @ Wb[0] + bb[0], S["L"] @ Wb[1] + bb[1]
        meta_cols = {"spotify_valence": S["v"], "spotify_energy": S["e"], "danceability": fget("danceability"), "tempo": fget("tempo"),
                     "mode_major": fget("mode"), "bert_valence": bv, "bert_arousal": ba, "year": year, "popularity": pop}
        tcount = defaultdict(int)
        for i in te:
            for t in set(tags.get(ids[i], [])): tcount[t] += 1
        vocab_t = [t for t, c in tcount.items() if c >= 40]
        tmat = np.array([[t in set(tags.get(ids[i], [])) for t in vocab_t] for i in te])
        comps = []
        for j in range(K):
            z = Z[te, j]; o = np.argsort(z); n5 = max(20, len(te) // 20); lo, hi = o[:n5], o[-n5:]
            base = tmat.mean(0) + 1e-3
            def enr(sel): r_ = (tmat[sel].mean(0) + 1e-3) / base; best = np.argsort(-r_)[:8]; return [[vocab_t[b_], round(float(r_[b_]), 1)] for b_ in best if tmat[sel][:, b_].sum() >= 4]
            nm = lambda i: f"{rows[int(S['ids'][te][i])]['title']} - {rows[int(S['ids'][te][i])]['artist']}"
            comps.append({"comp": j + 1, "heldout_r": real[j], "matched_pair_cca_r": matched[j], "real_axis_on_matched_pairs_r": real_on_matched[j],
                          "corr": {k_: round(float(np.corrcoef(z, v_[te])[0, 1]), 3) for k_, v_ in meta_cols.items()},
                          "low_tags": enr(lo), "high_tags": enr(hi), "low_songs": [nm(i) for i in lo[:6]], "high_songs": [nm(i) for i in hi[-6:]]})
            print(seed, json.dumps(comps[-1]), flush=True)
        res[str(seed)] = {"heldout_r": np.round(real, 3).tolist(), "matched_r": np.round(matched, 3).tolist(),
                          "real_axis_on_matched": np.round(real_on_matched, 3).tolist(), "components": comps}
    if len(comps_by_seed) == 2:   # stability: principal angles between seeds' lyrics-side subspaces, per component
        A_, B_ = list(comps_by_seed.values())
        res["seed_match_abs_cos"] = np.round(np.abs((A_ / np.linalg.norm(A_, axis=0)).T @ (B_ / np.linalg.norm(B_, axis=0))).max(1), 3).tolist()
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp13: UMAP + HDBSCAN candidate concepts
MOOD_TAGS = {"sad", "happy", "chill", "chillout", "mellow", "melancholic", "melancholy", "love", "romantic", "dark",
             "energetic", "party", "relaxing", "calm", "upbeat", "uplifting", "aggressive", "angry", "depressing",
             "dreamy", "atmospheric", "epic", "beautiful", "sexy", "fun", "feel good", "summer", "nostalgic", "night",
             "emotional", "heartbreak", "breakup", "love songs", "peaceful", "haunting", "catchy", "groovy"}


def exp13(a):
    """Unsupervised candidate concepts. Shared space as in exp12 (genre + decade + popularity regressed out, artist
    split, CCA on real pairs, top-d canonical variates; Z = mean of the standardized lyrics and audio sides).
    UMAP (10-d) on Z of training songs, HDBSCAN clusters. Held-out songs are assigned with a kNN on Z, and separately
    from the lyrics side only (u) and the audio side only (v); per-cluster agreement (Cohen kappa) between the
    lyrics-only and audio-only assignment is the cross-model test. Nulls: the same pipeline with CCA fit on
    (i) random partner songs and (ii) matched different-song pairs (genre + decade + popularity tercile).
    Stability: a second UMAP seed (ARI on held-out assignments) and a second split. Naming: enriched tags (all, and
    mood tags only), metadata correlations, songs nearest the cluster centre."""
    import umap
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score, cohen_kappa_score
    from sklearn.neighbors import KNeighborsClassifier
    tags = {r["id"]: set(t.strip() for t in r["tags"].split(",") if t.strip()) for r in csv.DictReader(open(a.tag_tsv), delimiter="\t")}
    md = {r["id"]: r for r in csv.DictReader(open(a.meta_tsv), delimiter="\t")}
    rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}
    Wb, bb = bert_readout(a.bert); res = {}
    for seed in a.seeds_split:
        S = load_songs(a.acts, a.songs, seed=seed); tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
        ids = [rows[int(s_)]["id"] for s_ in S["ids"]]
        fget = lambda k_, dflt=0.0: np.array([float(md[i][k_]) if i in md and md[i][k_] not in ("", None) else dflt for i in ids])
        year, pop = fget("release", 2000), fget("popularity", 0)
        vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]
        dec = (year // 10).astype(int); dvoc = sorted(set(dec[tr]))
        Cv = np.c_[onehot(S["genre"], vocab), onehot(dec, dvoc), pop]
        Lr, Ar = residualize(S["L"][tr], Cv[tr], S["L"], Cv), residualize(S["A"][tr], Cv[tr], S["A"], Cv)
        wl, wa = Whiten(Lr[tr], a.k), Whiten(Ar[tr], a.k); X, Y = wl(Lr), wa(Ar)
        qp = np.quantile(pop[tr], [1 / 3, 2 / 3]); key = np.array([f"{g}|{d}|{t}" for g, d, t in zip(S["genre"], dec, np.digitize(pop, qp))])
        kid = {k_: i for i, k_ in enumerate(np.unique(key))}; grp = np.array([kid[k_] for k_ in key])
        bv, ba = S["L"] @ Wb[0] + bb[0], S["L"] @ Wb[1] + bb[1]
        meta_cols = {"spotify_valence": S["v"], "spotify_energy": S["e"], "danceability": fget("danceability"),
                     "bert_valence": bv, "bert_arousal": ba, "year": year}
        out_seed = {}
        for variant in ["real", "matched_null", "random_null"]:
            if variant == "real": Wx, Wy = cca_fit(X[tr], Y[tr], 1e-2)
            else:
                ptr = partners(tr, grp if variant == "matched_null" else None, S["art"], np.random.default_rng(0)); ok = ptr >= 0
                Wx, Wy = cca_fit(X[ptr[ok]], Y[tr][ok], 1e-2)
            d = a.dshared; U, V = X @ Wx[:, :d], Y @ Wy[:, :d]; U, V = U / U[tr].std(0), V / V[tr].std(0); Z = (U + V) / 2
            sub = np.random.default_rng(0).choice(tr, min(a.umap_n, len(tr)), replace=False)
            labs = {}
            for us in (0, 1):
                emb = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0, random_state=us).fit_transform(Z[sub])
                cl = HDBSCAN(min_cluster_size=a.min_cluster).fit_predict(emb); labs[us] = cl
            cl = labs[0]; keep = cl >= 0; ncl = int(cl.max() + 1)
            knn = KNeighborsClassifier(25).fit(Z[sub][keep], cl[keep])
            pz, pu, pv = knn.predict(Z[te]), knn.predict(U[te]), knn.predict(V[te])
            knn1 = KNeighborsClassifier(25).fit(Z[sub][labs[1] >= 0], labs[1][labs[1] >= 0])
            row = {"n_clusters": ncl, "noise_frac": float((cl < 0).mean()), "umap_seed_ari_heldout": float(adjusted_rand_score(pz, knn1.predict(Z[te]))),
                   "lyrics_vs_audio_ari": float(adjusted_rand_score(pu, pv)), "lyrics_vs_audio_kappa": float(cohen_kappa_score(pu, pv)), "clusters": []}
            if variant == "real":
                tt = [tags.get(ids[i], set()) for i in te]; cnt = defaultdict(int)
                for t_ in tt:
                    for x in t_: cnt[x] += 1
                vt = [t for t, c in cnt.items() if c >= 40]; T = np.array([[t in t_ for t in vt] for t_ in tt]); base = T.mean(0) + 1e-3
                for c in range(ncl):
                    m = pz == c
                    if m.sum() < 20: continue
                    ku = float(cohen_kappa_score(pu == c, pv == c))
                    r_ = (T[m].mean(0) + 1e-3) / base; top = [vt[j] for j in np.argsort(-r_) if T[m][:, j].sum() >= 5][:8]
                    mood = [vt[j] for j in np.argsort(-r_) if vt[j] in MOOD_TAGS and T[m][:, j].sum() >= 5 and r_[j] > 1.3][:5]
                    cen = Z[te][m].mean(0); near = np.argsort(((Z[te] - cen) ** 2).sum(1))[:6]
                    row["clusters"].append({"cluster": c, "n_test": int(m.sum()), "kappa_lyrics_vs_audio": ku,
                                            "top_tags": top, "mood_tags": mood,
                                            "mean_z": {k_: round(float((v_[te][m].mean() - v_[te].mean()) / v_[te].std()), 2) for k_, v_ in meta_cols.items()},
                                            "songs": [f"{rows[int(S['ids'][te][i])]['title']} - {rows[int(S['ids'][te][i])]['artist']}" for i in near]})
                    print(seed, "cluster", json.dumps(row["clusters"][-1]), flush=True)
            out_seed[variant] = row
            print(seed, variant, json.dumps({k_: v_ for k_, v_ in row.items() if k_ != "clusters"}), flush=True)
        res[str(seed)] = out_seed
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp14: irreducible 2-D feature, circumplex order, congruence
def circ_corr(a1, a2):
    """Fisher-Lee circular-circular correlation (invariant to rotating either variable)."""
    n = len(a1); num, d1, d2 = 0.0, 0.0, 0.0
    for i in range(n):
        for j in range(i + 1, n):
            num += np.sin(a1[i] - a1[j]) * np.sin(a2[i] - a2[j]); d1 += np.sin(a1[i] - a1[j]) ** 2; d2 += np.sin(a2[i] - a2[j]) ** 2
    return num / np.sqrt(d1 * d2)


def exp14(a):
    """Lit-review directions 1 and 2.
    (1a) Irreducibility of the shared emotion plane (mood-pair CCA variates 1-2, genre removed, as exp4): over all
         rotations, the minimum binned mutual information between the two coordinates (Engels-style separability;
         low = splits into independent 1-D parts) and the best 'mixture index' (fraction of songs lying near one
         rotated axis, |other| < 0.1 sd). Nulls: the genre-only-pair plane, random 2-D planes of the shared space,
         and a Gaussian with the same covariance.
    (1b) Circumplex order: angles of the six Last.fm emotion directions inside that plane (mean differences, as
         exp11) vs reference angles from (i) the tagged songs' mean Spotify (valence, energy), metadata independent of
         both embeddings, and (ii) their mean BERT (valence, arousal). Fisher-Lee circular correlation, max over
         reflection; exact permutation null over the 720 label orders.
    (2)  Congruence: held-out songs split by whether lyric valence (BERT) and audio valence (Spotify) agree (both top
         or both bottom tercile) or disagree (opposite extreme terciles). Score the mood-pair CCA variates and the
         lyrics->audio transfer of the happy and dark directions on each group, vs size-matched random groups and an
         energy-matched random group."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import itertools
    S = load_songs(a.acts, a.songs, seed=a.split_seed); W, b = bert_readout(a.bert)
    rows_id = {int(r["song"]): r["id"] for r in csv.DictReader(open(a.songs))}
    tg = {r["id"]: r for r in csv.DictReader(open(a.tags))}; fams = [k for k in next(iter(tg.values())) if k not in ("id", "year", "popularity")]
    T = np.array([[int(tg[rows_id[int(s_)]][f]) if rows_id[int(s_)] in tg else 0 for f in fams] for s_ in S["ids"]]).astype(bool)
    tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
    vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]; OH = onehot(S["genre"], vocab)
    Lr, Ar = residualize(S["L"][tr], OH[tr], S["L"], OH), residualize(S["A"][tr], OH[tr], S["A"], OH)
    wl, wa = Whiten(Lr[tr], a.k), Whiten(Ar[tr], a.k); X, Y = wl(Lr), wa(Ar)
    full = np.array(["|".join(sorted(t.strip() for t in g.split(","))) for g in S["genres_all"]])
    fv = {g: i for i, g in enumerate(np.unique(full))}; GF = np.array([fv[g] for g in full])
    bv, ba = S["L"] @ W[0] + b[0], S["L"] @ W[1] + b[1]
    q1, q2 = np.quantile(bv[tr], [.2, .4, .6, .8]), np.quantile(ba[tr], [.2, .4, .6, .8])
    planes = {}
    for nm, grp in [("mood_pairs", GF * 25 + np.digitize(bv, q1) * 5 + np.digitize(ba, q2)), ("genre_only_pairs", GF)]:
        ptr = partners(tr, grp, S["art"], np.random.default_rng(0)); ok = ptr >= 0
        Wx, Wy = cca_fit(X[ptr[ok]], Y[tr][ok], 0.1)
        U, V = X @ Wx[:, :8], Y @ Wy[:, :8]; U, V = U / U[tr].std(0), V / V[tr].std(0); planes[nm] = (U, V)
    res = {}
    # (1a)
    def sep(P):
        P = (P - P.mean(0)) / P.std(0); best_mi, best_mix = 9, 0
        for th in np.linspace(0, np.pi / 2, 46):
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); Q = P @ R
            h, _, _ = np.histogram2d(Q[:, 0], Q[:, 1], bins=20); p_ = h / h.sum(); px, py = p_.sum(1), p_.sum(0)
            nz = p_ > 0; mi = float((p_[nz] * np.log(p_[nz] / (px[:, None] * py[None])[nz])).sum())
            mix = float(((np.abs(Q[:, 0]) < .1) | (np.abs(Q[:, 1]) < .1)).mean())
            best_mi, best_mix = min(best_mi, mi), max(best_mix, mix)
        return {"min_mi_over_rotations": best_mi, "max_mixture_index": best_mix}
    rng = np.random.default_rng(0); out = {}
    for nm, (U, V) in planes.items():
        Zp = ((U + V) / 2)[te][:, :2]; out[nm] = sep(Zp)
    Ur, Vr = planes["mood_pairs"]; Zall = ((Ur + Vr) / 2)[te]
    rp = [sep(Zall @ np.linalg.qr(rng.standard_normal((8, 2)))[0]) for _ in range(20)]
    out["random_planes_mean"] = {k_: float(np.mean([x[k_] for x in rp])) for k_ in rp[0]}
    G = rng.multivariate_normal(np.zeros(2), np.cov(Zall[:, :2].T), len(te)); out["gaussian_same_cov"] = sep(G)
    res["irreducibility"] = out; print("irreducibility", json.dumps(out), flush=True)
    # (1b)
    U, V = planes["mood_pairs"]; Zp = ((U + V) / 2)[:, :2]
    ang = np.array([np.arctan2(*(Zp[tr][T[tr, j]].mean(0) - Zp[tr].mean(0))[::-1]) for j in range(len(fams))])
    refs = {"spotify_valence_energy": np.c_[S["v"], S["e"]], "bert_valence_arousal": np.c_[bv, ba]}
    cb = {}
    for rn, R_ in refs.items():
        Rz = (R_ - R_[tr].mean(0)) / R_[tr].std(0)
        rang = np.array([np.arctan2(*(Rz[tr][T[tr, j]].mean(0))[::-1]) for j in range(len(fams))])
        stat = max(circ_corr(ang, rang), circ_corr(-ang, rang))
        null = [max(circ_corr(ang[list(pm)], rang), circ_corr(-ang[list(pm)], rang)) for pm in itertools.permutations(range(len(fams)))]
        cb[rn] = {"circ_corr": float(stat), "perm_p": float(np.mean(np.array(null) >= stat - 1e-12)),
                  "plane_angles_deg": dict(zip(fams, np.degrees(ang).round(0).tolist())), "ref_angles_deg": dict(zip(fams, np.degrees(rang).round(0).tolist()))}
    res["circumplex"] = cb; print("circumplex", json.dumps(cb), flush=True)
    # (2)
    tl, ta = np.quantile(bv[tr], [1 / 3, 2 / 3]), np.quantile(S["v"][tr], [1 / 3, 2 / 3])
    cl, ca = np.digitize(bv, tl), np.digitize(S["v"], ta)
    cl, ca = cl[te], ca[te]
    groups = {"congruent": te[((cl == 0) & (ca == 0)) | ((cl == 2) & (ca == 2))], "incongruent": te[((cl == 0) & (ca == 2)) | ((cl == 2) & (ca == 0))]}
    Wx, Wy = cca_fit(X[tr], Y[tr], 1e-2)                 # real-pair CCA for transfer coordinates
    Ur_, Vr_ = X @ Wx[:, :32], Y @ Wy[:, :32]; Ur_, Vr_ = Ur_ / Ur_[tr].std(0), Vr_ / Vr_[tr].std(0)
    clfs = {f: LogisticRegression(max_iter=500).fit(Ur_[tr], T[tr, fams.index(f)]) for f in ("happy", "dark", "sad", "calm")}
    def score(idx):
        r12 = [float(np.corrcoef(U[idx, j], V[idx, j])[0, 1]) for j in range(2)]
        o = {"n": int(len(idx)), "mood_plane_r_v1_v2": r12, "spotify_energy_mean": float(S["e"][idx].mean())}
        for f, c in clfs.items():
            y = T[idx, fams.index(f)]; o[f"xfer_{f}"] = float(roc_auc_score(y, c.decision_function(Vr_[idx]))) if 5 <= y.sum() < len(y) - 5 else None
        return o
    cg = {k_: score(v_) for k_, v_ in groups.items()}
    for k_, v_ in groups.items():
        rs = [score(rng.choice(te, len(v_), replace=False)) for _ in range(20)]
        cg[f"random_like_{k_}"] = {kk: (np.mean([x[kk] for x in rs if x[kk] is not None], 0).tolist() if rs[0][kk] is not None else None) for kk in rs[0]}
        eb = np.digitize(S["e"], np.quantile(S["e"][te], np.linspace(0, 1, 11)[1:-1])); em = []
        for _ in range(20):
            pick = []
            for bin_ in np.unique(eb[v_]):
                need = int((eb[v_] == bin_).sum()); pool = te[eb[te] == bin_]; pick += list(rng.choice(pool, min(need, len(pool)), replace=False))
            em.append(score(np.array(pick)))
        cg[f"energy_matched_like_{k_}"] = {kk: (np.mean([x[kk] for x in em if x[kk] is not None], 0).tolist() if em[0][kk] is not None else None) for kk in em[0]}
    res["congruence"] = cg; print("congruence", json.dumps(cg), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp16: crosscoder explanations of song choices
def exp16(a):
    """'Why was this song picked?' in the style of feature-level explanations of LLM outputs.
    Songs are encoded with the artist-split dropout crosscoder (song means of feature activations). A pick for a
    held-out query is its nearest held-out song by another artist (cosine of codes). The explanation is the features
    that contribute most to the query.pick dot product, each labeled from its top-activating training songs (enriched
    Last.fm tags, strongest emotion family) and split into lyrics vs audio share (encoder pre-activation from each side).
    Checks: (i) faithfulness: zeroing the top-3 explanation features in the query moves the pick down the ranking more
    than zeroing 3 random co-active features or the 3 largest query features; (ii) label validity: explanation
    labels hit tags shared by query and pick more than random co-active features; (iii) the same pipeline on the
    song-shuffled and genre-matched null crosscoders; (iv) pick quality (shared-tag Jaccard) vs random songs and vs
    raw-embedding cosine."""
    import torch
    from analyze import load_model
    from train import load
    tags = {r["id"]: set(t.strip() for t in r["tags"].split(",") if t.strip()) for r in csv.DictReader(open(a.tag_tsv), delimiter="\t")}
    rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}; n_s = max(rows) + 1
    fam_rows = {r["id"]: r for r in csv.DictReader(open(a.tags))}; fams = [k for k in next(iter(fam_rows.values())) if k not in ("id", "year", "popularity")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(0); res = {}
    for pair in a.pairs:                                   # name:model.pt
        name, path = pair.split(":")
        ck = torch.load(path, map_location="cpu"); X, meta, split, _ = load(a.acts, ck["min_words"], ck["split_seed"], ck.get("artist_split"))
        song = meta[:, 0].astype(int); m, _ = load_model(path); m = m.to(dev)
        F, PL, PA = [], [], []
        with torch.no_grad():
            for i in range(0, len(song), 8192):
                xl = torch.tensor(X["lyrics"][i:i + 8192], device=dev); xa = torch.tensor(X["audio"][i:i + 8192], device=dev)
                F.append(m.encode([xl, xa]).cpu().numpy()); PL.append((xl @ m.W_enc[0]).cpu().numpy()); PA.append((xa @ m.W_enc[1]).cpu().numpy())
        Fs, has = song_mean(np.concatenate(F), song, n_s); Pl, _ = song_mean(np.concatenate(PL), song, n_s); Pa, _ = song_mean(np.concatenate(PA), song, n_s)
        ss = np.full(n_s, -1); ss[song] = split
        ids = np.where(has)[0]; Fs, Pl, Pa, sp = Fs[ids], Pl[ids], Pa[ids], ss[ids]
        mid = [rows[int(i)]["id"] for i in ids]; art = np.array([rows[int(i)]["artist"].strip().lower() for i in ids])
        TG = [tags.get(x, set()) for x in mid]
        T = np.array([[int(fam_rows[x][f]) if x in fam_rows else 0 for f in fams] for x in mid]).astype(bool)
        tr, te = np.where(sp == 0)[0], np.where(sp == 2)[0]
        cnt = defaultdict(int)
        for i in tr:
            for t in TG[i]: cnt[t] += 1
        vt = [t for t, c in cnt.items() if c >= 50]; vi = {t: j for j, t in enumerate(vt)}
        TM = np.zeros((len(ids), len(vt)), bool)
        for i, tt in enumerate(TG):
            for t in tt:
                if t in vi: TM[i, vi[t]] = True
        base = TM[tr].mean(0) + 1e-3
        alive = (Fs[tr] > 0).sum(0) >= 20
        labels = {}
        for f in np.where(alive)[0]:
            top = tr[np.argsort(-Fs[tr, f])[:100]]
            enr = (TM[top].mean(0) + 1e-3) / base; tl = [vt[j] for j in np.argsort(-enr) if TM[top, j].sum() >= 8][:3]
            fr = [(fams[j], float(np.corrcoef(Fs[tr, f], T[tr, j])[0, 1])) for j in range(len(fams))]; fe = max(fr, key=lambda x: abs(x[1]))
            lp, ap = np.clip(Pl[top, f], 0, None).mean(), np.clip(Pa[top, f], 0, None).mean()
            labels[int(f)] = {"tags": tl, "emotion": [fe[0], round(fe[1], 3)], "lyrics_share": float(lp / (lp + ap + 1e-9)),
                              "songs": [f"{rows[int(ids[i])]['title']} - {rows[int(ids[i])]['artist']}" for i in top[:3]]}
        Fn = Fs / (np.linalg.norm(Fs, axis=1, keepdims=True) + 1e-9)
        Q = rng.choice(te, min(a.n_queries, len(te)), replace=False); out = {"n_alive": int(alive.sum()), "n_tags": len(vt)}
        stats = defaultdict(list); cases = []
        for q in Q:
            sim = Fn[te] @ Fn[q]; sim[art[te] == art[q]] = -9; b = te[int(np.argmax(sim))]
            contrib = Fs[q] * Fs[b]; co = np.where(contrib > 0)[0]
            if len(co) < 6: continue
            top3 = co[np.argsort(-contrib[co])[:3]]
            share = float(contrib[top3].sum() / contrib.sum())
            def rank_after(zero):
                fq = Fs[q].copy(); fq[zero] = 0; fq /= np.linalg.norm(fq) + 1e-9
                s2 = Fn[te] @ fq; s2[art[te] == art[q]] = -9; return int((s2 > s2[te == b][0]).sum())
            rnd = rng.choice(co, 3, replace=False); mag = np.argsort(-Fs[q])[:3]
            stats["rank_after_top3"].append(rank_after(top3)); stats["rank_after_random3"].append(rank_after(rnd)); stats["rank_after_magnitude3"].append(rank_after(mag))
            stats["top3_share"].append(share)
            shared = TG[q] & TG[b]
            stats["pick_jaccard"].append(len(shared) / max(1, len(TG[q] | TG[b])))
            r_ = rng.choice(te); stats["random_jaccard"].append(len(TG[q] & TG[r_]) / max(1, len(TG[q] | TG[r_])))
            if shared:
                hit = lambda fs: float(np.mean([bool(set(labels.get(int(f), {"tags": []})["tags"]) & shared) for f in fs]))
                stats["label_hit_top3"].append(hit(top3)); stats["label_hit_random3"].append(hit(rnd))
            stats["lyrics_share_top3"].append(float(np.mean([labels[int(f)]["lyrics_share"] for f in top3 if int(f) in labels] or [np.nan])))
            if len(cases) < a.n_cases:
                cases.append({"query": f"{rows[int(ids[q])]['title']} - {rows[int(ids[q])]['artist']}", "query_tags": sorted(TG[q])[:8],
                              "pick": f"{rows[int(ids[b])]['title']} - {rows[int(ids[b])]['artist']}", "pick_tags": sorted(TG[b])[:8],
                              "because": [{"feature": int(f), "share": round(float(contrib[f] / contrib.sum()), 3), **labels.get(int(f), {})} for f in top3]})
        out["summary"] = {k_: [float(np.nanmean(v_)), float(np.nanmedian(v_))] for k_, v_ in stats.items()}
        out["frac_pick_leaves_top1"] = {k_: float(np.mean(np.array(stats[k_]) > 0)) for k_ in ("rank_after_top3", "rank_after_random3", "rank_after_magnitude3")}
        out["cases"] = cases; res[name] = out
        print(name, json.dumps({k_: v_ for k_, v_ in out.items() if k_ != "cases"}), flush=True)
    # raw-embedding picks for comparison (no crosscoder): cosine on standardized [lyrics, audio] song means
    S = load_songs(a.acts, a.songs); mid = [rows[int(i)]["id"] for i in S["ids"]]; TG = [tags.get(x, set()) for x in mid]
    Z = np.c_[(S["L"] - S["L"].mean(0)) / S["L"].std(0), (S["A"] - S["A"].mean(0)) / S["A"].std(0)]; Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    te = np.where(S["split"] == 2)[0]; jac = []
    for q in rng.choice(te, min(a.n_queries, len(te)), replace=False):
        sim = Z[te] @ Z[q]; sim[S["art"][te] == S["art"][q]] = -9; b = te[int(np.argmax(sim))]; jac.append(len(TG[q] & TG[b]) / max(1, len(TG[q] | TG[b])))
    res["raw_embedding_pick_jaccard"] = float(np.mean(jac))
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp17: more emotions than valence x arousal
MOOD_WORDS = sorted(MOOD_TAGS | {"melancholic", "nostalgic", "dreamy", "romantic", "sensual", "hopeful", "uplifting", "haunting",
    "epic", "peaceful", "relaxing", "upbeat", "party", "fun", "emotional", "heartbreak", "lonely", "bittersweet", "euphoric",
    "intense", "energetic", "chill", "mellow", "sad", "happy", "calm", "love", "melancholy", "depressing", "atmospheric",
    "beautiful", "feel good", "summer", "night", "rainy day", "sleep", "workout", "driving", "psychedelic", "trippy", "quirky",
    "cheerful", "soothing", "inspirational", "inspiring", "powerful", "cool", "weird", "angry", "aggressive", "dark", "sexy",
    "funny", "groovy", "catchy", "smooth", "hypnotic", "ethereal", "angst", "longing", "lust", "anthem", "wistful", "moody",
    "eerie", "creepy", "playful", "triumphant", "dramatic", "tender", "bitter", "rage", "chillout", "love song", "love songs",
    "breakup", "sentimental", "spiritual", "meditative", "mysterious", "sad songs", "happy songs", "loneliness"})


def exp17(a):
    """Decompose the shared emotion space into more emotions. For every Last.fm mood tag with enough songs:
    its lyrics->audio transfer in the genre-removed shared space (as exp11) vs a genre+decade+popularity matched null;
    then the same after projecting the valence x arousal plane out of both sides (lyrics side: BERT V/A readout
    directions; audio side: Spotify valence/energy directions): what survives is shared emotion *beyond* the
    circumplex. Geometry: lyrics-side vs audio-side tag-direction similarity matrices (RSA, vs a label-permutation
    null), dimensionality (participation ratio) of significant tag directions vs matched-null directions, and
    data-driven families by clustering tags on their audio-side directions. Two splits."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from scipy.cluster.hierarchy import linkage, fcluster
    tags = {r["id"]: set(t.strip().lower() for t in r["tags"].split(",") if t.strip()) for r in csv.DictReader(open(a.tag_tsv), delimiter="\t")}
    md_ = {r["id"]: r for r in csv.DictReader(open(a.meta_tsv), delimiter="\t")}
    rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}; Wb, bb = bert_readout(a.bert); res = {}
    for seed in a.seeds_split:
        S = load_songs(a.acts, a.songs, seed=seed); tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
        ids = [rows[int(s_)]["id"] for s_ in S["ids"]]; TG = [tags.get(i, set()) for i in ids]
        words = [w for w in MOOD_WORDS if sum(w in t for t in TG) >= a.min_tag]
        T = np.array([[w in t for w in words] for t in TG])
        fget = lambda k_, d_: np.array([float(md_[i][k_]) if i in md_ and md_[i][k_] not in ("", None) else d_ for i in ids])
        year, pop = fget("release", 2000), fget("popularity", 0); qp = np.quantile(pop[tr], [1 / 3, 2 / 3])
        mkey = np.array([f"{g}|{int(y // 10)}|{t}" for g, y, t in zip(S["genre"], year, np.digitize(pop, qp))], dtype=object)
        wl, wa = Whiten(S["L"][tr], a.k), Whiten(S["A"][tr], a.k); X, Y = wl(S["L"]), wa(S["A"])
        Wx, Wy = cca_fit(X[tr], Y[tr], 1e-3); d = a.dshared
        U, V = X @ Wx[:, :d], Y @ Wy[:, :d]; U, V = (U - U[tr].mean(0)) / U[tr].std(0), (V - V[tr].mean(0)) / V[tr].std(0)
        vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]; OH = onehot(S["genre"], vocab)
        Ug, Vg = residualize(U[tr], OH[tr], U, OH), residualize(V[tr], OH[tr], V, OH)
        bv, ba = S["L"] @ Wb[0] + bb[0], S["L"] @ Wb[1] + bb[1]
        reg = lambda Z, y: np.linalg.lstsq(np.c_[Z[tr], np.ones(len(tr))], y[tr], rcond=None)[0][:-1]
        def po_plane(Z, d1, d2):
            Qm, _ = np.linalg.qr(np.c_[d1, d2]); return Z - (Z @ Qm) @ Qm.T
        Ur = po_plane(Ug, reg(Ug, bv), reg(Ug, ba)); Vr = po_plane(Vg, reg(Vg, S["v"]), reg(Vg, S["e"]))
        rng = np.random.default_rng(seed)
        def rand_mask(m):
            out = np.zeros(len(m), bool)
            for sp in (tr, va, te):
                for g_ in np.unique(mkey[sp][m[sp]]):
                    need = int((mkey[sp][m[sp]] == g_).sum()); pool = sp[(mkey[sp] == g_) & ~m[sp]]
                    if len(pool): out[rng.choice(pool, min(need, len(pool)), replace=False)] = True
            return out
        def xfer(m, A_, B_):
            if m[te].sum() < 5: return np.nan
            clf = LogisticRegression(max_iter=300).fit(A_[tr], m[tr]); return float(roc_auc_score(m[te], clf.decision_function(B_[te])))
        mdir = lambda Z, m: Z[tr][m[tr]].mean(0) - Z[tr][~m[tr]].mean(0)
        per = {}; DU, DV, NU, NV = [], [], [], []
        for j, w in enumerate(words):
            m = T[:, j]; nulls = [rand_mask(m) for _ in range(a.draws)]
            r = {"n": int(m.sum()), "xfer": xfer(m, Ug, Vg), "xfer_null": [xfer(x, Ug, Vg) for x in nulls],
                 "xfer_beyond_va": xfer(m, Ur, Vr), "xfer_beyond_va_null": [xfer(x, Ur, Vr) for x in nulls],
                 "corr": {k_: float(np.corrcoef(m[te], v_[te])[0, 1]) for k_, v_ in [("bert_valence", bv), ("bert_arousal", ba), ("spotify_valence", S["v"]), ("spotify_energy", S["e"])]}}
            for k_ in ("xfer", "xfer_beyond_va"):
                nn_ = np.array(r[k_ + "_null"]); r[k_ + "_null_mean"] = float(np.nanmean(nn_)); r[k_ + "_beats_all_nulls"] = bool(r[k_] > np.nanmax(nn_))
            per[w] = r; DU.append(mdir(Ur, m)); DV.append(mdir(Vr, m)); NU.append(mdir(Ur, nulls[0])); NV.append(mdir(Vr, nulls[0]))
            print(seed, w, json.dumps({k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in r.items() if not k_.endswith("_null")}), flush=True)
        DU, DV, NU, NV = map(np.array, (DU, DV, NU, NV))
        cosm = lambda D: (D / np.linalg.norm(D, axis=1, keepdims=True)) @ (D / np.linalg.norm(D, axis=1, keepdims=True)).T
        iu = np.triu_indices(len(words), 1)
        rsa = float(np.corrcoef(cosm(DU)[iu], cosm(DV)[iu])[0, 1])
        perm = []
        for _ in range(500):
            p_ = rng.permutation(len(words)); perm.append(np.corrcoef(cosm(DU)[iu], cosm(DV)[p_][:, p_][iu])[0, 1])
        rsa_null_dirs = float(np.corrcoef(cosm(NU)[iu], cosm(NV)[iu])[0, 1])
        def pr(D):
            ev = np.linalg.svd(D - D.mean(0), compute_uv=False) ** 2; return float(ev.sum() ** 2 / (ev ** 2).sum())
        sig = [j for j, w in enumerate(words) if per[w]["xfer_beyond_va_beats_all_nulls"]]
        fam = {}
        if len(sig) >= 4:
            Dn = DV[sig] / np.linalg.norm(DV[sig], axis=1, keepdims=True)
            cl = fcluster(linkage(Dn, "average", metric="cosine"), t=a.n_fam, criterion="maxclust")
            for c in np.unique(cl): fam[int(c)] = [words[sig[i]] for i in np.where(cl == c)[0]]
        res[str(seed)] = {"words": words, "per_tag": per,
                          "rsa_lyrics_vs_audio_beyond_va": rsa, "rsa_perm_p": float(np.mean(np.array(perm) >= rsa)), "rsa_matched_null_dirs": rsa_null_dirs,
                          "n_sig_beyond_va": len(sig), "sig_beyond_va": [words[j] for j in sig],
                          "participation_ratio_sig": pr(DV[sig]) if len(sig) > 2 else None, "participation_ratio_null": pr(NV[sig]) if len(sig) > 2 else None,
                          "families_beyond_va": fam}
        print(seed, json.dumps({k_: v_ for k_, v_ in res[str(seed)].items() if k_ not in ("per_tag", "words")}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp18: explaining picks with named emotion directions
def exp18(a):
    """Explain song picks with named emotion directions instead of crosscoder features. Shared space as exp17
    (real-pair CCA, top 32, genre removed). Concepts: valence and arousal (lyrics side: BERT readout; audio side:
    Spotify valence/energy), plus the 8 tags that transfer beyond V/A in round 17. Each concept has a lyrics-side and
    an audio-side unit direction; a song's concept score is (lyrics score + audio score)/2, standardized on train.
    Pick = nearest held-out song by another artist in Z = (U+V)/2. Explanation = concepts with the largest
    z_query * z_pick. Checks: share of the pick's similarity captured by the 10 named directions vs 10 random unit
    directions and vs 10 directions from matched random-song masks (genre+decade+popularity); faithfulness (pick rank
    after projecting out the top-2 concepts vs 2 random named concepts); validity (when the top concept is a tag,
    how often query and pick carry that tag vs random held-out songs; when it is valence/arousal, whether Spotify
    valence/energy of query and pick agree in sign); cross-modal form (query lyrics score x pick audio score)."""
    WORDS = ["beautiful", "chill", "chillout", "epic", "melancholic", "party", "psychedelic", "sexy"]
    tags = {r["id"]: set(t.strip().lower() for t in r["tags"].split(",") if t.strip()) for r in csv.DictReader(open(a.tag_tsv), delimiter="\t")}
    md_ = {r["id"]: r for r in csv.DictReader(open(a.meta_tsv), delimiter="\t")}
    rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}; Wb, bb = bert_readout(a.bert); res = {}
    for seed in a.seeds_split:
        S = load_songs(a.acts, a.songs, seed=seed); tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
        ids = [rows[int(s_)]["id"] for s_ in S["ids"]]; TG = [tags.get(i, set()) for i in ids]
        T = np.array([[w in t for w in WORDS] for t in TG])
        fget = lambda k_, d_: np.array([float(md_[i][k_]) if i in md_ and md_[i][k_] not in ("", None) else d_ for i in ids])
        year, pop = fget("release", 2000), fget("popularity", 0); qp = np.quantile(pop[tr], [1 / 3, 2 / 3])
        mkey = np.array([f"{g}|{int(y // 10)}|{t}" for g, y, t in zip(S["genre"], year, np.digitize(pop, qp))], dtype=object)
        wl, wa = Whiten(S["L"][tr], a.k), Whiten(S["A"][tr], a.k); X, Y = wl(S["L"]), wa(S["A"])
        Wx, Wy = cca_fit(X[tr], Y[tr], 1e-3); d = a.dshared
        U, V = X @ Wx[:, :d], Y @ Wy[:, :d]; U, V = (U - U[tr].mean(0)) / U[tr].std(0), (V - V[tr].mean(0)) / V[tr].std(0)
        vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]; OH = onehot(S["genre"], vocab)
        Ug, Vg = residualize(U[tr], OH[tr], U, OH), residualize(V[tr], OH[tr], V, OH)
        bv, ba = S["L"] @ Wb[0] + bb[0], S["L"] @ Wb[1] + bb[1]
        reg = lambda Z, y: np.linalg.lstsq(np.c_[Z[tr], np.ones(len(tr))], y[tr], rcond=None)[0][:-1]
        mdir = lambda Z, m: Z[tr][m[tr]].mean(0) - Z[tr][~m[tr]].mean(0)
        un = lambda v_: v_ / np.linalg.norm(v_)
        names = ["valence", "arousal"] + WORDS
        DL = [un(reg(Ug, bv)), un(reg(Ug, ba))] + [un(mdir(Ug, T[:, j])) for j in range(len(WORDS))]
        DA = [un(reg(Vg, S["v"])), un(reg(Vg, S["e"]))] + [un(mdir(Vg, T[:, j])) for j in range(len(WORDS))]
        rng = np.random.default_rng(seed)
        def rand_mask(m):
            out = np.zeros(len(m), bool)
            for sp in (tr, va, te):
                for g_ in np.unique(mkey[sp][m[sp]]):
                    need = int((mkey[sp][m[sp]] == g_).sum()); pool = sp[(mkey[sp] == g_) & ~m[sp]]
                    if len(pool): out[rng.choice(pool, min(need, len(pool)), replace=False)] = True
            return out
        mask_for = [bv > np.quantile(bv[tr], .75), ba > np.quantile(ba[tr], .75)] + [T[:, j] for j in range(len(WORDS))]
        nulls = [rand_mask(m) for m in mask_for]
        NL = [un(mdir(Ug, m)) for m in nulls]; NA = [un(mdir(Vg, m)) for m in nulls]
        Z = (Ug + Vg) / 2; Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        def scores(DLs, DAs):
            sl, sa = np.c_[[Ug @ x for x in DLs]].T, np.c_[[Vg @ x for x in DAs]].T
            sl, sa = (sl - sl[tr].mean(0)) / sl[tr].std(0), (sa - sa[tr].mean(0)) / sa[tr].std(0); return sl, sa
        SL, SA = scores(DL, DA); SC = (SL + SA) / 2
        NSL, NSA = scores(NL, NA); NSC = (NSL + NSA) / 2
        Rd = [un(rng.standard_normal(d)) for _ in range(len(names))]; RSL, RSA = scores(Rd, Rd); RSC = (RSL + RSA) / 2
        def share(C, q, b):                     # fraction of z-scored similarity explained by the concept scores
            v_ = C[q] * C[b]; return float(v_.sum() / (np.abs(v_).sum() + 1e-9)), float(np.corrcoef(C[q], C[b])[0, 1])
        Q = rng.choice(te, min(a.n_queries, len(te)), replace=False); st = defaultdict(list); cases = []
        base_tag = T[te].mean(0)
        for q in Q:
            sim = Zn[te] @ Zn[q]; sim[S["art"][te] == S["art"][q]] = -9; bi = int(np.argmax(sim)); b = te[bi]
            for nm, C in [("named", SC), ("matched_null", NSC), ("random_dirs", RSC)]:
                sh, cr = share(C, q, b); st[f"{nm}_signed_share"].append(sh); st[f"{nm}_profile_corr"].append(cr)
            r_ = te[rng.integers(len(te))]; st["named_profile_corr_random_song"].append(share(SC, q, r_)[1])
            con = SC[q] * SC[b]; order = np.argsort(-con); top2 = order[:2]
            def rank_after(cols):
                Qm, _ = np.linalg.qr(np.c_[[ (DL[c] + DA[c]) / 2 for c in cols]].T); Z2 = Z - (Z @ Qm) @ Qm.T
                Z2 = Z2 / np.linalg.norm(Z2, axis=1, keepdims=True); s2 = Z2[te] @ Z2[q]; s2[S["art"][te] == S["art"][q]] = -9
                return int((s2 > s2[bi]).sum())
            st["rank_after_top2"].append(rank_after(top2)); st["rank_after_random2"].append(rank_after(rng.choice(len(names), 2, replace=False)))
            c0 = int(order[0])
            if c0 >= 2:
                j = c0 - 2; st["top_tag_both_carry"].append(float(T[q, j] and T[b, j])); st["top_tag_either_carries"].append(float(T[q, j] or T[b, j]))
                st["top_tag_base_rate"].append(float(base_tag[j]))
            else:
                y = S["v"] if c0 == 0 else S["e"]; mu = y[tr].mean()
                st["va_spotify_sign_agree"].append(float(np.sign(y[q] - mu) == np.sign(y[b] - mu)))
                st["va_spotify_sign_agree_random"].append(float(np.sign(y[q] - mu) == np.sign(y[r_] - mu)))
            st["crossmodal_qlyr_x_paud"].append(float(np.corrcoef(SL[q], SA[b])[0, 1]))
            if len(cases) < a.n_cases:
                cases.append({"query": f"{rows[int(S['ids'][q])]['title']} - {rows[int(S['ids'][q])]['artist']}", "query_tags": sorted(TG[q])[:6],
                              "pick": f"{rows[int(S['ids'][b])]['title']} - {rows[int(S['ids'][b])]['artist']}", "pick_tags": sorted(TG[b])[:6],
                              "because": [{"concept": names[c], "query_z": round(float(SC[q, c]), 2), "pick_z": round(float(SC[b, c]), 2),
                                           "query_lyrics_z": round(float(SL[q, c]), 2), "pick_audio_z": round(float(SA[b, c]), 2)} for c in order[:3]],
                              "against": [{"concept": names[c], "query_z": round(float(SC[q, c]), 2), "pick_z": round(float(SC[b, c]), 2)} for c in order[-1:]]})
        res[str(seed)] = {"summary": {k_: [float(np.nanmean(v_)), float(np.nanmedian(v_)), len(v_)] for k_, v_ in st.items()}, "cases": cases}
        print(seed, json.dumps(res[str(seed)]["summary"]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp19: frozen confirmatory checks (review 2026-12-16)
def exp19(a):
    """Three checks recommended by the independent review, analysis fixed before running (2026-12-17):
    CHECK 1, fresh artist split (seed 2027, never used before): headline numbers with 95% CIs from 1000 bootstraps
      over held-out artists. (a) audio predicts BERT's V/A readout beyond first genre + Spotify energy (held-out R2;
      baseline: 100 random lyrics-whitened directions as targets). (b) genre-removed real-pair CCA held-out r1..r3 vs
      CCA on genre+decade+popularity matched different-song pairs. (c) zero-shot lyrics->audio transfer AUC of the six
      tag directions (genre removed) vs 50 genre+decade+popularity matched random-song masks.
    CHECK 2, stricter transfer null (seeds 2027 and 42): null masks matched on the FULL genre tag set + decade +
      popularity tercile, 50 draws; and a mood-tagged-only variant (train and test restricted to songs carrying any of
      the six mood families, nulls drawn inside that pool with the same matching).
    CHECK 3, human-study baselines (83 songs; seed 2027 space, not genre-removed, as round 11): r of the sad / calm /
      happy / energetic directions (lyrics and audio side) with human valence and arousal, with bootstrap CIs, placed in
      the distribution of 1000 random unit directions and of 50 matched-null directions per tag; plain probes: MERT
      Spotify-energy ridge probe, BERT arousal/valence readouts."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    rows_id = {int(r["song"]): r["id"] for r in csv.DictReader(open(a.songs))}
    tg = {r["id"]: r for r in csv.DictReader(open(a.tags))}; fams = ["sad", "happy", "calm", "love", "dark", "energetic"]
    Wb, bb = bert_readout(a.bert); res = {"frozen_spec": exp19.__doc__}
    for seed in a.seeds_split:
        S = load_songs(a.acts, a.songs, seed=seed); tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
        ids = [rows_id[int(s_)] for s_ in S["ids"]]
        T = np.array([[int(tg[i][f]) if i in tg else 0 for f in fams] for i in ids]).astype(bool)
        g = lambda i, k_, d_: float(tg[i][k_]) if i in tg and tg[i].get(k_) not in ("", None) else d_
        yr = np.array([int(g(i, "year", 0) // 10) for i in ids]); pop = np.array([g(i, "popularity", 0) for i in ids])
        pt = np.digitize(pop, np.quantile(pop[tr], [1 / 3, 2 / 3]))
        full = np.array(["|".join(sorted(t.strip() for t in x.split(","))) for x in S["genres_all"]])
        key1 = np.array([f"{ge}|{y}|{p}" for ge, y, p in zip(S["genre"], yr, pt)], dtype=object)
        keyF = np.array([f"{ge}|{y}|{p}" for ge, y, p in zip(full, yr, pt)], dtype=object)
        rng = np.random.default_rng(seed); out = {}
        wl, wa = Whiten(S["L"][tr], a.k), Whiten(S["A"][tr], a.k); X, Y = wl(S["L"]), wa(S["A"])
        vocab = sorted(np.unique(S["genre"][tr]), key=lambda x: -(S["genre"][tr] == x).sum())[:30]; OH = onehot(S["genre"], vocab)
        tea = S["art"][te]; uart = np.unique(tea); art_ix = {x: np.where(tea == x)[0] for x in uart}
        def boot(stat, nb=1000):
            vals = []
            for _ in range(nb):
                pick = np.concatenate([art_ix[x] for x in rng.choice(uart, len(uart))]); v_ = stat(pick)
                if v_ is not None and np.isfinite(v_): vals.append(v_)
            return [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]
        Wx, Wy = cca_fit(X[tr], Y[tr], 1e-3); d = a.dshared
        U, V = X @ Wx[:, :d], Y @ Wy[:, :d]; mu, sdu, mv, sdv = U[tr].mean(0), U[tr].std(0), V[tr].mean(0), V[tr].std(0)
        U, V = (U - mu) / sdu, (V - mv) / sdv
        Ug, Vg = residualize(U[tr], OH[tr], U, OH), residualize(V[tr], OH[tr], V, OH)
        bv, ba = S["L"] @ Wb[0] + bb[0], S["L"] @ Wb[1] + bb[1]
        mdir = lambda Z, m: Z[tr][m[tr]].mean(0) - Z[tr][~m[tr]].mean(0)
        def rand_mask(m, key, pool_mask=None):
            o = np.zeros(len(m), bool); ok = np.ones(len(m), bool) if pool_mask is None else pool_mask
            for sp in (tr, va, te):
                for k_ in np.unique(key[sp][m[sp]]):
                    need = int((key[sp][m[sp]] == k_).sum()); pool = sp[(key[sp] == k_) & ~m[sp] & ok[sp]]
                    if len(pool): o[rng.choice(pool, min(need, len(pool)), replace=False)] = True
            return o
        def xfer_scores(m, A_, B_, sub=None):
            trs, tes = (tr, te) if sub is None else (tr[sub[tr]], te[sub[te]])
            if m[tes].sum() < 5: return None, None
            clf = LogisticRegression(max_iter=300).fit(A_[trs], m[trs]); return tes, clf.decision_function(B_[tes])
        def auc_of(m, A_, B_, sub=None):
            tes, sc = xfer_scores(m, A_, B_, sub); return None if tes is None else float(roc_auc_score(m[tes], sc))
        if seed == a.seeds_split[0]:
            c1 = {}
            # ---- CHECK 1a: audio predicts BERT readout beyond genre + energy (needs the fine-tuned BERT's own space)
            C1 = np.c_[OH, S["e"]]; Yr = residualize(Y[tr], C1[tr], Y, C1)
            def r2_target(t):
                tr_ = residualize(t[tr][:, None], C1[tr], t[:, None], C1)[:, 0]
                p_ = Ridge(alpha=10.0).fit(Yr[tr], tr_[tr]).predict(Yr)
                return tr_, p_
            for nm, t in ([] if a.skip_human else [("bert_valence", bv), ("bert_arousal", ba)]):
                y_, p_ = r2_target(t); r2 = lambda ix: float(1 - ((y_[te][ix] - p_[te][ix]) ** 2).sum() / ((y_[te][ix] - y_[te][ix].mean()) ** 2).sum())
                c1[nm] = {"r2": r2(np.arange(len(te))), "ci": boot(r2, 300)}
            rnd = []
            for _ in range(0 if a.skip_human else 100):
                w = rng.standard_normal(X.shape[1]); y_, p_ = r2_target(X @ w); rnd.append(float(1 - ((y_[te] - p_[te]) ** 2).sum() / ((y_[te] - y_[te].mean()) ** 2).sum()))
            if rnd: c1["random_lyrics_directions_r2"] = [float(np.mean(rnd)), float(np.quantile(rnd, .95)), float(np.max(rnd))]
            for nm in ([] if a.skip_human else ("bert_valence", "bert_arousal")): c1[nm]["pct_above_random"] = float(np.mean(np.array(rnd) < c1[nm]["r2"]))
            # ---- CHECK 1b: genre-removed CCA, real vs matched pairs
            Xg, Yg = residualize(X[tr], OH[tr], X, OH), residualize(Y[tr], OH[tr], Y, OH)
            Wx2, Wy2 = cca_fit(Xg[tr], Yg[tr], 1e-2); real3 = cca_test(Wx2, Wy2, Xg[te], Yg[te], 3)
            kid = {k_: i for i, k_ in enumerate(np.unique(key1))}; grp = np.array([kid[k_] for k_ in key1])
            ptr = partners(tr, grp, S["art"], rng); ok = ptr >= 0; Wx3, Wy3 = cca_fit(Xg[ptr[ok]], Yg[tr][ok], 1e-2)
            pte = partners(te, grp, S["art"], rng); okt = pte >= 0
            c1["cca_genre_removed_heldout_r1_3"] = real3
            c1["cca_r1_ci"] = boot(lambda ix: float(np.corrcoef((Xg[te] @ Wx2[:, 0])[ix], (Yg[te] @ Wy2[:, 0])[ix])[0, 1]), 300)
            c1["cca_matched_pairs_fit_and_test_r1_3"] = cca_test(Wx3, Wy3, Xg[pte[okt]], Yg[te][okt], 3)
            c1["real_axes_on_matched_test_pairs_r1_3"] = cca_test(Wx2, Wy2, Xg[pte[okt]], Yg[te][okt], 3)
            # ---- CHECK 1c: transfer with the round-11b null
            tc = {}
            for j, f in enumerate(fams):
                m = T[:, j]; tes, sc = xfer_scores(m, Ug, Vg)
                if tes is None: continue
                aucf = lambda ix: float(roc_auc_score(m[tes][ix], sc[ix])) if 0 < m[tes][ix].sum() < len(ix) else None
                nl = [auc_of(rand_mask(m, key1), Ug, Vg) for _ in range(a.draws)]; nl = [x for x in nl if x is not None]
                tc[f] = {"n_test_pos": int(m[te].sum()), "auc": aucf(np.arange(len(tes))), "ci": boot(aucf, 300),
                         "null_mean": float(np.mean(nl)), "null_p95": float(np.quantile(nl, .95)), "p_vs_null": float((1 + sum(x >= aucf(np.arange(len(tes))) for x in nl)) / (1 + len(nl)))}
            c1["transfer_first_genre_null"] = tc; out["check1"] = c1
            print(seed, "check1", json.dumps(c1), flush=True)
            # ---- CHECK 3: human study baselines
            if not a.skip_human:
                C = load_catalogue(a.cat_acts, a.cat_songs, a.study, S["train_titles"])
                Uc, Vc = ((wl(C["L"]) @ Wx[:, :d]) - mu) / sdu, ((wa(C["A"]) @ Wy[:, :d]) - mv) / sdv
                c3 = {"n": int(C["n"])}
                cr = lambda x, y: float(np.corrcoef(x, y)[0, 1])
                for side, Zc, Zm in [("lyr", Uc, U), ("aud", Vc, V)]:
                    rr = {h: [] for h in ("hv", "ha")}
                    for _ in range(1000):
                        w = rng.standard_normal(d); w /= np.linalg.norm(w)
                        for h in rr: rr[h].append(abs(cr(Zc @ w, C[h])))
                    c3[f"{side}_random_dirs_abs_r"] = {h: [float(np.mean(v_)), float(np.quantile(v_, .95))] for h, v_ in rr.items()}
                    for j, f in enumerate(fams):
                        if f not in ("sad", "calm", "happy", "energetic"): continue
                        m = T[:, j]; dd = mdir(Zm, m); nd = [mdir(Zm, rand_mask(m, key1)) for _ in range(50)]
                        for h in ("hv", "ha"):
                            r_ = cr(Zc @ dd, C[h]); nr = [abs(cr(Zc @ x, C[h])) for x in nd]
                            c3[f"{side}_{f}_{h}"] = {"r": r_, "ci": boot_ci(Zc @ dd, C[h]), "pct_vs_random_dirs": float(np.mean(np.array(rr[h]) < abs(r_))),
                                                     "matched_null_abs_r_mean_p95": [float(np.mean(nr)), float(np.quantile(nr, .95))], "pct_vs_matched_null": float(np.mean(np.array(nr) < abs(r_)))}
                ep = Ridge(alpha=10.0).fit(Y[tr], S["e"][tr]).predict(wa(C["A"])); vp = Ridge(alpha=10.0).fit(Y[tr], S["v"][tr]).predict(wa(C["A"]))
                cbv, cba = C["L"] @ Wb[0] + bb[0], C["L"] @ Wb[1] + bb[1]
                for nm, x in [("mert_energy_probe", ep), ("mert_spotify_valence_probe", vp), ("bert_arousal_readout", cba), ("bert_valence_readout", cbv)]:
                    for h in ("hv", "ha"): c3[f"{nm}_{h}"] = {"r": cr(x, C[h]), "ci": boot_ci(x, C[h])}
                out["check3"] = c3; print(seed, "check3", json.dumps(c3), flush=True)
        # ---- CHECK 2: stricter null (full tag set + decade + popularity), all songs and mood-tagged only
        anym = T.any(1); c2 = {}
        for j, f in enumerate(fams):
            m = T[:, j]; row = {}
            for nm, sub in [("all", None), ("mood_tagged_only", anym)]:
                r_ = auc_of(m, Ug, Vg, sub)
                nl = [auc_of(rand_mask(m, keyF, sub), Ug, Vg, sub) for _ in range(a.draws)]; nl = [x for x in nl if x is not None]
                row[nm] = {"auc": r_, "null_mean": float(np.mean(nl)) if nl else None, "null_p95": float(np.quantile(nl, .95)) if nl else None,
                           "p_vs_null": float((1 + sum(x >= r_ for x in nl)) / (1 + len(nl))) if nl and r_ is not None else None, "n_null": len(nl)}
            c2[f] = row
        out["check2_full_tagset_null"] = c2; print(seed, "check2", json.dumps(c2), flush=True)
        res[str(seed)] = out
        json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp21: bag-of-words natural-language autoencoder (stage 2a)
def exp21(a):
    """Stage 2a of the natural-language autoencoder (NLAE) plan: activations -> words -> activations, with no LM yet.
    Text = a song's Last.fm tags (the only free text about the *sound* in Music4All). Reconstructor (AR): MPNet
    embedding of a tag caption -> ridge -> whitened MERT song mean (128-d). Verbalizer (AV): MERT -> ridge scores over
    the 300 most common tags -> caption of the top-8 tags. Measures on held-out artists (split 2027): variance of MERT
    explained by AR(true caption) (how much of the activation words can carry), by AR(AV(activation)) (round trip),
    by AR(shuffled caption) (null); and for the sad / calm / love / happy audio-side directions (as exp19), the
    correlation between each direction's projection of the real and the reconstructed activation, plus the lyrics->
    audio transfer AUC scored on reconstructed audio. Directions that survive the text bottleneck are describable in
    words; what the round trip loses is what words (tags) miss."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModel, AutoTokenizer
    import torch
    tags = {r["id"]: [t.strip().lower() for t in r["tags"].split(",") if t.strip()] for r in csv.DictReader(open(a.tag_tsv), delimiter="\t")}
    rows_id = {int(r["song"]): r["id"] for r in csv.DictReader(open(a.songs))}
    tg = {r["id"]: r for r in csv.DictReader(open(a.tags))}; fams = ["sad", "happy", "calm", "love"]
    seed = a.seeds_split[0]; S = load_songs(a.acts, a.songs, seed=seed); tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
    ids = [rows_id[int(s_)] for s_ in S["ids"]]; TG = [tags.get(i, []) for i in ids]
    T = np.array([[int(tg[i][f]) if i in tg else 0 for f in fams] for i in ids]).astype(bool)
    wl, wa = Whiten(S["L"][tr], a.k), Whiten(S["A"][tr], a.k); X, Y = wl(S["L"]), wa(S["A"])
    cnt = defaultdict(int)
    for i in tr:
        for t in TG[i]: cnt[t] += 1
    vocab = [t for t, _ in sorted(cnt.items(), key=lambda x: -x[1])[:300]]; vi = {t: j for j, t in enumerate(vocab)}
    TM = np.zeros((len(ids), len(vocab)))
    for i, tt in enumerate(TG):
        for t in tt:
            if t in vi: TM[i, vi[t]] = 1
    sc = Ridge(alpha=10.0).fit(Y[tr], TM[tr]).predict(Y)
    gen = [", ".join(vocab[j] for j in np.argsort(-sc[i])[:8]) for i in range(len(ids))]
    true = [", ".join(t[:12]) if t else "music" for t in TG]
    rng = np.random.default_rng(0); shuf = [true[j] for j in rng.permutation(len(true))]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m_ = "sentence-transformers/all-mpnet-base-v2"
    tok = AutoTokenizer.from_pretrained(m_); enc = AutoModel.from_pretrained(m_).to(dev).eval()
    def embed(txt):
        out = []
        with torch.no_grad():
            for i in range(0, len(txt), 512):
                x = tok(txt[i:i + 512], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev)
                h = enc(**x).last_hidden_state; mk = x["attention_mask"].unsqueeze(-1).float(); out.append(((h * mk).sum(1) / mk.sum(1)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)
    Et, Eg, Es = embed(true), embed(gen), embed(shuf)
    ar = Ridge(alpha=1.0).fit(Et[tr], Y[tr])
    def fve(P): return float(1 - ((Y[te] - P[te]) ** 2).sum() / ((Y[te] - Y[te].mean(0)) ** 2).sum())
    R = {"true_caption": ar.predict(Et), "round_trip": ar.predict(Eg), "shuffled_caption": ar.predict(Es)}
    out = {"fve": {k_: fve(v_) for k_, v_ in R.items()}, "examples": []}
    out["fve"]["direct_ridge_tagscores_upper"] = fve(Ridge(alpha=1.0).fit(TM[tr], Y[tr]).predict(TM))
    # emotion directions (audio side, real-pair CCA space as exp19) through the bottleneck
    Wx, Wy = cca_fit(X[tr], Y[tr], 1e-3); d = a.dshared
    U, V = X @ Wx[:, :d], Y @ Wy[:, :d]; mu, sdu, mv, sdv = U[tr].mean(0), U[tr].std(0), V[tr].mean(0), V[tr].std(0); U, V = (U - mu) / sdu, (V - mv) / sdv
    OH = onehot(S["genre"], sorted(np.unique(S["genre"][tr]), key=lambda x: -(S["genre"][tr] == x).sum())[:30])
    Ug, Vg = residualize(U[tr], OH[tr], U, OH), residualize(V[tr], OH[tr], V, OH)
    em = {}
    for j, f in enumerate(fams):
        m = T[:, j]; dv = Vg[tr][m[tr]].mean(0) - Vg[tr][~m[tr]].mean(0)
        clf = LogisticRegression(max_iter=300).fit(Ug[tr], m[tr]); row = {}
        for k_, P in [("real", Y)] + list(R.items()):
            Vp = ((P @ Wy[:, :d]) - mv) / sdv; Vpg = residualize(V[tr], OH[tr], Vp, OH)
            row[k_] = {"proj_corr_with_real": float(np.corrcoef(Vg[te] @ dv, Vpg[te] @ dv)[0, 1]),
                       "xfer_auc": float(roc_auc_score(m[te], clf.decision_function(Vpg[te])))}
        em[f] = row
    out["emotion_through_bottleneck"] = em
    for i in rng.choice(te, 12, replace=False):
        out["examples"].append({"song": S["ids"][i].item(), "true_tags": true[i], "verbalized": gen[i]})
    print(json.dumps({k_: v_ for k_, v_ in out.items() if k_ != "examples"}), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ pairs for the mood-pair crosscoder
def pairs(a):
    """Song-level partner maps within each artist split: 'mood' = same full genre tag set + same BERT valence x
    arousal quintile bin, 'genre' = same full tag set only. Always a different artist; -1 if none."""
    S = load_songs(a.acts, a.songs, seed=a.split_seed); W, b = bert_readout(a.bert)
    tr = np.where(S["split"] == 0)[0]
    full = np.array(["|".join(sorted(t.strip() for t in g.split(","))) for g in S["genres_all"]])
    fv = {g: i for i, g in enumerate(np.unique(full))}; GF = np.array([fv[g] for g in full])
    bv = S["L"] @ W[0] + b[0]; ba = S["L"] @ W[1] + b[1]
    qbv = np.quantile(bv[tr], [.2, .4, .6, .8]); qba = np.quantile(ba[tr], [.2, .4, .6, .8])
    out = {"song": S["ids"]}
    for key, grp in [("mood", GF * 25 + np.digitize(bv, qbv) * 5 + np.digitize(ba, qba)), ("genre", GF)]:
        pm = np.full(len(S["ids"]), -1)
        for sp in range(3):
            idx = np.where(S["split"] == sp)[0]; p_ = partners(idx, grp, S["art"], np.random.default_rng(0))
            pm[idx] = np.where(p_ >= 0, S["ids"][np.maximum(p_, 0)], -1)
        out[key] = pm; print(key, (pm >= 0).sum(), "of", len(pm), "songs matched", flush=True)
    np.savez(a.out, **out)


# ------------------------------------------------------------------ exp2
def exp2(a):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    S = load_songs(a.acts, a.songs); C = load_catalogue(a.cat_acts, a.cat_songs, a.study, S["train_titles"])
    W, b = bert_readout(a.bert)
    tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
    vocab = sorted(np.unique(S["genre"][tr]), key=lambda g: -(S["genre"][tr] == g).sum())[:30]

    def r2_targets(A, T, trn, tst):
        s = StandardScaler().fit(A[trn]); m = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(s.transform(A[trn]), T[trn])
        P = m.predict(s.transform(A[tst])); Tt = T[tst]
        return 1 - ((P - Tt) ** 2).sum(0) / ((Tt - Tt.mean(0)) ** 2).sum(0), m, s

    res = {}
    for setting in ["raw", "covariates_removed", "top2_pcs_removed"]:
        L, A = S["L"].copy(), S["A"].copy()
        if setting == "top2_pcs_removed":
            mu = L[tr].mean(0); Vt = np.linalg.svd(L[tr] - mu, full_matrices=False)[2][:2]
            L = L - ((L - mu) @ Vt.T) @ Vt
        wl = Whiten(L[tr], a.k); Lw = wl(L)
        rng = np.random.default_rng(0)
        Uw = rng.standard_normal((a.k, 200)); Uw /= np.linalg.norm(Uw, axis=0)
        Ur = rng.standard_normal((L.shape[1], 200)); Ur /= np.linalg.norm(Ur, axis=0)
        T = np.c_[L @ W[0] + b[0], L @ W[1] + b[1], Lw @ Uw, (L - L[tr].mean(0)) @ Ur, Lw[:, :50]]
        if setting == "covariates_removed":
            Cv = np.c_[onehot(S["genre"], vocab), S["e"]]
            T = residualize(T[tr], Cv[tr], T, Cv); A = residualize(A[tr], Cv[tr], A, Cv)
        R2, m, s = r2_targets(A, T, tr, te)
        rv, ra, rw, rr, pcs = R2[0], R2[1], R2[2:202], R2[202:402], R2[402:452]
        res[setting] = {"r2_bert_valence": float(rv), "r2_bert_arousal": float(ra),
                        "pct_valence_vs_whitened_random": float((rw < rv).mean()), "pct_arousal_vs_whitened_random": float((rw < ra).mean()),
                        "pct_valence_vs_raw_random": float((rr < rv).mean()), "pct_arousal_vs_raw_random": float((rr < ra).mean()),
                        "whitened_random_r2_median_p95": [float(np.median(rw)), float(np.quantile(rw, .95))],
                        "raw_random_r2_median_p95": [float(np.median(rr)), float(np.quantile(rr, .95))],
                        "pc_r2_first10": pcs[:10].round(3).tolist(), "pct_valence_vs_pcs": float((pcs < rv).mean())}
        print(setting, json.dumps(res[setting]), flush=True)
    # human test: audio -> BERT valence (trained on Music4All) vs audio -> Spotify valence, on catalogue study songs
    h = {}
    for nm, tgt, hy in [("valence", S["L"] @ W[0] + b[0], C["hv"]), ("arousal", S["L"] @ W[1] + b[1], C["ha"])]:
        spot = S["v"] if nm == "valence" else S["e"]
        m1, s1, _ = ridge_r(S["A"][tr], tgt[tr], S["A"][te], tgt[te]); m2, s2, _ = ridge_r(S["A"][tr], spot[tr], S["A"][te], spot[te])
        p1 = m1.predict(s1.transform(C["A"])); p2 = m2.predict(s2.transform(C["A"]))
        r1, r2, r12 = np.corrcoef(p1, hy)[0, 1], np.corrcoef(p2, hy)[0, 1], np.corrcoef(p1, p2)[0, 1]
        partial = (r1 - r2 * r12) / np.sqrt((1 - r2 ** 2) * (1 - r12 ** 2))
        lyr = C["L"] @ W[0 if nm == "valence" else 1] + b[0 if nm == "valence" else 1]
        h[nm] = {"audio_to_bert_r_human": float(r1), "ci": boot_ci(p1, hy), "audio_to_spotify_r_human": float(r2),
                 "partial_r_bert_path_given_spotify_path": float(partial), "bert_on_true_lyrics_r_human": float(np.corrcoef(lyr, hy)[0, 1])}
    res["human_catalogue"] = h | {"n": C["n"]}
    print("human", json.dumps(res["human_catalogue"]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ exp3
def load_catalogue_codes(a, ckpt):
    """Catalogue study songs (titles seen in Music4All training removed by load_catalogue) encoded by a crosscoder."""
    import torch
    from analyze import load_model
    ck = torch.load(ckpt, map_location="cpu"); m, _ = load_model(ckpt)
    S = load_songs(a.acts, a.songs); C = load_catalogue(a.cat_acts, a.cat_songs, a.study, S["train_titles"])
    xl = (C["L"] - np.array(ck["norm"]["lyrics"][0])) / ck["norm"]["lyrics"][1]
    xa = (C["A"] - np.array(ck["norm"]["audio"][0])) / ck["norm"]["audio"][1]
    with torch.no_grad():
        F = m.encode([torch.tensor(xl, dtype=torch.float32), torch.tensor(xa, dtype=torch.float32)]).numpy()
    return {"F": F, "hv": C["hv"], "ha": C["ha"]}


def exp3(a):
    import torch
    from analyze import load_model
    from reprobe import probe64
    from train import load
    rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}; n_s = max(rows) + 1
    yv = np.array([float(rows[s]["fused_v"]) if s in rows else np.nan for s in range(n_s)])
    ye = np.array([float(rows[s]["fused_a"]) if s in rows else np.nan for s in range(n_s)])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    for pair in a.pairs:                                            # "name:real.pt:null.pt"
        name, rk, nk = pair.split(":")
        ck = torch.load(rk, map_location="cpu")
        X, meta, split, _ = load(a.acts, ck["min_words"], ck["split_seed"], ck.get("artist_split"))
        song = meta[:, 0].astype(int); ss = np.full(n_s, -1); ss[song] = split
        out = {}
        for which, path in [("real", rk), ("null", nk)]:
            m, rec = load_model(path); m = m.to(dev)
            pl, pa, F = [], [], []
            with torch.no_grad():
                for i in range(0, len(song), 8192):
                    xl = torch.tensor(X["lyrics"][i:i + 8192], device=dev); xa = torch.tensor(X["audio"][i:i + 8192], device=dev)
                    pl.append((xl @ m.W_enc[0]).cpu().numpy()); pa.append((xa @ m.W_enc[1]).cpu().numpy())
                    F.append(m.encode([xl, xa]).cpu().numpy())
            Pl, has = song_mean(np.concatenate(pl), song, n_s); Pa, _ = song_mean(np.concatenate(pa), song, n_s)
            Fs, _ = song_mean(np.concatenate(F), song, n_s)
            te, tr = has & (ss == 2), has & (ss == 0)
            al, aa = Pl[te] - Pl[te].mean(0), Pa[te] - Pa[te].mean(0)
            agree = (al * aa).sum(0) / (np.sqrt((al ** 2).sum(0) * (aa ** 2).sum(0)) + 1e-12)
            out[which] = {"agree": agree, "Fs": Fs, "tr": tr, "te": te, "rec": rec, "Pl": Pl, "Pa": Pa,
                          "alive": (Fs[tr] > 0).sum(0) >= 20}
        thr = float(np.quantile(out["null"]["agree"][out["null"]["alive"]], .99))
        r_ = out["real"]; sel = r_["alive"] & (r_["agree"] > thr); nsel = out["null"]["alive"] & (out["null"]["agree"] > thr)
        row = {"threshold_null_p99": thr, "n_selected_real": int(sel.sum()), "n_selected_null": int(nsel.sum()),
               "n_alive_real": int(r_["alive"].sum()), "cross_fvu_real": r_["rec"].get("cross_fvu_lyr2aud_aud2lyr"),
               "cross_fvu_null": out["null"]["rec"].get("cross_fvu_lyr2aud_aud2lyr"),
               "top_agreement_real": np.sort(r_["agree"][r_["alive"]])[-5:].round(3).tolist()}
        rng = np.random.default_rng(0)
        for tgt, y in [("spotify_valence", yv), ("spotify_energy", ye)]:
            okt, oke = r_["tr"] & np.isfinite(y), r_["te"] & np.isfinite(y)
            Fs = r_["Fs"]
            if sel.sum() >= 3:
                p = probe64(Fs[okt][:, sel], y[okt], Fs[oke][:, sel], y[oke], rng)["pearson"]
                live = np.where(r_["alive"])[0]
                draws = []
                for _ in range(5):
                    pick = rng.choice(live, int(sel.sum()), replace=False)
                    draws.append(probe64(Fs[okt][:, pick], y[okt], Fs[oke][:, pick], y[oke], rng)["pearson"])
                row[tgt] = {"selected": p, "random_same_size": float(np.mean(draws))}
        if sel.sum():
            Pl, Pa = r_["Pl"], r_["Pa"]; te_ = r_["te"]
            def cols_r(M, y):
                ok = te_ & np.isfinite(y); Mm = M[ok][:, sel] - M[ok][:, sel].mean(0); yy = y[ok] - y[ok].mean()
                return (Mm * yy[:, None]).sum(0) / (np.sqrt((Mm ** 2).sum(0) * (yy ** 2).sum()) + 1e-12)
            row["per_side_label_r_median"] = {f"{side}_{t}": float(np.median(np.abs(cols_r(M, y)))) for side, M in [("lyrics_half", Pl), ("audio_half", Pa)]
                                              for t, y in [("valence", yv), ("energy", ye)]}
            row["per_side_label_r_same_sign_frac_energy"] = float((np.sign(cols_r(Pl, ye)) == np.sign(cols_r(Pa, ye))).mean())
            top = []
            for j in np.where(sel)[0][np.argsort(-r_["agree"][sel])][:8]:
                ts = np.argsort(-r_["Fs"][:, j])[:6]
                top.append({"feature": int(j), "agree": float(r_["agree"][j]),
                            "r_valence": float(np.corrcoef(r_["Fs"][te_ & np.isfinite(yv), j], yv[te_ & np.isfinite(yv)])[0, 1]),
                            "r_energy": float(np.corrcoef(r_["Fs"][te_ & np.isfinite(ye), j], ye[te_ & np.isfinite(ye)])[0, 1]),
                            "top_songs": [f"{rows[int(t)]['title']} - {rows[int(t)]['artist']}" for t in ts if int(t) in rows]})
            row["top_features"] = top
            if a.cat_acts and sel.sum() >= 3:
                from train import artist_of  # noqa: F401  (keeps import side effects identical)
                Cc = load_catalogue_codes(a, rk)
                for tgt, y, hk in [("valence", yv, "hv"), ("energy", ye, "ha")]:
                    okt = r_["tr"] & np.isfinite(y)
                    from sklearn.linear_model import RidgeCV
                    from sklearn.preprocessing import StandardScaler
                    sc = StandardScaler().fit(r_["Fs"][okt][:, sel]); mm = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(sc.transform(r_["Fs"][okt][:, sel]), y[okt])
                    hp = mm.predict(sc.transform(Cc["F"][:, sel])); row[f"human_{tgt}_r"] = float(np.corrcoef(hp, Cc[hk])[0, 1])
                    row[f"human_{tgt}_ci"] = boot_ci(hp, Cc[hk])
        res[name] = row
        print(name, json.dumps(row), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["exp1", "exp2", "exp3", "exp4", "pairs", "exp6", "exp7", "exp8", "exp9", "exp10", "exp11", "exp12", "exp13", "exp14", "exp16", "exp17", "exp18", "exp19", "exp21"])
    ap.add_argument("--acts", required=True); ap.add_argument("--songs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cat-acts"); ap.add_argument("--ref-acts"); ap.add_argument("--skip-human", action="store_true"); ap.add_argument("--cat-songs"); ap.add_argument("--study"); ap.add_argument("--bert")
    ap.add_argument("--k", type=int, default=128); ap.add_argument("--kprobe", type=int, default=8)
    ap.add_argument("--ridges", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1]); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pairs", nargs="+", default=[])
    ap.add_argument("--settings", nargs="+", default=["raw", "genre_removed"])
    ap.add_argument("--dshared", type=int, default=32); ap.add_argument("--sae-f", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--topk", type=int, default=3); ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--moodpair-space", action="store_true")
    ap.add_argument("--match-by", default="genre", choices=["genre", "genre_decade", "genre_decade_pop"])
    ap.add_argument("--seeds-split", type=int, nargs="+", default=[42, 7, 13])
    ap.add_argument("--tag-tsv"); ap.add_argument("--meta-tsv"); ap.add_argument("--ncomp", type=int, default=12)
    ap.add_argument("--n-queries", type=int, default=2000); ap.add_argument("--n-cases", type=int, default=12)
    ap.add_argument("--min-tag", type=int, default=150); ap.add_argument("--n-fam", type=int, default=6)
    ap.add_argument("--umap-n", type=int, default=30000); ap.add_argument("--min-cluster", type=int, default=150)
    ap.add_argument("--tags"); ap.add_argument("--m-atoms", type=int, default=3)
    ap.add_argument("--knn", type=int, default=10); ap.add_argument("--bands", type=int, default=5)
    ap.add_argument("--split-seed", type=int, default=42); ap.add_argument("--valence-only", action="store_true")
    a = ap.parse_args()
    {"exp1": exp1, "exp2": exp2, "exp3": exp3, "exp4": exp4, "pairs": pairs, "exp6": exp6, "exp7": exp7, "exp8": exp8, "exp9": exp9, "exp10": exp10, "exp11": exp11, "exp12": exp12, "exp13": exp13, "exp14": exp14, "exp16": exp16, "exp17": exp17, "exp18": exp18, "exp19": exp19, "exp21": exp21}[a.step](a)
