"""Analyse a sweep from train.py: shared vs model-only features, SAE comparison, emotion alignment.

    python crosscoder/analyze.py --acts $CCDATA/acts_10s.npz --runs $CCDATA/runs/10s --songs $CCDATA/songs.csv \
        --study senti_ratings.csv --out crosscoder/results/10s [--F 2048 --lam 0.1]

Without --F/--lam the main crosscoder is the one with val L0 closest to --target-l0 among the largest dictionary.
Writes results.json, report.md, top_songs.json and figures to --out (numbers and song titles only, no lyrics).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from models import CrossCoder
from train import load


def pearson_cols(A, y):
    A = A - A.mean(0); y = y - y.mean()
    den = np.sqrt((A ** 2).sum(0) * (y ** 2).sum()) + 1e-12
    return (A * y[:, None]).sum(0) / den


def corr_matrix(A, B):
    A = (A - A.mean(0)) / (A.std(0) + 1e-8); B = (B - B.mean(0)) / (B.std(0) + 1e-8)
    return A.T @ B / len(A)


def load_model(path, dev="cpu"):
    ck = torch.load(path, map_location=dev)
    st = {k: v.float() for k, v in ck["state"].items()}
    dims = [st[k].shape[1] for k in sorted(k for k in st if k.startswith("W_dec."))]
    m = CrossCoder(dims, st["b_enc"].shape[0]); m.load_state_dict(st); return m.eval(), ck["rec"]


def acts(m, xs, bs=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(xs[0]), bs):
            out.append(m.encode([torch.tensor(x[i:i + bs]) for x in xs]).numpy())
    return np.concatenate(out)


def song_mean(F, song, n):
    """Mean activation per song. reduceat over song-sorted rows (np.add.at is far too slow at 420k x 4096)."""
    o = np.argsort(song, kind="stable"); ss = song[o]
    starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
    sums = np.add.reduceat(F[o], starts, axis=0)
    cnt = np.diff(np.r_[starts, len(ss)])
    out = np.zeros((n, F.shape[1]), np.float32); has = np.zeros(n, bool)
    out[ss[starts]] = sums / cnt[:, None]; has[ss[starts]] = True
    return out, has


def probe(Xtr, ytr, Xte, yte):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if Xtr.shape[1] == 0: return None
    if len(Xtr) > 20000:            # keeps the 84k-song set tractable on CPU; 20k songs is plenty for a linear probe
        k = np.random.default_rng(0).choice(len(Xtr), 20000, replace=False); Xtr, ytr = Xtr[k], ytr[k]
    p = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))).fit(Xtr, ytr)
    return float(np.corrcoef(p.predict(Xte), yte)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", required=True); ap.add_argument("--runs", required=True)
    ap.add_argument("--songs", required=True); ap.add_argument("--study", default=None)
    ap.add_argument("--labels", nargs="+", default=["fused_v", "fused_a", "lyrics_v", "lyrics_a", "audio_v", "audio_a"],
                    help="Music4All: fused_v fused_a only (all six columns hold the same Spotify values)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--F", type=int); ap.add_argument("--lam", type=float); ap.add_argument("--target-l0", type=float, default=30)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); runs = Path(a.runs)
    recs = [json.loads(l) for l in open(runs / "metrics.jsonl")]
    res = {"sweep": recs}

    # ---------------------------------------------------------------- pick the main crosscoder
    cc = [r for r in recs if r["kind"] == "cc" and r["seed"] == 0]
    if a.F is None:
        Fmax = max(r["F"] for r in cc); main = min((r for r in cc if r["F"] == Fmax), key=lambda r: abs(r["l0"] - a.target_l0))
    else:
        main = next(r for r in cc if r["F"] == a.F and abs(r["lam"] - a.lam) < 1e-9)
    F, lam = main["F"], main["lam"]; tag = lambda k: runs / f"{k}_F{F}_lam{lam:g}_s0.pt"
    res["main"] = main

    ck = torch.load(tag("cc"), map_location="cpu")
    X, meta, split, _ = load(a.acts, ck["min_words"], ck["split_seed"])
    song = meta[:, 0].astype(int)
    songs = list(csv.DictReader(open(a.songs))); n_s = len(songs)

    m, _ = load_model(tag("cc"))
    Fc = acts(m, [X["lyrics"], X["audio"]])
    norms = m.dec_norms().detach().numpy(); rel = norms[0] / (norms.sum(0) + 1e-12)
    alive = (Fc[split == 0] > 0).any(0)
    cls = np.full(F, "dead", dtype=object)
    cls[alive & (rel > .9)] = "lyrics_only"; cls[alive & (rel < .1)] = "audio_only"
    cls[alive & (rel >= .3) & (rel <= .7)] = "shared"
    cls[alive & (((rel >= .1) & (rel < .3)) | ((rel > .7) & (rel <= .9)))] = "mixed"
    res["classes"] = {c: int((cls == c).sum()) for c in ["lyrics_only", "audio_only", "shared", "mixed", "dead"]}

    # shuffled-pair null at the same (F, lam)
    if tag("cc_shuffled").exists():
        ms, rs = load_model(tag("cc_shuffled"))
        res["null"] = {k: rs.get(k) for k in ["n_alive", "n_lyrics_only", "n_audio_only", "n_shared", "fvu", "l0"]}
        res["null_rel_norm_hist"] = rs.get("rel_norm_hist")

    # ---------------------------------------------------------------- emotion alignment
    lab = {k: np.array([float(s[k]) for s in songs]) for k in a.labels}
    if a.study:
        acc = defaultdict(list)
        for r in csv.DictReader(open(a.study)):
            if r.get("skipped") == "true" or not r["v"]: continue
            acc[r["song"]].append((float(r["v"]), float(r["a"])))
        key = {f"{s['title']}|{s['artist']}": i for i, s in enumerate(songs)}
        hv, ha = np.full(n_s, np.nan), np.full(n_s, np.nan)
        for k, v in acc.items():
            if k in key: hv[key[k]], ha[key[k]] = np.mean(v, 0)
        lab["human_v"], lab["human_a"] = hv, ha
        res["n_study_songs_matched"] = int(np.isfinite(hv).sum())

    S, has = song_mean(Fc, song, n_s)
    song_split = np.full(n_s, -1); song_split[song] = split
    feat_r = {}
    for k, y in lab.items():
        ok = has & np.isfinite(y)
        feat_r[k] = pearson_cols(S[ok], y[ok])
    emo = np.maximum(np.abs(feat_r["fused_v"]), np.abs(feat_r["fused_a"]))
    from scipy.stats import mannwhitneyu
    res["emotion_by_class"] = {}
    for c in ["shared", "lyrics_only", "audio_only", "mixed"]:
        e = emo[cls == c]
        res["emotion_by_class"][c] = {"n": int(len(e)), "median_abs_r": float(np.median(e)) if len(e) else None,
                                      "frac_abs_r_gt_0.2": float((e > .2).mean()) if len(e) else None}
    for c in ["lyrics_only", "audio_only"]:
        if (cls == "shared").sum() and (cls == c).sum():
            res["emotion_by_class"][f"shared_vs_{c}_p"] = float(mannwhitneyu(emo[cls == "shared"], emo[cls == c],
                                                                             alternative="greater").pvalue)
    # probes on song-mean activations of each feature class (train songs -> test songs)
    tr, te = has & (song_split == 0), has & (song_split == 2)
    res["probes"] = {}
    for k, y in lab.items():
        row = {}
        for c in ["shared", "lyrics_only", "audio_only", "all"]:
            cols = alive if c == "all" else cls == c
            ok_tr, ok_te = tr & np.isfinite(y), (te if not k.startswith("human") else has) & np.isfinite(y)
            if k.startswith("human"):   # the study is small: train on catalogue fused labels, test on human
                yk = lab["fused_" + k[-1]]; row[c] = probe(S[tr][:, cols], yk[tr], S[ok_te][:, cols], y[ok_te])
            else:
                row[c] = probe(S[ok_tr][:, cols], y[ok_tr], S[ok_te][:, cols], y[ok_te])
        res["probes"][k] = row

    # ---------------------------------------------------------------- separate SAEs at the same (F, lam)
    if tag("sae_lyrics").exists() and tag("sae_audio").exists():
        ml, _ = load_model(tag("sae_lyrics")); ma, _ = load_model(tag("sae_audio"))
        va = split == 1
        Fl, Fa = acts(ml, [X["lyrics"][va]]), acts(ma, [X["audio"][va]])
        al, aa = Fl.std(0) > 0, Fa.std(0) > 0
        C = corr_matrix(Fl[:, al], Fa[:, aa]); best = np.abs(C).max(1)
        rng = np.random.default_rng(0); p = rng.permutation(len(Fl))
        Cn = corr_matrix(Fl[p][:, al], Fa[:, aa]); thr = float(np.quantile(np.abs(Cn).max(1), .99))
        res["sae_match"] = {"n_lyrics_alive": int(al.sum()), "n_audio_alive": int(aa.sum()),
                            "null_99pct_best_r": thr, "n_lyrics_feats_matched": int((best > thr).sum()),
                            "median_best_r": float(np.median(best))}
        # emotion alignment of SAE features (song means over all clips)
        Fl_all, Fa_all = acts(ml, [X["lyrics"]]), acts(ma, [X["audio"]])
        Sl, _ = song_mean(Fl_all, song, n_s); Sa, _ = song_mean(Fa_all, song, n_s)
        e_l = np.maximum(np.abs(pearson_cols(Sl[has], lab["fused_v"][has])), np.abs(pearson_cols(Sl[has], lab["fused_a"][has])))
        e_a = np.maximum(np.abs(pearson_cols(Sa[has], lab["fused_v"][has])), np.abs(pearson_cols(Sa[has], lab["fused_a"][has])))
        matched = np.where(al)[0][best > thr]
        res["sae_match"]["median_abs_r_matched_lyrics_feats"] = float(np.median(e_l[matched])) if len(matched) else None
        res["sae_match"]["median_abs_r_all_lyrics_feats"] = float(np.median(e_l[al]))
        res["sae_match"]["median_abs_r_all_audio_feats"] = float(np.median(e_a[aa]))
        res["sae_fvu"] = {k: next(r for r in recs if r["kind"] == k and r["F"] == F and r["lam"] == lam and r["seed"] == 0)
                          for k in ["sae_lyrics", "sae_audio"]}

    # ---------------------------------------------------------------- top songs for the most emotional shared features
    top = []
    for c in ["shared", "lyrics_only", "audio_only"]:
        idx = np.where(cls == c)[0]; idx = idx[np.argsort(-emo[idx])][:8]
        for i in idx:
            o = np.argsort(-S[:, i])[:8]
            top.append({"feature": int(i), "class": c, "rel_norm": float(rel[i]),
                        "r_fused_v": float(feat_r["fused_v"][i]), "r_fused_a": float(feat_r["fused_a"][i]),
                        "r_human_v": float(feat_r.get("human_v", [np.nan] * F)[i]),
                        "freq": float((Fc[:, i] > 0).mean()),
                        "top_songs": [f"{songs[j]['title']} - {songs[j]['artist']}" for j in o]})
    json.dump(top, open(out / "top_songs.json", "w"), indent=1)

    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].hist(rel[alive], 40, color="#4a6"); ax[0].set(title=f"Crosscoder F={F}, lam={lam:g}", xlabel="relative decoder norm (lyrics share)")
    if "null_rel_norm_hist" in res and res["null_rel_norm_hist"]:
        h = np.array(res["null_rel_norm_hist"]); ax[0].step(np.linspace(0, 1, 21)[:-1], h / 2, where="post", color="k", label="shuffled pairs (per 0.025 bin)"); ax[0].legend()
    for k, mk in [("cc", "o"), ("sae_lyrics", "s"), ("sae_audio", "^")]:
        rr = [r for r in recs if r["kind"] == k and r["seed"] == 0]
        if not rr: continue
        if k == "cc":
            ax[1].scatter([r["l0"] for r in rr], [r["fvu"][0] for r in rr], marker=mk, label="crosscoder: lyrics")
            ax[2].scatter([r["l0"] for r in rr], [r["fvu"][1] for r in rr], marker=mk, label="crosscoder: audio")
        else:
            (ax[1] if k == "sae_lyrics" else ax[2]).scatter([r["l0"] for r in rr], [r["fvu"][0] for r in rr], marker=mk, label=k)
    for x, t in [(ax[1], "lyrics (BERT)"), (ax[2], "audio (MERT L6)")]:
        x.set(xscale="log", xlabel="L0 (active features per clip)", ylabel="val FVU", title=t); x.legend()
    fig.tight_layout(); fig.savefig(out / "fig_relnorm_pareto.png", dpi=150)
    fig, ax = plt.subplots(figsize=(5, 4))
    for c, col in [("shared", "#4a6"), ("lyrics_only", "#46a"), ("audio_only", "#a64")]:
        ax.hist(emo[cls == c], 30, alpha=.5, density=True, label=c, color=col)
    ax.set(xlabel="max |r| with catalogue valence / arousal (song means)", ylabel="density"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "fig_emotion_by_class.png", dpi=150)

    json.dump(res, open(out / "results.json", "w"), indent=1, default=float)
    md = [f"# Crosscoder results ({Path(a.acts).stem})", "", f"Main crosscoder: F={F}, lam={lam:g}, val L0 {main['l0']:.1f}, "
          f"FVU lyrics {main['fvu'][0]:.3f}, audio {main['fvu'][1]:.3f}.", "", "Feature classes: " + json.dumps(res["classes"]),
          "", "Shuffled-pair null: " + json.dumps(res.get("null")), "", "Emotion by class: " + json.dumps(res["emotion_by_class"]),
          "", "Probes (test r): " + json.dumps(res["probes"]), "", "Separate SAEs: " + json.dumps(res.get("sae_match"))]
    (out / "report.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
