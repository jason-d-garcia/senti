"""Controlled emotion probes for any trained crosscoder (written after the review of RESULTS.md).

Fixes and controls relative to analyze.py's probe:
  * float64 ridge, features kept only if active in >= --min-songs training songs (rare near-constant columns made
    the old probe unstable), Pearson and Spearman on held-out songs;
  * control 1: a random subset of the model's own live features, same size as its shared class (mean of 5 draws);
  * control 2: the shared class of the matching null crosscoder (shuffled pairs), same probe.
Also reports how often shared features fire on training vs held-out songs (memorisation check).

    python crosscoder/reprobe.py --manifest runs.txt --songs songs.csv --out reprobe.jsonl
manifest lines: <name> <acts.npz> <cc ckpt> <null ckpt>
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import torch

from analyze import load_model, song_mean
from train import load


def probe64(Xtr, ytr, Xte, yte, rng):
    from scipy.stats import spearmanr
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if Xtr.shape[1] == 0: return None
    if len(Xtr) > 20000:
        k = rng.choice(len(Xtr), 20000, replace=False); Xtr, ytr = Xtr[k], ytr[k]
    p = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13))).fit(Xtr.astype(np.float64), ytr)
    yh = p.predict(Xte.astype(np.float64))
    return {"pearson": float(np.corrcoef(yh, yte)[0, 1]), "spearman": float(spearmanr(yh, yte).correlation)}


def codes(ckpt, X, dev):
    m, rec = load_model(ckpt); m = m.to(dev); out = []
    with torch.no_grad():
        for i in range(0, len(X["lyrics"]), 8192):
            out.append(m.encode([torch.tensor(X["lyrics"][i:i + 8192], device=dev), torch.tensor(X["audio"][i:i + 8192], device=dev)]).cpu().numpy())
    n = m.dec_norms().detach().cpu().numpy(); rel = n[0] / (n.sum(0) + 1e-12)
    return np.concatenate(out), rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--songs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min-songs", type=int, default=20)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}; n_s = max(rows) + 1
    lab = {k: np.array([float(rows[s][k]) if s in rows else np.nan for s in range(n_s)]) for k in ["fused_v", "fused_a"]}
    for line in open(a.manifest):
        if not line.strip(): continue
        name, acts, ck, nk = line.split()
        c = torch.load(ck, map_location="cpu")
        X, meta, split, _ = load(acts, c["min_words"], c["split_seed"]); song = meta[:, 0].astype(int)
        ss = np.full(n_s, -1); ss[song] = split
        res = {"name": name, "n_clips": int(len(song)), "n_train_songs": int((ss == 0).sum()), "n_test_songs": int((ss == 2).sum())}
        for which, path in [("real", ck), ("null", nk)]:
            Fc, rel = codes(path, X, dev)
            S, has = song_mean(Fc, song, n_s)
            tr, te = has & (ss == 0), has & (ss == 2)
            fired_tr = (S[tr] > 0).sum(0); keep = fired_tr >= a.min_songs
            cls = {"shared": keep & (rel >= .3) & (rel <= .7), "lyrics_only": keep & (rel > .9), "audio_only": keep & (rel < .1), "all": keep}
            r = {"n": {k: int(v.sum()) for k, v in cls.items()}}
            # memorisation check: firing rate of shared features on clips of train vs held-out songs
            sh = cls["shared"]
            if sh.sum():
                ftr = (Fc[split == 0][:, sh] > 0).mean(0); fte = (Fc[split == 2][:, sh] > 0).mean(0)
                r["shared_fire_train_median"] = float(np.median(ftr)); r["shared_fire_test_median"] = float(np.median(fte))
            rng = np.random.default_rng(0)
            for k, y in lab.items():
                ok_tr, ok_te = tr & np.isfinite(y), te & np.isfinite(y)
                pr = {c_: probe64(S[ok_tr][:, m_], y[ok_tr], S[ok_te][:, m_], y[ok_te], rng) for c_, m_ in cls.items()}
                if which == "real" and sh.sum():
                    live = np.where(keep)[0]; draws = []
                    for _ in range(5):
                        pick = np.zeros(len(keep), bool); pick[rng.choice(live, int(sh.sum()), replace=False)] = True
                        draws.append(probe64(S[ok_tr][:, pick], y[ok_tr], S[ok_te][:, pick], y[ok_te], rng)["pearson"])
                    pr["random_same_size"] = {"pearson": float(np.mean(draws)), "sd": float(np.std(draws))}
                r[k] = pr
            res[which] = r
        print(json.dumps(res), flush=True)
        with open(a.out, "a") as fh: fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
