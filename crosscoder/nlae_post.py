"""Round 23: post-training the MERT verbalizer (round 22) so its descriptions carry MERT's emotion signal.
Method: expert iteration (best-of-n rejection sampling, a cheap stand-in for RL). For training songs, sample n
descriptions from the current adapter; reward = -(squared error between the real song's projections onto the four
confirmed audio-side emotion directions (sad, happy, calm, love; genre-removed CCA space, z-scored) and the
projections of AR(description)), where AR = MPNet -> ridge -> whitened MERT fit on true descriptions. Only samples
in the valid template are eligible. The adapter is fine-tuned on the best sample per song; 2 rounds.
Controls: (i) the same self-training on a RANDOM valid sample per song (separates reward selection from plain
self-distillation); (ii) a HELD-OUT reconstructor AR2 (base-BERT mean-pool -> ridge) that the reward never saw:
gains seen only under AR are reward gaming; (iii) tag F1 against the true tags and template validity (description
quality must not collapse); (iv) wrong-song descriptions; (v) the round-21 bag-of-words numbers.
"""
import argparse, csv, json, re, sys
import numpy as np, torch
from torch import nn
sys.path.insert(0, ".")
from round4 import load_songs, Whiten, cca_fit, residualize, onehot
ap = argparse.ArgumentParser()
for k in ["acts", "songs", "tag_tsv", "meta_tsv", "tags", "adapter", "out"]: ap.add_argument("--" + k.replace("_", "-"))
ap.add_argument("--lm", default="Qwen/Qwen2.5-0.5B-Instruct"); ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--n-songs", type=int, default=8000); ap.add_argument("--n-samples", type=int, default=6)
ap.add_argument("--arms", nargs="+", default=["best_of_n", "random_of_n"])
ap.add_argument("--n-eval", type=int, default=3000); ap.add_argument("--seed", type=int, default=2027); a = ap.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
from sklearn.linear_model import Ridge
dev = torch.device("cuda"); rng = np.random.default_rng(1); torch.manual_seed(1)
S = load_songs(a.acts, a.songs, seed=a.seed); tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}; ids = [rows[int(s)]["id"] for s in S["ids"]]
tags = {r["id"]: [t.strip().lower() for t in r["tags"].split(",") if t.strip()] for r in csv.DictReader(open(a.tag_tsv), delimiter="\t")}
md = {r["id"]: r for r in csv.DictReader(open(a.meta_tsv), delimiter="\t")}
def col(k):
    v = np.array([float(md[i][k]) if i in md and md[i][k] not in ("", None) else np.nan for i in ids]); q = np.nanquantile(v[tr], [1 / 3, 2 / 3])
    return np.where(np.isnan(v), 1, np.digitize(v, q))
E, Vl, Dn, Tp = col("energy"), col("valence"), col("danceability"), col("tempo")
desc = [f"tags: {', '.join(tags.get(i, [])[:8]) or 'none'}. sound: {['calm', 'moderate energy', 'high energy'][E[j]]}, "
        f"{['dark mood', 'neutral mood', 'bright mood'][Vl[j]]}, {['not danceable', 'somewhat danceable', 'danceable'][Dn[j]]}, "
        f"{['slow', 'mid tempo', 'fast'][Tp[j]]}." for j, i in enumerate(ids)]
TEMPLATE = re.compile(r"^tags: [^.]+\. sound: (calm|moderate energy|high energy), (dark|neutral|bright) mood, (not danceable|somewhat danceable|danceable), (slow|mid tempo|fast)\.$")
A = S["A"].astype(np.float32); A = (A - A[tr].mean(0)) / A[tr].std(0)
tok = AutoTokenizer.from_pretrained(a.lm); lm = AutoModelForCausalLM.from_pretrained(a.lm, torch_dtype=torch.float32).to(dev).eval()
for p in lm.parameters(): p.requires_grad_(False)
H, K = lm.config.hidden_size, 8; emb = lm.get_input_embeddings(); prompt_ids = tok("Describe this song:", return_tensors="pt").input_ids.to(dev)
def new_adapter():
    m = nn.Sequential(nn.Linear(768, 1024), nn.GELU(), nn.Linear(1024, K * H)).to(dev); m.load_state_dict(torch.load(a.adapter, map_location=dev)); return m
def loss_on(adapter, idx, texts):
    pre = adapter(torch.tensor(A[idx], device=dev)).view(len(idx), K, H)
    t = tok([x + tok.eos_token for x in texts], return_tensors="pt", padding=True).to(dev); pe = emb(prompt_ids).expand(len(idx), -1, -1)
    inp = torch.cat([pre, pe, emb(t.input_ids)], 1); att = torch.cat([torch.ones(len(idx), K + pe.shape[1], device=dev, dtype=torch.long), t.attention_mask], 1)
    lab = torch.cat([torch.full((len(idx), K + pe.shape[1]), -100, device=dev), t.input_ids.masked_fill(t.attention_mask == 0, -100)], 1)
    return lm(inputs_embeds=inp, attention_mask=att, labels=lab).loss
@torch.no_grad()
def generate(adapter, src, n=1, sample=False):
    out = []
    for s in range(0, len(src), 32):
        b = src[s:s + 32]; pre = adapter(torch.tensor(A[b], device=dev)).view(len(b), K, H)
        inp = torch.cat([pre, emb(prompt_ids).expand(len(b), -1, -1)], 1)
        g = lm.generate(inputs_embeds=inp, attention_mask=torch.ones(inp.shape[:2], device=dev, dtype=torch.long), max_new_tokens=48,
                        do_sample=sample, temperature=0.9 if sample else None, top_p=0.95 if sample else None, num_return_sequences=n, pad_token_id=tok.eos_token_id)
        d = [x.strip() for x in tok.batch_decode(g, skip_special_tokens=True)]; out += [d[i * n:(i + 1) * n] for i in range(len(b))]
    return out
def encoder(name):
    t_ = AutoTokenizer.from_pretrained(name); m_ = AutoModel.from_pretrained(name).to(dev).eval()
    @torch.no_grad()
    def f(txt):
        o = []
        for s in range(0, len(txt), 512):
            x = t_(txt[s:s + 512], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev); h = m_(**x).last_hidden_state
            mk = x["attention_mask"].unsqueeze(-1).float(); o.append(((h * mk).sum(1) / mk.sum(1)).cpu().numpy())
        return np.concatenate(o).astype(np.float64)
    return f
wl, wa = Whiten(S["L"][tr], 128), Whiten(S["A"][tr], 128); X, Y = wl(S["L"]), wa(S["A"])
enc1, enc2 = encoder("sentence-transformers/all-mpnet-base-v2"), encoder("bert-base-cased")
fit_idx = rng.choice(tr, 30000, replace=False); D_fit = [desc[i] for i in fit_idx]
ar1 = Ridge(alpha=1.0).fit(enc1(D_fit), Y[fit_idx]); ar2 = Ridge(alpha=1.0).fit(enc2(D_fit), Y[fit_idx])
tgf = {r["id"]: r for r in csv.DictReader(open(a.tags))}; fams = ["sad", "happy", "calm", "love"]
T = np.array([[int(tgf[i][f]) if i in tgf else 0 for f in fams] for i in ids]).astype(bool)
Wx, Wy = cca_fit(X[tr], Y[tr], 1e-3); V = Y @ Wy[:, :32]; mv, sv = V[tr].mean(0), V[tr].std(0); V = (V - mv) / sv
OH = onehot(S["genre"], sorted(np.unique(S["genre"][tr]), key=lambda x: -(S["genre"][tr] == x).sum())[:30])
Vg = residualize(V[tr], OH[tr], V, OH)
Dirs = np.array([Vg[tr][T[tr, j]].mean(0) - Vg[tr][~T[tr, j]].mean(0) for j in range(4)]); Dirs /= np.linalg.norm(Dirs, axis=1, keepdims=True)
PR = Vg @ Dirs.T; psd = PR[tr].std(0)
def proj(P, idx):
    Vp = ((P @ Wy[:, :32]) - mv) / sv; return residualize(V[tr], OH[tr], Vp, OH[idx]) @ Dirs.T
def reward(texts, idx):
    return -(((proj(ar1.predict(enc1(texts)), idx) - PR[idx]) / psd) ** 2).sum(1)
def tagf1_each(gen_, idx):
    f = []
    for g, i in zip(gen_, idx):
        m = re.match(r"^tags: ([^.]+)\.", g); gt = set(x.strip() for x in m.group(1).split(",")) if m else set(); tt = set(tags.get(ids[i], [])[:8])
        f.append(0.0 if not gt or not tt else 2 * len(gt & tt) / (len(gt) + len(tt)))
    return np.array(f)
def arm_reward(arm, texts, idx):
    """best_of_n: mood only. mood_genre_<lam>: mood + lam * tag F1 vs the training song's true tags. genre_only: F1."""
    if arm == "genre_only": return tagf1_each(texts, idx)
    r = reward(texts, idx)
    if arm.startswith("mood_genre_"): r = r + float(arm.split("_")[-1]) * tagf1_each(texts, idx)
    return r
def tagf1(gen_, idx):
    f = []
    for g, i in zip(gen_, idx):
        m = re.match(r"^tags: ([^.]+)\.", g); gt = set(x.strip() for x in m.group(1).split(",")) if m else set(); tt = set(tags.get(ids[i], [])[:8])
        f.append(0.0 if not gt or not tt else 2 * len(gt & tt) / (len(gt) + len(tt)))
    return float(np.mean(f))
ev = rng.choice(te, a.n_eval, replace=False); ev_other = rng.permutation(ev)
def evaluate(adapter, name):
    g = [x[0] for x in generate(adapter, ev)]; gn = [x[0] for x in generate(adapter, ev_other)]
    r = {"template_valid": float(np.mean([bool(TEMPLATE.match(x)) for x in g])), "distinct_frac": len(set(g)) / len(g), "tag_f1": tagf1(g, ev)}
    for an, (ar, en) in {"AR_reward_mpnet": (ar1, enc1), "AR_heldout_bert": (ar2, enc2)}.items():
        for k, txt in [("own", g), ("wrong_song", gn)]:
            P = ar.predict(en(txt)); pj = proj(P, ev)
            r[f"{an}_{k}_proj_r"] = {f: float(np.corrcoef(PR[ev][:, j], pj[:, j])[0, 1]) for j, f in enumerate(fams)}
            r[f"{an}_{k}_fve"] = float(1 - ((Y[ev] - P) ** 2).sum() / ((Y[ev] - Y[ev].mean(0)) ** 2).sum())
    r["examples"] = [{"song": f"{rows[int(S['ids'][i])]['title']} - {rows[int(S['ids'][i])]['artist']}", "true": desc[i], "generated": x} for i, x in list(zip(ev, g))[:15]]
    print(name, json.dumps({k: v for k, v in r.items() if k != "examples"}), flush=True); return r
res = {"base": evaluate(new_adapter(), "base")}
for arm in a.arms:
    ad = new_adapter(); opt = torch.optim.AdamW(ad.parameters(), lr=2e-4, weight_decay=0.01); hist = []
    for rd in range(a.rounds):
        songs = rng.choice(tr, a.n_songs, replace=False); samples = generate(ad, songs, n=a.n_samples, sample=True)
        flat = [x for s_ in samples for x in s_]; rep = np.repeat(songs, a.n_samples)
        rw = arm_reward(arm, flat, rep).reshape(len(songs), a.n_samples); valid = np.array([[bool(TEMPLATE.match(x)) for x in s_] for s_ in samples])
        rw[~valid] = -np.inf; keep = valid.any(1)
        pick = np.argmax(rw, 1) if arm != "random_of_n" else np.array([rng.choice(np.where(v)[0]) if v.any() else 0 for v in valid])
        tsongs = songs[keep]; ttexts = [samples[i][pick[i]] for i in np.where(keep)[0]]
        hist.append({"round": rd, "valid_frac": float(valid.mean()), "mean_reward_chosen": float(np.mean(rw[keep, pick[keep]])), "mean_reward_all_valid": float(np.mean(rw[valid])),
                     "mood_reward_chosen": float(np.mean(reward([ttexts[i] for i in range(len(ttexts))], tsongs))), "tag_f1_chosen": float(np.mean(tagf1_each(ttexts, tsongs)))})
        print(arm, hist[-1], flush=True)
        for ep in range(2):
            perm = rng.permutation(len(tsongs))
            for s in range(0, len(perm) - 32, 32):
                b = perm[s:s + 32]; l = loss_on(ad, tsongs[b], [ttexts[i] for i in b]); opt.zero_grad(); l.backward(); opt.step()
    res[arm] = evaluate(ad, arm); res[arm]["history"] = hist
    torch.save(ad.state_dict(), a.out.replace(".json", f"_{arm}.pt"))
    json.dump(res, open(a.out, "w"), indent=1)
