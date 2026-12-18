"""Stage 2b natural-language autoencoder on MERT (ClipCap-style verbalizer; frozen LM, trained adapter only).
AV: MERT song mean (768) -> MLP -> 8 soft-prompt vectors -> frozen Qwen2.5-0.5B-Instruct -> description.
Target description per song: its Last.fm tags plus Spotify sound descriptors as words (energy, mood brightness from
Spotify valence, danceability, tempo; tercile words). AR: MPNet(description) -> ridge -> whitened MERT (128-d), fit
on true descriptions of training songs. Evaluation on held-out artists (split 2027): variance of MERT explained,
and for the sad / calm / love / happy audio-side directions (exp19 construction) the correlation between each
direction's projection of real vs reconstructed activations (label-free). Null: the same AV fed another song's MERT.
"""
import argparse, csv, json, sys
import numpy as np, torch
from torch import nn
sys.path.insert(0, ".")
from round4 import load_songs, Whiten, cca_fit, residualize, onehot

ap = argparse.ArgumentParser()
for k in ["acts", "songs", "tag_tsv", "meta_tsv", "tags", "out"]: ap.add_argument("--" + k.replace("_", "-"))
ap.add_argument("--lm", default="Qwen/Qwen2.5-0.5B-Instruct"); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--n-eval", type=int, default=3000); ap.add_argument("--seed", type=int, default=2027); a = ap.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
dev = torch.device("cuda"); rng = np.random.default_rng(0); torch.manual_seed(0)
S = load_songs(a.acts, a.songs, seed=a.seed); tr, va, te = (np.where(S["split"] == k)[0] for k in range(3))
rows_id = {int(r["song"]): r["id"] for r in csv.DictReader(open(a.songs))}; ids = [rows_id[int(s)] for s in S["ids"]]
tags = {r["id"]: [t.strip().lower() for t in r["tags"].split(",") if t.strip()] for r in csv.DictReader(open(a.tag_tsv), delimiter="\t")}
md = {r["id"]: r for r in csv.DictReader(open(a.meta_tsv), delimiter="\t")}
def col(k):
    v = np.array([float(md[i][k]) if i in md and md[i][k] not in ("", None) else np.nan for i in ids]); q = np.nanquantile(v[tr], [1 / 3, 2 / 3])
    return np.where(np.isnan(v), 1, np.digitize(v, q))
E, Vl, Dn, Tp = col("energy"), col("valence"), col("danceability"), col("tempo")
W = lambda x, w: w[x]
desc = [f"tags: {', '.join(tags.get(i, [])[:8]) or 'none'}. sound: {W(E[j], ['calm', 'moderate energy', 'high energy'])}, "
        f"{W(Vl[j], ['dark mood', 'neutral mood', 'bright mood'])}, {W(Dn[j], ['not danceable', 'somewhat danceable', 'danceable'])}, "
        f"{W(Tp[j], ['slow', 'mid tempo', 'fast'])}." for j, i in enumerate(ids)]
A = S["A"].astype(np.float32); A = (A - A[tr].mean(0)) / A[tr].std(0)
tok = AutoTokenizer.from_pretrained(a.lm); lm = AutoModelForCausalLM.from_pretrained(a.lm, torch_dtype=torch.float32).to(dev).eval()
for p in lm.parameters(): p.requires_grad_(False)
H, K = lm.config.hidden_size, 8
adapter = nn.Sequential(nn.Linear(768, 1024), nn.GELU(), nn.Linear(1024, K * H)).to(dev)
opt = torch.optim.AdamW(adapter.parameters(), lr=5e-4, weight_decay=0.01)
emb = lm.get_input_embeddings()
prompt_ids = tok("Describe this song:", return_tensors="pt").input_ids.to(dev)
def batch_loss(idx):
    x = torch.tensor(A[idx], device=dev); pre = adapter(x).view(len(idx), K, H)
    t = tok([desc[i] + tok.eos_token for i in idx], return_tensors="pt", padding=True).to(dev)
    pe = emb(prompt_ids).expand(len(idx), -1, -1); te_ = emb(t.input_ids)
    inp = torch.cat([pre, pe, te_], 1); att = torch.cat([torch.ones(len(idx), K + pe.shape[1], device=dev, dtype=torch.long), t.attention_mask], 1)
    lab = torch.cat([torch.full((len(idx), K + pe.shape[1]), -100, device=dev), t.input_ids.masked_fill(t.attention_mask == 0, -100)], 1)
    return lm(inputs_embeds=inp, attention_mask=att, labels=lab).loss
bs = 32
for ep in range(a.epochs):
    perm = rng.permutation(tr)
    for s in range(0, len(perm) - bs, bs):
        loss = batch_loss(perm[s:s + bs]); opt.zero_grad(); loss.backward(); opt.step()
        if s // bs % 200 == 0: print("ep", ep, s // bs, float(loss), flush=True)
    with torch.no_grad(): print("val loss", float(np.mean([float(batch_loss(va[i:i + bs])) for i in range(0, min(len(va), 2000), bs)])), flush=True)
@torch.no_grad()
def generate(idx, src):
    out = []
    for s in range(0, len(idx), 64):
        b = idx[s:s + 64]; pre = adapter(torch.tensor(A[src[s:s + 64]], device=dev)).view(len(b), K, H)
        inp = torch.cat([pre, emb(prompt_ids).expand(len(b), -1, -1)], 1)
        g = lm.generate(inputs_embeds=inp, attention_mask=torch.ones(inp.shape[:2], device=dev, dtype=torch.long), max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
        out += tok.batch_decode(g, skip_special_tokens=True)
    return out
ev = rng.choice(te, min(a.n_eval, len(te)), replace=False)
gen = generate(ev, ev); gen_null = generate(ev, rng.permutation(ev))
# AR + evaluation
mt = AutoTokenizer.from_pretrained("sentence-transformers/all-mpnet-base-v2"); me = AutoModel.from_pretrained("sentence-transformers/all-mpnet-base-v2").to(dev).eval()
@torch.no_grad()
def embed(txt):
    o = []
    for s in range(0, len(txt), 512):
        x = mt(txt[s:s + 512], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev); h = me(**x).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).float(); o.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.concatenate(o).astype(np.float64)
from sklearn.linear_model import Ridge
wl, wa = Whiten(S["L"][tr], 128), Whiten(S["A"][tr], 128); X, Y = wl(S["L"]), wa(S["A"])
Etr = embed([desc[i] for i in tr]); ar = Ridge(alpha=1.0).fit(Etr, Y[tr])
R = {"true_description": ar.predict(embed([desc[i] for i in ev])), "generated": ar.predict(embed(gen)), "generated_from_other_song": ar.predict(embed(gen_null))}
fve = lambda P: float(1 - ((Y[ev] - P) ** 2).sum() / ((Y[ev] - Y[ev].mean(0)) ** 2).sum())
tg = {r["id"]: r for r in csv.DictReader(open(a.tags))}; fams = ["sad", "happy", "calm", "love"]
T = np.array([[int(tg[i][f]) if i in tg else 0 for f in fams] for i in ids]).astype(bool)
Wx, Wy = cca_fit(X[tr], Y[tr], 1e-3); V = Y @ Wy[:, :32]; mv, sv = V[tr].mean(0), V[tr].std(0); V = (V - mv) / sv
OH = onehot(S["genre"], sorted(np.unique(S["genre"][tr]), key=lambda x: -(S["genre"][tr] == x).sum())[:30])
Vg = residualize(V[tr], OH[tr], V, OH)
res = {"fve": {k: fve(v) for k, v in R.items()}, "emotion_projection_corr": {}}
for j, f in enumerate(fams):
    m = T[:, j]; dv = Vg[tr][m[tr]].mean(0) - Vg[tr][~m[tr]].mean(0); res["emotion_projection_corr"][f] = {}
    for k, P in R.items():
        Vp = ((P @ Wy[:, :32]) - mv) / sv; Vpg = residualize(V[tr], OH[tr], Vp, OH[ev])
        res["emotion_projection_corr"][f][k] = float(np.corrcoef(Vg[ev] @ dv, Vpg @ dv)[0, 1])
res["examples"] = [{"title_artist": "", "true": desc[i], "generated": g, "from_other_song": gn} for i, g, gn in list(zip(ev, gen, gen_null))[:25]]
rows = {int(r["song"]): r for r in csv.DictReader(open(a.songs))}
for e_, i in zip(res["examples"], ev[:25]): e_["title_artist"] = f"{rows[int(S['ids'][i])]['title']} - {rows[int(S['ids'][i])]['artist']}"
print(json.dumps({k: v for k, v in res.items() if k != "examples"}), flush=True)
json.dump(res, open(a.out, "w"), indent=1); torch.save(adapter.state_dict(), a.out.replace(".json", "_adapter.pt"))
