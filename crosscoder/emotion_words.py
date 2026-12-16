"""Emotion words through the crosscoders: do the features organise emotion vocabulary cleanly, and does that change
across stacking levels?

Each word goes through Senti's BERT (the same pooler the lyrics source uses), alone and in three carrier sentences
(averaged). The lyrics vector is normalised with each crosscoder's own statistics; the audio input is the training
mean (zero after normalisation), so only text drives the code. Codes are clustered with k-means and compared with
hand-assigned emotion categories (ARI / NMI) and with valence-arousal quadrants, against two baselines: clustering
the raw BERT vectors, and the same codes with category labels shuffled.

    python crosscoder/emotion_words.py --bert va_model_state.bin --ckpts runs/dedup/cc_F4096_lam0.2_s0.pt ... --out ew.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

# 16 categories, 15 words each; quadrant = (valence sign, arousal level)
WORDS = {
    "joy":         ("+", "high", "joyful happy delighted cheerful elated glad jubilant ecstatic overjoyed thrilled blissful gleeful merry jolly euphoric"),
    "excitement":  ("+", "high", "excited eager energetic enthusiastic pumped exhilarated lively electrified animated buzzing wild hyped fired restless giddy"),
    "love":        ("+", "mid",  "loving affectionate tender adoring devoted passionate smitten romantic caring fond warm intimate cherished infatuated sweet"),
    "calm":        ("+", "low",  "calm peaceful serene relaxed tranquil content mellow soothed restful placid comfortable easy gentle quiet still"),
    "pride":       ("+", "high", "proud confident triumphant victorious accomplished bold strong fearless powerful unstoppable brave mighty invincible heroic determined"),
    "hope":        ("+", "mid",  "hopeful optimistic inspired uplifted encouraged reassured faithful expectant believing bright promising renewed reborn free alive"),
    "gratitude":   ("+", "low",  "grateful thankful blessed appreciative fortunate lucky moved touched humbled indebted satisfied fulfilled honored obliged relieved"),
    "nostalgia":   ("-", "low",  "nostalgic wistful longing yearning homesick sentimental reminiscent bittersweet pining missing remembering dreamy faraway sighing aching"),
    "sadness":     ("-", "low",  "sad unhappy sorrowful miserable gloomy downcast blue melancholy depressed dejected heartbroken mournful tearful despondent crying"),
    "loneliness":  ("-", "low",  "lonely alone isolated abandoned forsaken forgotten empty hollow rejected unwanted excluded deserted solitary unloved neglected"),
    "grief":       ("-", "low",  "grieving bereaved devastated anguished inconsolable shattered crushed broken desolate lost tormented wounded hurting suffering numb"),
    "fear":        ("-", "high", "afraid scared terrified frightened fearful panicked horrified petrified alarmed spooked threatened shaken trembling dreading paranoid"),
    "anxiety":     ("-", "high", "anxious nervous worried tense uneasy stressed jittery restive apprehensive overwhelmed frantic agitated edgy insecure troubled"),
    "anger":       ("-", "high", "angry furious enraged mad irate livid hostile bitter resentful outraged vengeful hateful wrathful seething fuming"),
    "disgust":     ("-", "mid",  "disgusted repulsed revolted sickened nauseated appalled contemptuous scornful loathing grossed offended horrid vile disdainful repelled"),
    "shame":       ("-", "low",  "ashamed guilty embarrassed humiliated remorseful regretful sorry mortified disgraced foolish worthless pathetic small exposed sheepish"),
}
TEMPLATES = ["I feel {}.", "This song makes me feel {}.", "Tonight I am so {}."]


def bert(words, state, dev):
    from transformers import BertModel, BertTokenizer

    class VARegressor(nn.Module):           # same layout as extract.py, so the checkpoint loads as is
        def __init__(self):
            super().__init__()
            self.bert = BertModel.from_pretrained("bert-base-cased"); self.drop = nn.Dropout(p=0.3)
            self.out = nn.Linear(self.bert.config.hidden_size, 2)
    tok = BertTokenizer.from_pretrained("bert-base-cased")
    va = VARegressor(); va.load_state_dict(torch.load(state, map_location="cpu")); va.to(dev).eval()

    @torch.no_grad()
    def pool(texts):
        enc = tok(texts, padding=True, return_tensors="pt").to(dev)
        p = va.bert(**enc)["pooler_output"]
        return p.float().cpu().numpy(), torch.tanh(va.out(p)).float().cpu().numpy()
    bare, va_bare = pool(words)
    tpl = np.mean([pool([t.format(w) for w in words])[0] for t in TEMPLATES], 0)
    va_tpl = np.mean([pool([t.format(w) for w in words])[1] for t in TEMPLATES], 0)
    return {"bare": bare, "template": tpl}, {"bare": va_bare, "template": va_tpl}


def cluster_scores(Z, labels, k, rng_seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    pred = KMeans(k, n_init=20, random_state=rng_seed).fit_predict(Z)
    rng = np.random.default_rng(rng_seed)
    null = [adjusted_rand_score(rng.permutation(labels), pred) for _ in range(200)]
    return {"ari": adjusted_rand_score(labels, pred), "nmi": normalized_mutual_info_score(labels, pred),
            "ari_null_99": float(np.quantile(null, .99))}, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bert", required=True); ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import sys; sys.path.insert(0, str(Path(__file__).parent))
    from analyze import load_model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    words, cat, quad = [], [], []
    for c, (v, ar, ws) in WORDS.items():
        for w in ws.split(): words.append(w); cat.append(c); quad.append(f"{v}{ar}")
    cat_id = np.unique(cat, return_inverse=True)[1]; quad_id = np.unique(quad, return_inverse=True)[1]
    E, VA = bert(words, a.bert, dev)
    res = {"n_words": len(words), "n_categories": len(WORDS), "baseline": {}, "crosscoders": {}}
    for kind, X in E.items():
        s_cat, _ = cluster_scores(X, cat_id, len(WORDS)); s_q, _ = cluster_scores(X, quad_id, len(set(quad)))
        res["baseline"][kind] = {"categories": s_cat, "quadrants": s_q,
                                 "model_va_corr_with_quadrant_valence": float(np.corrcoef(VA[kind][:, 0], [q[0] == "+" for q in quad])[0, 1])}
    for ck_path in a.ckpts:
        ck = torch.load(ck_path, map_location="cpu"); m, rec = load_model(ck_path)
        mu, sc = np.array(ck["norm"]["lyrics"][0], np.float32), ck["norm"]["lyrics"][1]
        n = m.dec_norms().detach().numpy(); rel = n[0] / (n.sum(0) + 1e-12)
        out = {}
        for kind, X in E.items():
            xl = torch.tensor((X - mu) / sc); xa = torch.zeros(len(X), m.W_enc[1].shape[0])
            with torch.no_grad(): F = m.encode([xl, xa]).numpy()
            act = F > 0
            r = {"mean_active": float(act.sum(1).mean()), "words_with_no_feature": int((act.sum(1) == 0).sum()),
                 "active_by_class": {c: float(act[:, msk].sum(1).mean()) for c, msk in
                                     [("shared", (rel >= .3) & (rel <= .7)), ("lyrics_only", rel > .9), ("audio_only", rel < .1)]}}
            if (act.sum(1) > 0).sum() > len(WORDS):
                s_cat, pred = cluster_scores(F, cat_id, len(WORDS)); s_q, _ = cluster_scores(F, quad_id, len(set(quad)))
                r |= {"categories": s_cat, "quadrants": s_q}
                # shared-only sub-code
                sh = (rel >= .3) & (rel <= .7)
                if (F[:, sh].sum(1) > 0).sum() > len(WORDS):
                    r["shared_only_categories"] = cluster_scores(F[:, sh], cat_id, len(WORDS))[0]
                r["clusters"] = {int(c): [words[i] for i in np.where(pred == c)[0]] for c in range(len(WORDS))}
            out[kind] = r
        res["crosscoders"][ck_path.split("/")[-2] + "/" + ck_path.split("/")[-1]] = out
        print(ck_path, {k: {kk: (round(vv["ari"], 3) if isinstance(vv, dict) and "ari" in vv else vv)
                            for kk, vv in v.items() if kk in ("categories", "quadrants", "mean_active", "shared_only_categories")}
                        for k, v in out.items()}, flush=True)
    print("baseline", json.dumps(res["baseline"]))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
