"""Lyrics embeddings from text models never trained on emotion, in the exact clip format of acts_dedup.npz, so
round4.py runs unchanged. Same lyric windows as extract_m4a.py (158 bert-base-cased tokens, stride 120, at most 8;
clip k of a song gets window k mod n). Models: bert-base-cased (masked mean of the last layer: the same network
Senti's lyrics model was fine-tuned from, before any emotion training) and sentence-transformers/all-mpnet-base-v2
(a general sentence encoder; masked mean, as the library does). Audio (MERT) is copied from acts_dedup.

    python crosscoder/extract_text.py --acts acts_dedup.npz --songs acts_m4a_full_songs.csv --tars T1,T2,... \
        --model bert-base-cased --out acts_basebert.npz
"""
import argparse, csv, tarfile
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, BertTokenizer

ap = argparse.ArgumentParser(); ap.add_argument("--acts"); ap.add_argument("--songs"); ap.add_argument("--tars")
ap.add_argument("--model"); ap.add_argument("--out"); ap.add_argument("--bs", type=int, default=128); a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d = np.load(a.acts); meta = d["meta"]; song = meta[:, 0].astype(int)
rows = {int(r["song"]): r["id"] for r in csv.DictReader(open(a.songs))}
want = {rows[s] for s in np.unique(song)}
text = {}
for t in a.tars.split(","):
    with tarfile.open(t) as tf:
        for m in tf:
            if m.name.endswith(".txt") and m.name[:-4] in want and m.name[:-4] not in text:
                text[m.name[:-4]] = tf.extractfile(m).read().decode("utf-8", "ignore")
    print(t, len(text), "/", len(want), flush=True)
btok = BertTokenizer.from_pretrained("bert-base-cased")
tok = AutoTokenizer.from_pretrained(a.model); model = AutoModel.from_pretrained(a.model).to(dev).eval()
if dev.type == "cuda": model.half()
win = {}
for s in np.unique(song):
    ids = btok(text.get(rows[s], ""), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    ws = list(range(0, max(len(ids) - 158, 0) + 1, 120))[:8]
    win[s] = [btok.decode(ids[w:w + 158]) for w in ws] or [""]
flat = [(s, j, t) for s, ws in win.items() for j, t in enumerate(ws)]
emb = {}
with torch.no_grad():
    for i in range(0, len(flat), a.bs):
        b = flat[i:i + a.bs]; x = tok([t for _, _, t in b], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
        h = model(**x).last_hidden_state.float(); m = x["attention_mask"].unsqueeze(-1).float()
        e = ((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
        for (s, j, _), v in zip(b, e): emb[(s, j)] = v
        if i % (a.bs * 200) == 0: print(i, "/", len(flat), flush=True)
L = np.zeros((len(song), next(iter(emb.values())).shape[0]), np.float16); k = 0
starts = np.r_[0, np.where(np.diff(song) != 0)[0] + 1, len(song)]
for lo, hi in zip(starts[:-1], starts[1:]):
    s = song[lo]; n = len(win[s])
    for c in range(hi - lo): L[lo + c] = emb[(s, c % n)]
np.savez(a.out, audio=d["audio"], lyrics=L, lyrics_pred=d["lyrics_pred"], meta=meta)
print("saved", a.out, L.shape, "songs missing text:", len(want) - len(text))
