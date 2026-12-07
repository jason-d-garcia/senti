"""Clip-level paired activations from Senti's two models, for the crosscoder.

For each catalogue song with an Apple preview (data/catalog_audio_scores.csv + data/previews.jsonl):
  1. download the 30 s preview (step `download`, run on a login node: compute nodes may have no internet);
  2. transcribe it with Whisper, keeping word timestamps;
  3. cut it into overlapping clips (10 s / 5 s hop, plus 5 s / 2.5 s hop as an ablation);
  4. per clip: audio = MERT-v1-95M layer-6 mean over time (the live audio head's input);
               lyrics = Senti's BERT valence-arousal model, pooler output (the live lyrics head's input),
                        read on the words sung inside that clip.

    python crosscoder/extract.py download --out $CC
    python crosscoder/extract.py embed --out $CC --bert va_model_state.bin --shard 0 --n-shards 4   # GPU
    python crosscoder/extract.py merge --out $CC

Writes $CC/acts_{clip}s.npz (audio, lyrics: float16 [N, 768]) and $CC/clips_{clip}s.csv (song, start, n_words).
Transcripts stay in $CC/transcripts (scratch only; lyrics are copyrighted and are never committed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLIPS = [(10.0, 5.0), (5.0, 2.5)]   # (length, hop) in seconds
MERT, MERT_SR, MERT_LAYER = "m-a-p/MERT-v1-95M", 24000, 6


def songs() -> list[dict]:
    import csv
    prev = {}
    for line in open(REPO / "data/previews.jsonl"):
        r = json.loads(line)
        if r.get("p"): prev[r["k"]] = r["p"][0]
    out = []
    for i, r in enumerate(csv.DictReader(open(REPO / "data/catalog_audio_scores.csv"))):
        k = f"{r['title']}\x00{r['artist']}"
        if k in prev:
            out.append({"song": len(out), "title": r["title"], "artist": r["artist"], "url": prev[k],
                        "file": hashlib.sha1(k.encode()).hexdigest()[:16] + ".m4a",
                        **{c: float(r[c]) for c in ["lyrics_v", "lyrics_a", "audio_v", "audio_a", "fused_v", "fused_a"]}})
    return out


def download(a):
    import requests
    d = Path(a.out) / "audio"; d.mkdir(parents=True, exist_ok=True)
    ss = songs(); bad = 0
    for s in ss:
        f = d / s["file"]
        if f.exists() and f.stat().st_size > 10_000: continue
        try:
            r = requests.get(s["url"], timeout=30); r.raise_for_status(); f.write_bytes(r.content)
        except Exception as e:
            bad += 1; print("fail", s["title"], repr(e)[:80])
    import csv
    with open(Path(a.out) / "songs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, [k for k in ss[0] if k != "url"], extrasaction="ignore"); w.writeheader(); w.writerows(ss)
    print(f"{len(ss)} songs, {bad} failed downloads")


def decode(path: Path, sr: int):
    import subprocess
    import imageio_ffmpeg
    import numpy as np
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "quiet", "-i", str(path), "-f", "f32le",
                          "-ac", "1", "-ar", str(sr), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def embed(a):
    import csv
    import numpy as np
    import torch
    import whisper
    from torch import nn
    from transformers import AutoModel, BertModel, BertTokenizer, Wav2Vec2FeatureExtractor

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); (out / "transcripts").mkdir(exist_ok=True); (out / "shards").mkdir(exist_ok=True)
    ss = [s for s in csv.DictReader(open(out / "songs.csv"))][a.shard::a.n_shards]
    if a.limit: ss = ss[:a.limit]

    asr = whisper.load_model(a.whisper, device=dev)
    proc = Wav2Vec2FeatureExtractor.from_pretrained(MERT, trust_remote_code=True)
    mert = AutoModel.from_pretrained(MERT, trust_remote_code=True).to(dev).eval()

    class VARegressor(nn.Module):   # same as scripts/modal_finetune.py, so the checkpoint loads as is
        def __init__(self):
            super().__init__()
            self.bert = BertModel.from_pretrained("bert-base-cased")
            self.drop = nn.Dropout(p=0.3)
            self.out = nn.Linear(self.bert.config.hidden_size, 2)
    tok = BertTokenizer.from_pretrained("bert-base-cased")
    va = VARegressor(); va.load_state_dict(torch.load(a.bert, map_location="cpu")); va.to(dev).eval()

    @torch.no_grad()
    def bert_pool(texts):
        enc = tok(texts, max_length=160, truncation=True, padding=True, return_tensors="pt").to(dev)
        pooled = va.bert(**enc)["pooler_output"]
        return pooled.float().cpu().numpy(), torch.tanh(va.out(pooled)).float().cpu().numpy()

    @torch.no_grad()
    def mert_pool(waves):
        x = proc(waves, sampling_rate=MERT_SR, return_tensors="pt", padding=True)["input_values"].to(dev)
        h = mert(x, output_hidden_states=True).hidden_states[MERT_LAYER]
        return h.mean(1).float().cpu().numpy()

    res = {c: {"audio": [], "lyrics": [], "pred": [], "meta": []} for c, _ in CLIPS}
    for n, s in enumerate(ss):
        f = out / "audio" / s["file"]
        if not f.exists(): continue
        tpath = out / "transcripts" / (s["file"] + ".json")
        if tpath.exists():
            words = json.load(open(tpath))
        else:
            r = asr.transcribe(str(f), language="en", word_timestamps=True, condition_on_previous_text=False,
                               fp16=dev.type == "cuda")
            words = [(w["word"].strip(), w["start"], w["end"]) for seg in r["segments"]
                     if seg["no_speech_prob"] < 0.6 for w in seg.get("words", [])]
            json.dump(words, open(tpath, "w"))
        wav = decode(f, MERT_SR); dur = len(wav) / MERT_SR
        for clip, hop in CLIPS:
            starts = [i * hop for i in range(int((dur - clip) // hop) + 1)]
            if not starts: continue
            texts = [" ".join(w for w, ws, we in words if t <= (ws + we) / 2 < t + clip) for t in starts]
            waves = [wav[int(t * MERT_SR):int((t + clip) * MERT_SR)] for t in starts]
            A = mert_pool(waves); L, P = bert_pool([t if t else "" for t in texts])
            R = res[clip]; R["audio"].append(A); R["lyrics"].append(L); R["pred"].append(P)
            R["meta"] += [(int(s["song"]), t, len(x.split())) for t, x in zip(starts, texts)]
        if n % 50 == 0: print(f"shard {a.shard}: {n}/{len(ss)}", flush=True)

    for clip, _ in CLIPS:
        R = res[clip]
        np.savez(out / "shards" / f"acts_{clip:g}s_{a.shard}.npz",
                 audio=np.concatenate(R["audio"]).astype(np.float16), lyrics=np.concatenate(R["lyrics"]).astype(np.float16),
                 lyrics_pred=np.concatenate(R["pred"]).astype(np.float32), meta=np.array(R["meta"], dtype=np.float64))


def merge(a):
    import numpy as np
    out = Path(a.out)
    for clip, _ in CLIPS:
        parts = sorted((out / "shards").glob(f"acts_{clip:g}s_*.npz"))
        d = [np.load(p) for p in parts]
        cat = {k: np.concatenate([x[k] for x in d]) for k in ["audio", "lyrics", "lyrics_pred", "meta"]}
        o = np.lexsort((cat["meta"][:, 1], cat["meta"][:, 0]))
        np.savez(out / f"acts_{clip:g}s.npz", **{k: v[o] for k, v in cat.items()})
        m = cat["meta"][o]
        print(f"{clip:g}s clips: {len(m)} from {len(set(m[:, 0]))} songs; "
              f"{(m[:, 2] >= 3).mean():.0%} have >= 3 words")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["download", "embed", "merge"])
    p.add_argument("--out", default=os.environ.get("CC", "cc_data"))
    p.add_argument("--bert", default="va_model_state.bin")
    p.add_argument("--whisper", default="turbo")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    {"download": download, "embed": embed, "merge": merge}[a.step](a)
