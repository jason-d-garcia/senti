#!/bin/bash
# Run once on the ORC login node (it has internet; compute nodes may not).
# Makes a venv, caches the three models, downloads the previews.
set -euo pipefail
export CC=${CC:-$HOME/compute/senti_cc}; mkdir -p $CC
cd "$(dirname "$0")/../.."
module load python/3.11 2>/dev/null || module load python 2>/dev/null || true
python3 -m venv $CC/venv && source $CC/venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.4.1 transformers==4.45.2 nnAudio openai-whisper==20240930 imageio-ffmpeg \
    "numpy<2" scipy scikit-learn pandas matplotlib requests
export HF_HOME=$CC/hf
python - <<'PY'
import whisper; whisper.load_model("turbo", download_root=None)
from transformers import AutoModel, Wav2Vec2FeatureExtractor, BertModel, BertTokenizer
AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
BertModel.from_pretrained("bert-base-cased"); BertTokenizer.from_pretrained("bert-base-cased")
PY
python crosscoder/extract.py download --out $CC
echo "now copy va_model_state.bin to $CC/ and submit slurm/extract.sbatch"
