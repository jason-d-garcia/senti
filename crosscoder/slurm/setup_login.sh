#!/bin/bash
# Run once on an ORC login node (internet without the proxy; downloads and installs only, per BYU_ORC_AGENTS.md).
# Creates the conda env, caches the three models, and downloads the previews into one tar.
set -euo pipefail
export CC=${CC:-$HOME/senti-cc/data} PYTHONNOUSERSITE=1 HF_HOME=$HOME/senti-cc/hf
mkdir -p $CC $HF_HOME
cd "$(dirname "$0")/../.."
module purge; module load miniforge3
eval "$(conda shell.bash hook)"
conda env list | grep -q '^senti-cc ' || mamba create -y -q -n senti-cc python=3.11
conda activate senti-cc
python -m pip install -q torch==2.4.1 transformers==4.45.2 nnAudio openai-whisper==20240930 imageio-ffmpeg \
    "numpy<2" scipy scikit-learn pandas matplotlib requests
python - <<'PY'
import whisper; whisper.load_model("turbo", device="cpu")
from transformers import AutoModel, Wav2Vec2FeatureExtractor, BertModel, BertTokenizer
AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
BertModel.from_pretrained("bert-base-cased"); BertTokenizer.from_pretrained("bert-base-cased")
PY
python crosscoder/extract.py download --out $CC
