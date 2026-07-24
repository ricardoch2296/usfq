#!/bin/bash
set -e
docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 nvcr.io/nvidia/pytorch:24.07-py3 bash -lc '
pip install -q torchaudio==2.4.0
python - <<PY
import torch, torchaudio
print("torch", torch.__version__)
print("ta", torchaudio.__version__)
w = torchaudio.transforms.MelSpectrogram(sample_rate=8000)(torch.randn(1, 16000))
print("mel", w.shape)
print("cuda", torch.cuda.is_available())
PY
'
