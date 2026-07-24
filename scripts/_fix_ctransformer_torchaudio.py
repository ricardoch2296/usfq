"""Arregla imports de ctransformer: torchaudio compatible con PyTorch 2.4 / NGC."""
import json
from pathlib import Path

path = Path(r"c:\Users\Administrador-\Desarrollo\usfq\talleres\ctransformer_urbansound.ipynb")
nb = json.loads(path.read_text(encoding="utf-8"))

new_imports = '''# torchaudio pinneado a 2.4 (el latest pide CUDA 13 y rompe en NGC 24.07)
%pip install -q "torchaudio==2.4.0" pytorch-lightning torchmetrics torchinfo pydub seaborn soundfile
import os, time, math
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchaudio
from torchaudio import transforms as T
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
import torchmetrics
from torchinfo import summary
import matplotlib.pyplot as plt
import seaborn as sns

pl.seed_everything(42)
print("torch", torch.__version__, "torchaudio", torchaudio.__version__)
print("CUDA:", torch.cuda.is_available())
'''

for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c.get("source", []))
    if "import torchaudio" in src and "%pip" in src:
        c["source"] = [line + "\n" for line in new_imports.splitlines()]
        c["source"][-1] = c["source"][-1].rstrip("\n")
        c["outputs"] = []
        c["execution_count"] = None
        print("patched imports cell")
    else:
        # limpiar outputs para re-run limpio
        c["outputs"] = []
        c["execution_count"] = None

path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", path)
