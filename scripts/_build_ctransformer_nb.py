"""Notebook ejecutable solo Parte 2 (CTransformer), reutilizando pipeline UrbanSound8K."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []

def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))

def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))

md("# Parte 2: CTransformer — UrbanSound8K\n\nCNN del CRNN + TransformerEncoder (`torch.nn`).")

code("""
%pip install -q torchaudio pytorch-lightning torchmetrics torchinfo pydub seaborn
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
print("CUDA:", torch.cuda.is_available())
""")

code("""
BATCH_SIZE = 32
NUM_EPOCHS_CT = 40
LEARNING_RATE = 0.0001
NUM_WORKERS = 0
NUM_CLASSES = 10
ANNOTATIONS_FILE = "./UrbanSound8K/metadata/UrbanSound8K.csv"
AUDIO_DIR = "./UrbanSound8K/audio/"
SAMPLE_RATE = 8000
MAX_LEN_SEC = 4
ENABLE_PROGRESS_BAR = False
""")

code("""
# Dataset: symlink o descarga
if os.path.exists(ANNOTATIONS_FILE):
    print("UrbanSound8K ya existe")
else:
    # Intentar copiar/symlink desde otra ruta del servidor
    candidates = [
        "/home/kcardenasl/Deep_Learning/CRNN/UrbanSound8K",
        "/workspace/UrbanSound8K",
    ]
    linked = False
    for src in candidates:
        if os.path.exists(os.path.join(src, "metadata", "UrbanSound8K.csv")):
            if not os.path.exists("./UrbanSound8K"):
                os.symlink(src, "./UrbanSound8K")
            print("Symlink ->", src)
            linked = True
            break
    if not linked:
        print("Descargando UrbanSound8K (Zenodo)...")
        import urllib.request, tarfile
        url = "https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz"
        tgz = "urban8k.tgz"
        urllib.request.urlretrieve(url, tgz)
        with tarfile.open(tgz, "r:gz") as tar:
            tar.extractall(".")
        print("Listo")
assert os.path.exists(ANNOTATIONS_FILE)
""")

code("""
# Mel spectrogram (igual que CRNN)
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64
mel_spectrogram = nn.Sequential(
    T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS),
    T.AmplitudeToDB(stype="power", top_db=80),
)

def calculate_mel_spec_dims(max_len_sec, sample_rate, hop_length, n_mels):
    n_samples = int(max_len_sec * sample_rate)
    n_frames = n_samples // hop_length + 1
    return (1, n_mels, n_frames)

EXPECTED_INPUT_DIM = calculate_mel_spec_dims(MAX_LEN_SEC, SAMPLE_RATE, HOP_LENGTH, N_MELS)
print("EXPECTED_INPUT_DIM", EXPECTED_INPUT_DIM)
""")

code("""
class UrbanSoundDataset(Dataset):
    def __init__(self, annotations_file, audio_dir, transformation, target_sample_rate, max_len_sec, folds=None):
        self.annotations = pd.read_csv(annotations_file)
        if folds is not None:
            self.annotations = self.annotations[self.annotations["fold"].isin(folds)].reset_index(drop=True)
        self.audio_dir = audio_dir
        self.transformation = transformation
        self.target_sample_rate = target_sample_rate
        self.max_len_sec = max_len_sec
        self.n_fft = N_FFT

    def __len__(self):
        return len(self.annotations)

    def _get_audio_path(self, index):
        fold = f"fold{self.annotations.iloc[index, 5]}"
        return os.path.join(self.audio_dir, fold, self.annotations.iloc[index, 0])

    def __getitem__(self, index):
        path = self._get_audio_path(index)
        label = int(self.annotations.iloc[index, 6])
        signal, sr = torchaudio.load(path)
        if sr != self.target_sample_rate:
            signal = T.Resample(sr, self.target_sample_rate)(signal)
        if signal.shape[0] > 1:
            signal = torch.mean(signal, dim=0, keepdim=True)
        # mínimo para MelSpectrogram center=True
        if signal.shape[1] < self.n_fft:
            signal = nn.functional.pad(signal, (0, self.n_fft - signal.shape[1]))
        # recortar a max_len
        max_samples = int(self.max_len_sec * self.target_sample_rate)
        if signal.shape[1] > max_samples:
            signal = signal[:, :max_samples]
        mel = self.transformation(signal)  # (1, n_mels, time)
        return mel, label


def pad_collate_fn(batch):
    mels, labels = zip(*batch)
    lengths = torch.tensor([m.shape[-1] for m in mels], dtype=torch.int64)
    max_t = int(lengths.max())
    padded = []
    masks = []
    for m, L in zip(mels, lengths):
        pad_t = max_t - m.shape[-1]
        if pad_t > 0:
            m = nn.functional.pad(m, (0, pad_t))
        padded.append(m)
        mask = torch.zeros(max_t, dtype=torch.bool)
        mask[:L] = True
        masks.append(mask)
    features = torch.stack(padded)  # (B, 1, n_mels, T)
    # normalizar por muestra
    for i in range(features.size(0)):
        valid = features[i, :, :, : lengths[i]]
        mean = valid.mean()
        std = valid.std().clamp(min=1e-5)
        features[i] = (features[i] - mean) / std
    mask = torch.stack(masks)
    labels = torch.tensor(labels, dtype=torch.long)
    return features, lengths, mask, labels


class UrbanSound8KDataModule(pl.LightningDataModule):
    def __init__(self, csv_file, root_dir, transformation, batch_size, num_workers, sample_rate, max_len_sec):
        super().__init__()
        self.csv_file = csv_file
        self.root_dir = root_dir
        self.transformation = transformation
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.sample_rate = sample_rate
        self.max_len_sec = max_len_sec

    def setup(self, stage=None):
        # folds 1-8 train, 9 val, 10 test (común en US8K)
        self.train_ds = UrbanSoundDataset(self.csv_file, self.root_dir, self.transformation, self.sample_rate, self.max_len_sec, folds=list(range(1, 9)))
        self.val_ds = UrbanSoundDataset(self.csv_file, self.root_dir, self.transformation, self.sample_rate, self.max_len_sec, folds=[9])
        self.test_ds = UrbanSoundDataset(self.csv_file, self.root_dir, self.transformation, self.sample_rate, self.max_len_sec, folds=[10])
        print("train/val/test:", len(self.train_ds), len(self.val_ds), len(self.test_ds))

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=pad_collate_fn)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=pad_collate_fn)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=pad_collate_fn)

data_module = UrbanSound8KDataModule(
    ANNOTATIONS_FILE, AUDIO_DIR, mel_spectrogram, BATCH_SIZE, NUM_WORKERS, SAMPLE_RATE, MAX_LEN_SEC
)
data_module.setup()
""")

code("""
class Reshape(nn.Module):
    def forward(self, x):
        b, c, h, w = x.shape
        x = x.permute(0, 3, 1, 2).contiguous()
        return x.view(b, w, c * h)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class CTransformer(nn.Module):
    def __init__(self, input_dim, num_classes=10, d_model=256, nhead=8, num_layers=2, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_dim[0], 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d((2, 1)), nn.Dropout2d(0.1),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2, 1)), nn.Dropout2d(0.25),
        )
        with torch.no_grad():
            out = self.conv_layers(torch.zeros(1, *input_dim))
            self.cnn_feat_dim = out.shape[1] * out.shape[2]
        self.reshape = Reshape()
        self.input_proj = nn.Linear(self.cnn_feat_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, 128)
        self.relu = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x, lengths=None, mask=None):
        if lengths is None:
            lengths = torch.full((x.size(0),), x.size(-1), dtype=torch.int64, device=x.device)
        x = self.reshape(self.conv_layers(x))
        x = self.pos_encoding(self.input_proj(x))
        T = x.size(1)
        if mask is None:
            key_padding_mask = torch.arange(T, device=x.device).unsqueeze(0) >= lengths.to(x.device).unsqueeze(1)
        else:
            key_padding_mask = ~mask
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)
        valid = (~key_padding_mask).unsqueeze(-1).to(x.dtype)
        x = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout2(x)
        return self.fc2(x)
""")

code("""
class Lightning_CTransformer(pl.LightningModule):
    def __init__(self, input_dim, num_classes, lr, d_model=256, nhead=8, num_layers=2, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.learning_rate = lr
        self.classes = num_classes
        self.model = CTransformer(input_dim, num_classes, d_model, nhead, num_layers, dim_feedforward, dropout)
        self.save_hyperparameters(ignore=["model"])
        self.train_acc = torchmetrics.Accuracy(num_classes=num_classes, task="multiclass")
        self.val_acc = torchmetrics.Accuracy(num_classes=num_classes, task="multiclass")
        self.test_acc = torchmetrics.Accuracy(num_classes=num_classes, task="multiclass")

    def forward(self, x, lengths=None, mask=None):
        return self.model(x, lengths=lengths, mask=mask)

    def _shared_step(self, batch):
        features, lengths, mask, labels = batch
        logits = self(features, lengths=lengths, mask=mask)
        loss = nn.functional.cross_entropy(logits, labels)
        preds = torch.argmax(logits, dim=1)
        return loss, labels, preds

    def training_step(self, batch, batch_idx):
        loss, y, pred = self._shared_step(batch)
        self.log("train_loss", loss)
        self.train_acc(pred, y)
        self.log("train_acc", self.train_acc, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, y, pred = self._shared_step(batch)
        self.log("val_loss", loss)
        self.val_acc(pred, y)
        self.log("val_acc", self.val_acc, on_epoch=True, on_step=False, prog_bar=True)

    def test_step(self, batch, batch_idx):
        loss, y, pred = self._shared_step(batch)
        self.test_acc(pred, y)
        self.log("test_acc", self.test_acc, on_epoch=True, on_step=False)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5, min_lr=1e-6)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "monitor": "val_loss", "interval": "epoch"}}


class SimpleEpochProgressCallback(pl.Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        parts = [f"Epoch {trainer.current_epoch+1}/{trainer.max_epochs}"]
        for k in ["train_loss", "val_loss", "val_acc"]:
            if k in m:
                parts.append(f"{k}: {float(m[k]):.4f}")
        print(" | ".join(parts))
""")

code("""
ctrans_model = Lightning_CTransformer(EXPECTED_INPUT_DIM, NUM_CLASSES, LEARNING_RATE)
summary(ctrans_model.model, input_size=(BATCH_SIZE, *EXPECTED_INPUT_DIM))

callback_check = ModelCheckpoint(save_top_k=1, save_last=True, mode="min", monitor="val_loss")
callback_early = EarlyStopping(monitor="val_loss", patience=15, mode="min", verbose=True)
logger = CSVLogger(save_dir="logs/", name="ctransformer-urbansound8k")

trainer = pl.Trainer(
    max_epochs=NUM_EPOCHS_CT,
    callbacks=[callback_check, callback_early, SimpleEpochProgressCallback()],
    accelerator="auto", devices="auto",
    logger=logger, log_every_n_steps=10, enable_progress_bar=ENABLE_PROGRESS_BAR,
)
t0 = time.time()
trainer.fit(ctrans_model, datamodule=data_module)
print(f"Training minutes: {(time.time()-t0)/60:.2f}")
""")

code("""
metrics = pd.read_csv(os.path.join(logger.log_dir, "metrics.csv"))
train_loss = metrics.dropna(subset=["train_loss"]).groupby("epoch")["train_loss"].mean()
val_loss = metrics.dropna(subset=["val_loss"]).groupby("epoch")["val_loss"].mean()
val_acc = metrics.dropna(subset=["val_acc"]).groupby("epoch")["val_acc"].mean()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(train_loss.index, train_loss.values, label="train")
ax[0].plot(val_loss.index, val_loss.values, label="val")
ax[0].legend(); ax[0].set_title("Loss")
ax[1].plot(val_acc.index, val_acc.values); ax[1].set_title("Val Acc")
plt.tight_layout(); plt.show()
trainer.test(ctrans_model, datamodule=data_module, ckpt_path="best")
""")

md("""
### Notas

- Encoder (no decoder): clasificamos la secuencia, no generamos.
- Positional encoding porque el Transformer no tiene orden implícito.
- Media temporal mask-aware para resumir frames antes de la cabeza lineal.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = Path(r"c:\Users\Administrador-\Desarrollo\usfq\talleres\ctransformer_urbansound.ipynb")
nbf.write(nb, out)
print("Wrote", out, "cells", len(cells))
