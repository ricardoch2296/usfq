"""Reconstruye ctransformer_urbansound.ipynb sin torchaudio (soundfile+librosa)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []

def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))

def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))

md("# Parte 2: CTransformer — UrbanSound8K\n\nCNN del CRNN + TransformerEncoder (`torch.nn`).\nAudio con `soundfile` + `librosa` (sin torchaudio).")

code("""
%pip install -q pytorch-lightning torchmetrics torchinfo pydub seaborn soundfile librosa
import os, time, math
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import librosa
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
import torchmetrics
from torchinfo import summary
import matplotlib.pyplot as plt

pl.seed_everything(42)
print("torch", torch.__version__, "CUDA", torch.cuda.is_available())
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
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64
ENABLE_PROGRESS_BAR = False
""")

code("""
if os.path.exists(ANNOTATIONS_FILE):
    print("UrbanSound8K ya existe")
else:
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
        raise FileNotFoundError("No se encontro UrbanSound8K")
assert os.path.exists(ANNOTATIONS_FILE)
""")

code("""
def calculate_mel_spec_dims(max_len_sec, sample_rate, hop_length, n_mels):
    n_samples = int(max_len_sec * sample_rate)
    n_frames = n_samples // hop_length + 1
    return (1, n_mels, n_frames)

EXPECTED_INPUT_DIM = calculate_mel_spec_dims(MAX_LEN_SEC, SAMPLE_RATE, HOP_LENGTH, N_MELS)
print("EXPECTED_INPUT_DIM", EXPECTED_INPUT_DIM)


def load_mono(path, target_sr):
    y, sr = sf.read(path, always_2d=True)
    y = y.mean(axis=1).astype(np.float32)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y


def waveform_to_mel_db(y, sr):
    # y: 1D numpy
    if len(y) < N_FFT:
        y = np.pad(y, (0, N_FFT - len(y)))
    max_samples = int(MAX_LEN_SEC * sr)
    if len(y) > max_samples:
        y = y[:max_samples]
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    return torch.tensor(S_db, dtype=torch.float32).unsqueeze(0)  # (1, n_mels, T)
""")

code("""
class UrbanSoundDataset(Dataset):
    def __init__(self, annotations_file, audio_dir, target_sample_rate, folds=None):
        self.annotations = pd.read_csv(annotations_file)
        if folds is not None:
            self.annotations = self.annotations[self.annotations["fold"].isin(folds)].reset_index(drop=True)
        self.audio_dir = audio_dir
        self.target_sample_rate = target_sample_rate

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        row = self.annotations.iloc[index]
        path = os.path.join(self.audio_dir, f"fold{int(row['fold'])}", row["slice_file_name"])
        label = int(row["classID"])
        y = load_mono(path, self.target_sample_rate)
        mel = waveform_to_mel_db(y, self.target_sample_rate)
        return mel, label


def pad_collate_fn(batch):
    mels, labels = zip(*batch)
    lengths = torch.tensor([m.shape[-1] for m in mels], dtype=torch.int64)
    max_t = int(lengths.max())
    padded, masks = [], []
    for m, L in zip(mels, lengths):
        if m.shape[-1] < max_t:
            m = nn.functional.pad(m, (0, max_t - m.shape[-1]))
        padded.append(m)
        mask = torch.zeros(max_t, dtype=torch.bool)
        mask[:L] = True
        masks.append(mask)
    features = torch.stack(padded)
    for i in range(features.size(0)):
        valid = features[i, :, :, : lengths[i]]
        mean = valid.mean()
        std = valid.std().clamp(min=1e-5)
        features[i] = (features[i] - mean) / std
    return features, lengths, torch.stack(masks), torch.tensor(labels, dtype=torch.long)


class UrbanSound8KDataModule(pl.LightningDataModule):
    def __init__(self, csv_file, root_dir, batch_size, num_workers, sample_rate):
        super().__init__()
        self.csv_file = csv_file
        self.root_dir = root_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.sample_rate = sample_rate

    def setup(self, stage=None):
        self.train_ds = UrbanSoundDataset(self.csv_file, self.root_dir, self.sample_rate, folds=list(range(1, 9)))
        self.val_ds = UrbanSoundDataset(self.csv_file, self.root_dir, self.sample_rate, folds=[9])
        self.test_ds = UrbanSoundDataset(self.csv_file, self.root_dir, self.sample_rate, folds=[10])
        print("train/val/test:", len(self.train_ds), len(self.val_ds), len(self.test_ds))

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True,
                          num_workers=self.num_workers, collate_fn=pad_collate_fn)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False,
                          num_workers=self.num_workers, collate_fn=pad_collate_fn)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False,
                          num_workers=self.num_workers, collate_fn=pad_collate_fn)

data_module = UrbanSound8KDataModule(ANNOTATIONS_FILE, AUDIO_DIR, BATCH_SIZE, NUM_WORKERS, SAMPLE_RATE)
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
        return self.dropout(x + self.pe[:, : x.size(1)])


class CTransformer(nn.Module):
    def __init__(self, input_dim, num_classes=10, d_model=256, nhead=8, num_layers=2,
                 dim_feedforward=512, dropout=0.1):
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
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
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
    def __init__(self, input_dim, num_classes, lr, d_model=256, nhead=8, num_layers=2,
                 dim_feedforward=512, dropout=0.1):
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
train_col = "train_loss_epoch" if "train_loss_epoch" in metrics.columns else "train_loss"
train_loss = metrics.dropna(subset=[train_col]).groupby("epoch")[train_col].mean()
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
- `nn.TransformerEncoder` (no decoder): clasificamos, no generamos.
- Positional encoding porque el Transformer no tiene orden implícito.
- Media temporal mask-aware antes de la cabeza lineal.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = Path(r"c:\Users\Administrador-\Desarrollo\usfq\talleres\ctransformer_urbansound.ipynb")
nbf.write(nb, out)
print("Wrote", out, "cells", len(cells))
