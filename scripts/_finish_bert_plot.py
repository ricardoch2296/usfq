"""Ejecuta solo el plot de BERT sobre el notebook remoto ya entrenado."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from nbformat.v4 import new_output

os.chdir("/workspace")

log_files = sorted(glob.glob("logs-bert-imdb/imdb-sentiment/version_*/metrics.csv"))
metrics_df = pd.read_csv(log_files[-1])
print("Columnas:", list(metrics_df.columns))

train_col = "train_loss_epoch" if "train_loss_epoch" in metrics_df.columns else "train_loss"
train_loss = metrics_df.dropna(subset=[train_col]).groupby("epoch")[train_col].mean()
val_loss = metrics_df.dropna(subset=["val_loss"]).groupby("epoch")["val_loss"].mean()

plt.figure(figsize=(8, 4))
plt.plot(train_loss.index, train_loss.values, label="Train Loss")
plt.plot(val_loss.index, val_loss.values, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train vs Validation Loss — IMDB")
plt.legend()
plt.tight_layout()
plt.savefig("bert_imdb_loss.png", dpi=120)
print("Saved bert_imdb_loss.png")
print(train_loss)
print(val_loss)
