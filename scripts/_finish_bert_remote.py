"""Completa plot + resumen de métricas BERT usando logs ya generados."""
import glob
import json
import os

import matplotlib.pyplot as plt
import pandas as pd

os.chdir("/home/rchaves/talleres")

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

# métricas clave
if "val_acc" in metrics_df.columns:
    print("Best val_acc:", metrics_df["val_acc"].max())
if "val_f1" in metrics_df.columns:
    print("Best val_f1:", metrics_df["val_f1"].max())
if "test_loss" in metrics_df.columns:
    print("test_loss rows:")
    print(metrics_df.dropna(subset=["test_loss"])[["epoch", "test_loss"]].tail())

# Extraer prints del notebook (test metrics)
nb = json.load(open("bert_imdb_sentiment.ipynb", encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    for o in c.get("outputs", []):
        if o.get("output_type") == "stream":
            text = "".join(o.get("text", []))
            if "Accuracy" in text or "Métricas" in text or "f1" in text.lower():
                print("--- from notebook cell", i, "---")
                print(text)
