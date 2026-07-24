# Genera talleres/bert_imdb_sentiment.ipynb (Parte 1 del taller BERT)
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))

def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Parte 1: Fine-tuning BERT — Clasificación de sentimiento (IMDB)

Adaptación del pipeline de BERT + PyTorch Lightning al dataset **IMDB Movie Reviews**
(50,000 reseñas, sentimiento binario: positive / negative).
""")

md("""
## Preguntas del enunciado

**1. ¿Multi-label o multi-class? ¿Cómo cambia la loss?**

Es **multi-class** (2 clases mutuamente excluyentes: positiva o negativa). No es multi-label porque una reseña no puede ser positiva y negativa a la vez. Por eso usamos `CrossEntropyLoss` (softmax sobre las clases) en vez de `BCEWithLogitsLoss` (sigmoid independiente por etiqueta).

**2. ¿Hace falta resampling o weighted loss?**

No. IMDB viene balanceado (~25k positivas y ~25k negativas). La distribución no pide undersampling ni pesos en la loss.

**3. Métricas en test**

Al final del notebook se reportan accuracy, F1-score y la matriz de confusión sobre el conjunto de test.
""")

md("## Imports y configuración")

code("""
%pip install transformers pytorch-lightning torchmetrics datasets scikit-learn seaborn --quiet
""")

code("""
import os
os.environ["HF_TOKEN"] = ""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from transformers import BertTokenizerFast as BertTokenizer, BertModel, get_linear_schedule_with_warmup
from datasets import load_dataset

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
from torchmetrics import Accuracy, F1Score

from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

%matplotlib inline

RANDOM_SEED = 42
pl.seed_everything(RANDOM_SEED)
""")

md("## Dataset IMDB")

code("""
# Train+test oficiales de IMDB (HF datasets)
raw = load_dataset("stanfordnlp/imdb")

train_full = pd.DataFrame({
    "text": raw["train"]["text"],
    "label": raw["train"]["label"],
})
test_df = pd.DataFrame({
    "text": raw["test"]["text"],
    "label": raw["test"]["label"],
})

# Split train -> train / val (85 / 15)
train_df = train_full.sample(frac=0.85, random_state=RANDOM_SEED)
val_df = train_full.drop(train_df.index)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

LABEL_NAMES = ["negative", "positive"]
print("Train:", len(train_df), "| Val:", len(val_df), "| Test:", len(test_df))
print("Train label counts:\\n", train_df["label"].value_counts().sort_index())
print("Test label counts:\\n", test_df["label"].value_counts().sort_index())
train_df.head()
""")

code("""
# Distribución de clases (balanceada -> no hace falta resampling)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, df, title in zip(axes, [train_df, test_df], ["Train", "Test"]):
    counts = df["label"].value_counts().sort_index()
    ax.bar([LABEL_NAMES[i] for i in counts.index], counts.values, color=["#3d7ebf", "#2ca02c"])
    ax.set_title(f"Distribución — {title}")
    ax.set_ylabel("N muestras")
plt.tight_layout()
plt.show()
""")

md("## Tokenización")

code("""
BERT_MODEL_NAME = "bert-base-cased"
tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
MAX_TOKEN_COUNT = 256  # más corto que 512 para caber bien en GPU
""")

code("""
sample_text = train_df.iloc[0]["text"]
print(sample_text[:400])
encoding = tokenizer.encode_plus(
    sample_text,
    add_special_tokens=True,
    max_length=MAX_TOKEN_COUNT,
    return_token_type_ids=False,
    padding="max_length",
    truncation=True,
    return_attention_mask=True,
    return_tensors="pt",
)
encoding["input_ids"].shape, encoding["attention_mask"].shape
""")

md("## Dataset y DataModule")

code("""
class IMDBDataset(Dataset):
    def __init__(self, data, tokenizer, max_token_len=256):
        self.data = data
        self.tokenizer = tokenizer
        self.max_token_len = max_token_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        text = row["text"]
        label = int(row["label"])
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_token_len,
            return_token_type_ids=False,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return dict(
            text=text,
            input_ids=encoding["input_ids"].flatten(),
            attention_mask=encoding["attention_mask"].flatten(),
            labels=torch.tensor(label, dtype=torch.long),
        )


class IMDBDataModule(pl.LightningDataModule):
    def __init__(self, train_df, val_df, test_df, tokenizer, batch_size=16, max_token_len=256):
        super().__init__()
        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_token_len = max_token_len

    def setup(self, stage=None):
        self.train_dataset = IMDBDataset(self.train_df, self.tokenizer, self.max_token_len)
        self.val_dataset = IMDBDataset(self.val_df, self.tokenizer, self.max_token_len)
        self.test_dataset = IMDBDataset(self.test_df, self.tokenizer, self.max_token_len)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=2)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=2)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=2)
""")

code("""
N_EPOCHS = 3
BATCH_SIZE = 16
PATIENCE = 2

data_module = IMDBDataModule(
    train_df, val_df, test_df, tokenizer,
    batch_size=BATCH_SIZE,
    max_token_len=MAX_TOKEN_COUNT,
)
""")

md("""
## Modelo BERT para clasificación multi-class

Misma idea que el notebook de toxic comments: BERT + cabeza lineal sobre el vector `[CLS]`.
Cambio principal: `n_classes=2` y `CrossEntropyLoss` (no BCE).
""")

code("""
class IMDBSentimentClassifier(pl.LightningModule):
    def __init__(self, n_classes=2, n_training_steps=None, n_warmup_steps=None):
        super().__init__()
        self.bert = BertModel.from_pretrained(BERT_MODEL_NAME, return_dict=True)
        self.classifier = nn.Linear(self.bert.config.hidden_size, n_classes)
        self.criterion = nn.CrossEntropyLoss()
        self.n_training_steps = n_training_steps
        self.n_warmup_steps = n_warmup_steps
        self.acc = Accuracy(task="multiclass", num_classes=n_classes)
        self.f1 = F1Score(task="multiclass", num_classes=n_classes, average="macro")
        self.test_preds = []
        self.test_labels = []

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.classifier(out.pooler_output)
        return logits

    def training_step(self, batch, batch_idx):
        logits = self(batch["input_ids"], batch["attention_mask"])
        loss = self.criterion(logits, batch["labels"])
        self.log("train_loss", loss, prog_bar=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        logits = self(batch["input_ids"], batch["attention_mask"])
        loss = self.criterion(logits, batch["labels"])
        preds = torch.argmax(logits, dim=1)
        self.acc.update(preds, batch["labels"])
        self.f1.update(preds, batch["labels"])
        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        self.log("val_acc", self.acc, prog_bar=True, on_epoch=True)
        self.log("val_f1", self.f1, prog_bar=True, on_epoch=True)

    def test_step(self, batch, batch_idx):
        logits = self(batch["input_ids"], batch["attention_mask"])
        loss = self.criterion(logits, batch["labels"])
        preds = torch.argmax(logits, dim=1)
        self.test_preds.append(preds.detach().cpu())
        self.test_labels.append(batch["labels"].detach().cpu())
        self.log("test_loss", loss, on_epoch=True)
        return loss

    def on_test_epoch_end(self):
        preds = torch.cat(self.test_preds).numpy()
        labels = torch.cat(self.test_labels).numpy()
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="macro")
        print("\\n=== Métricas en TEST ===")
        print(f"Accuracy: {acc:.4f}")
        print(f"F1 (macro): {f1:.4f}")
        print(classification_report(labels, preds, target_names=LABEL_NAMES))
        cm = confusion_matrix(labels, preds)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
        plt.xlabel("Predicho")
        plt.ylabel("Real")
        plt.title("Matriz de confusión — Test")
        plt.tight_layout()
        plt.show()
        self.test_preds.clear()
        self.test_labels.clear()

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=2e-5)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.n_warmup_steps,
            num_training_steps=self.n_training_steps,
        )
        return dict(
            optimizer=optimizer,
            lr_scheduler=dict(scheduler=scheduler, interval="step"),
        )
""")

code("""
steps_per_epoch = len(train_df) // BATCH_SIZE
total_training_steps = steps_per_epoch * N_EPOCHS
warmup_steps = total_training_steps // 5
print("steps/epoch:", steps_per_epoch, "| total:", total_training_steps, "| warmup:", warmup_steps)

model = IMDBSentimentClassifier(
    n_classes=2,
    n_warmup_steps=warmup_steps,
    n_training_steps=total_training_steps,
)
""")

md("## Entrenamiento (early stopping + checkpoint)")

code("""
import time

class SimpleEpochProgressCallback(pl.Callback):
    def __init__(self):
        super().__init__()
        self.epoch_start_time = None

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start_time = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        t = time.time() - self.epoch_start_time if self.epoch_start_time else 0
        parts = [f"Epoch {trainer.current_epoch + 1}/{trainer.max_epochs}"]
        for k in ["train_loss", "val_loss", "val_acc", "val_f1"]:
            v = trainer.callback_metrics.get(k)
            if v is not None:
                parts.append(f"{k}: {float(v):.4f}")
        parts.append(f"Time: {t:.1f}s")
        print(" | ".join(parts))

logger = CSVLogger(save_dir="logs-bert-imdb/", name="imdb-sentiment")
checkpoint_callback = ModelCheckpoint(
    save_top_k=1, save_last=True, monitor="val_loss", mode="min", verbose=True
)
early_stopping_callback = EarlyStopping(monitor="val_loss", patience=PATIENCE)
epoch_progress = SimpleEpochProgressCallback()

trainer = pl.Trainer(
    logger=logger,
    callbacks=[checkpoint_callback, early_stopping_callback, epoch_progress],
    max_epochs=N_EPOCHS,
    accelerator="auto",
    devices="auto",
    log_every_n_steps=50,
    enable_progress_bar=False,
)

trainer.fit(model, data_module)
""")

md("## Evaluación en test")

code("""
trainer.test(ckpt_path="best", datamodule=data_module)
""")

code("""
import glob

log_files = sorted(glob.glob("logs-bert-imdb/imdb-sentiment/version_*/metrics.csv"))
metrics_df = pd.read_csv(log_files[-1])
train_loss = metrics_df.dropna(subset=["train_loss"]).groupby("epoch")["train_loss"].mean()
val_loss = metrics_df.dropna(subset=["val_loss"]).groupby("epoch")["val_loss"].mean()

plt.figure(figsize=(8, 4))
plt.plot(train_loss.index, train_loss.values, label="Train Loss")
plt.plot(val_loss.index, val_loss.values, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train vs Validation Loss — IMDB")
plt.legend()
plt.tight_layout()
plt.show()
""")

md("""
## Limitaciones y posibles mejoras

- Truncar a 256 tokens puede cortar reseñas largas.
- Probar `bert-base-uncased` o un max length mayor (512) si hay más GPU.
- Ajustar el learning rate o congelar capas bajas de BERT al inicio.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
path = r"c:\Users\Administrador-\Desarrollo\usfq\talleres\bert_imdb_sentiment.ipynb"
nbf.write(nb, path)
print("Wrote", path, "cells=", len(cells))
