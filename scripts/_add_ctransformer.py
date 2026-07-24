"""Agrega sección CTransformer a crnn.ipynb (antes de la actividad ESC-50)."""
import json
from pathlib import Path
import nbformat as nbf

path = Path(r"c:\Users\Administrador-\Desarrollo\usfq\talleres\crnn.ipynb")
nb = nbf.read(path, as_version=4)

# Buscar celda de ESC-50 para insertar antes
insert_at = None
for i, c in enumerate(nb.cells):
    src = "".join(c.get("source", []))
    if "Student Activity: Environmental Sound Classification with ESC-50" in src:
        insert_at = i
        break
if insert_at is None:
    insert_at = len(nb.cells)

# Evitar duplicar si ya existe
for c in nb.cells:
    if "class CTransformer" in "".join(c.get("source", [])):
        print("CTransformer ya existe, no se duplica")
        raise SystemExit(0)

new_cells = []

def md(s):
    new_cells.append(nbf.v4.new_markdown_cell(s.strip()))

def code(s):
    new_cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Parte 2: CTransformer (CNN + Transformer) — UrbanSound8K

Reemplazamos el LSTM del CRNN por un bloque Transformer (`torch.nn`), manteniendo el mismo backbone CNN.
""")

md("""
### Decisiones de diseño (breves)

- Usamos `nn.TransformerEncoder` (no el decoder): la tarea es **clasificar** una secuencia existente, no generar tokens.
- Después del encoder, colapsamos la secuencia con **media temporal** (mask-aware) para obtener un solo vector por clip.
- Hiperparámetros iniciales: `d_model=256`, `nhead=8`, `num_layers=2`, `dim_feedforward=512`, `dropout=0.1`.
""")

code("""
import math

class PositionalEncoding(nn.Module):
    \"\"\"Encoding posicional senoidal (Attention is All You Need).\"\"\"
    def __init__(self, d_model, max_len=500, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (B, T, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class CTransformer(nn.Module):
    \"\"\"Misma CNN que CRNN + TransformerEncoder + cabeza de clasificación.\"\"\"
    def __init__(self, input_dim, num_classes=10,
                 d_model=256, nhead=8, num_layers=2,
                 dim_feedforward=512, dropout=0.1):
        super().__init__()

        # Mismo backbone CNN del CRNN
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=input_dim[0], out_channels=16, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout2d(p=0.25),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, *input_dim)
            out = self.conv_layers(dummy)
            self.cnn_feat_dim = out.shape[1] * out.shape[2]  # 32*16 = 512

        self.reshape = Reshape()  # (B, 32, 16, T) -> (B, T, 512)

        # Proyección 512 -> d_model
        self.input_proj = nn.Linear(self.cnn_feat_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=500, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, 128)
        self.relu = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x, lengths=None, mask=None):
        # x: (B, 1, 64, T)
        if lengths is None:
            lengths = torch.full((x.size(0),), x.size(-1), dtype=torch.int64, device=x.device)

        x = self.conv_layers(x)          # (B, 32, 16, T)
        x = self.reshape(x)              # (B, T, 512)
        x = self.input_proj(x)           # (B, T, d_model)
        x = self.pos_encoding(x)

        # key_padding_mask: True = ignorar (padding)
        T = x.size(1)
        if mask is None:
            arange = torch.arange(T, device=x.device).unsqueeze(0)
            key_padding_mask = arange >= lengths.to(x.device).unsqueeze(1)
        else:
            key_padding_mask = ~mask  # mask True=válido

        x = self.transformer(x, src_key_padding_mask=key_padding_mask)

        # Media temporal mask-aware (resume todos los frames por igual)
        if mask is None:
            valid = (~key_padding_mask).unsqueeze(-1).to(x.dtype)
        else:
            valid = mask.unsqueeze(-1).to(x.dtype)
        x = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)

        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x
""")

code("""
class Lightning_CTransformer(pl.LightningModule):
    def __init__(self, input_dim, num_classes, lr,
                 d_model=256, nhead=8, num_layers=2,
                 dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.learning_rate = lr
        self.classes = num_classes
        self.model = CTransformer(
            input_dim=input_dim,
            num_classes=num_classes,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.save_hyperparameters(ignore=["model"])
        self.train_acc = torchmetrics.Accuracy(num_classes=self.classes, task="multiclass")
        self.val_acc = torchmetrics.Accuracy(num_classes=self.classes, task="multiclass")
        self.test_acc = torchmetrics.Accuracy(num_classes=self.classes, task="multiclass")

    def forward(self, x, lengths=None, mask=None):
        return self.model(x, lengths=lengths, mask=mask)

    def _shared_step(self, batch):
        features, lengths, mask, true_labels = batch
        logits = self(features, lengths=lengths, mask=mask)
        loss = torch.nn.functional.cross_entropy(logits, true_labels)
        predicted_labels = torch.argmax(logits, dim=1)
        return loss, true_labels, predicted_labels

    def training_step(self, batch, batch_idx):
        loss, true_labels, predicted_labels = self._shared_step(batch)
        self.log("train_loss", loss)
        self.train_acc(predicted_labels, true_labels)
        self.log("train_acc", self.train_acc, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, true_labels, predicted_labels = self._shared_step(batch)
        self.log("val_loss", loss)
        self.val_acc(predicted_labels, true_labels)
        self.log("val_acc", self.val_acc, on_epoch=True, on_step=False, prog_bar=True)

    def test_step(self, batch, batch_idx):
        loss, true_labels, predicted_labels = self._shared_step(batch)
        self.test_acc(predicted_labels, true_labels)
        self.log("test_acc", self.test_acc, on_epoch=True, on_step=False)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss", "interval": "epoch"},
        }
""")

code("""
# Modelo CTransformer + callbacks / logger propios
ctrans_model = Lightning_CTransformer(
    input_dim=EXPECTED_INPUT_DIM,
    num_classes=NUM_CLASSES,
    lr=LEARNING_RATE,
    d_model=256,
    nhead=8,
    num_layers=2,
    dim_feedforward=512,
    dropout=0.1,
)

callback_check_ct = ModelCheckpoint(save_top_k=1, save_last=True, mode="min", monitor="val_loss")
callback_early_ct = EarlyStopping(monitor="val_loss", patience=15, mode="min", verbose=True)
epoch_progress_ct = SimpleEpochProgressCallback()
logger_ct = CSVLogger(save_dir="logs/", name="ctransformer-urbansound8k")

summary(ctrans_model, input_size=(BATCH_SIZE, *EXPECTED_INPUT_DIM))
""")

code("""
# Entrenamiento CTransformer (reusa el mismo DataModule de UrbanSound8K)
NUM_EPOCHS_CT = 40

trainer_ct = pl.Trainer(
    max_epochs=NUM_EPOCHS_CT,
    callbacks=[callback_check_ct, callback_early_ct, epoch_progress_ct],
    accelerator="auto",
    devices="auto",
    logger=logger_ct,
    deterministic=False,
    log_every_n_steps=10,
    enable_progress_bar=ENABLE_PROGRESS_BAR,
)

start_time = time.time()
trainer_ct.fit(model=ctrans_model, datamodule=data_module)
print(f"\\nTraining time (CTransformer) in minutes: {(time.time() - start_time) / 60:.2f}")
""")

code("""
# Curvas de aprendizaje CTransformer
metrics_path_ct = os.path.join(logger_ct.log_dir, "metrics.csv")
metrics_ct = pd.read_csv(metrics_path_ct)

train_ct = metrics_ct.dropna(subset=["train_loss"]).groupby("epoch")["train_loss"].mean()
val_ct = metrics_ct.dropna(subset=["val_loss"]).groupby("epoch")["val_loss"].mean()
val_acc_ct = metrics_ct.dropna(subset=["val_acc"]).groupby("epoch")["val_acc"].mean()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(train_ct.index, train_ct.values, label="train_loss")
axes[0].plot(val_ct.index, val_ct.values, label="val_loss")
axes[0].set_title("CTransformer — Loss")
axes[0].legend()
axes[1].plot(val_acc_ct.index, val_acc_ct.values, label="val_acc")
axes[1].set_title("CTransformer — Val Accuracy")
axes[1].legend()
plt.tight_layout()
plt.show()
""")

code("""
# Evaluación en test (mejor checkpoint)
trainer_ct.test(model=ctrans_model, datamodule=data_module, ckpt_path="best")
""")

# Insertar
for j, cell in enumerate(new_cells):
    nb.cells.insert(insert_at + j, cell)

nbf.write(nb, path)
print(f"Insertadas {len(new_cells)} celdas en índice {insert_at}. Total celdas: {len(nb.cells)}")
