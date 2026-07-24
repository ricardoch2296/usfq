"""Arregla celda de plot en bert_imdb_sentiment.ipynb (train_loss_epoch vs train_loss)."""
import json
from pathlib import Path

path = Path(r"c:\Users\Administrador-\Desarrollo\usfq\talleres\bert_imdb_sentiment.ipynb")
nb = json.loads(path.read_text(encoding="utf-8"))

new_plot = '''import glob

log_files = sorted(glob.glob("logs-bert-imdb/imdb-sentiment/version_*/metrics.csv"))
metrics_df = pd.read_csv(log_files[-1])
print("Columnas:", list(metrics_df.columns))

# Lightning puede loguear train_loss o train_loss_epoch
train_col = "train_loss_epoch" if "train_loss_epoch" in metrics_df.columns else "train_loss"
val_col = "val_loss"

train_loss = metrics_df.dropna(subset=[train_col]).groupby("epoch")[train_col].mean()
val_loss = metrics_df.dropna(subset=[val_col]).groupby("epoch")[val_col].mean()

plt.figure(figsize=(8, 4))
plt.plot(train_loss.index, train_loss.values, label="Train Loss")
plt.plot(val_loss.index, val_loss.values, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train vs Validation Loss — IMDB")
plt.legend()
plt.tight_layout()
plt.show()
'''

for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c.get("source", []))
    if 'glob.glob("logs-bert-imdb' in src or "logs-bert-imdb/imdb-sentiment" in src:
        c["source"] = [line + "\n" for line in new_plot.splitlines()]
        c["source"][-1] = c["source"][-1].rstrip("\n")
        c["outputs"] = []
        c["execution_count"] = None
        print("patched plot cell")
        break
else:
    print("WARNING: plot cell not found")

path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok")
