import json
from pathlib import Path

p = Path(r"c:\Users\Administrador-\Desarrollo\usfq\talleres\ctransformer_urbansound.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))

new = """ctrans_model = Lightning_CTransformer(EXPECTED_INPUT_DIM, NUM_CLASSES, LEARNING_RATE)
print(ctrans_model.model)
# summary omitido: torchinfo falla con TransformerEncoder en esta imagen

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
print("Training minutes:", round((time.time() - t0) / 60, 2))
"""

for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c.get("source", []))
    if "ctrans_model = Lightning_CTransformer" in src:
        c["source"] = [line + "\n" for line in new.splitlines()]
        c["source"][-1] = c["source"][-1].rstrip("\n")
        print("patched train cell")
    c["outputs"] = []
    c["execution_count"] = None

# Also remove unused torchinfo import to avoid confusion
for c in nb["cells"]:
    src = "".join(c.get("source", []))
    if "from torchinfo import summary" in src:
        src = src.replace("from torchinfo import summary\n", "")
        src = src.replace("%pip install -q pytorch-lightning torchmetrics torchinfo pydub seaborn soundfile librosa",
                          "%pip install -q pytorch-lightning torchmetrics pydub seaborn soundfile librosa")
        c["source"] = [line + "\n" for line in src.splitlines()]
        c["source"][-1] = c["source"][-1].rstrip("\n")
        print("removed torchinfo import")

p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok")
