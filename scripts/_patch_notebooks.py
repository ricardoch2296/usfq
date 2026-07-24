import json
from pathlib import Path


def clear_outputs(nb):
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None


# --- Fix GPT notebook ---
gpt_path = Path(r"c:\Users\Administrador-\Desarrollo\usfq\talleres\gpt_hf_lightning.ipynb")
nb = json.loads(gpt_path.read_text(encoding="utf-8"))
for c in nb["cells"]:
    src = "".join(c.get("source", []))
    if "%pip install transformers lightning" in src or "%pip install -q 'transformers" in src:
        c["source"] = [
            "# torch ya viene en el contenedor; fijamos transformers compatible\n",
            "%pip install -q 'transformers>=4.40,<5' lightning matplotlib seaborn\n",
            "import torch\n",
            "assert torch.__version__\n",
            "print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())\n",
        ]
        print("patched GPT pip cell")
clear_outputs(nb)
gpt_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", gpt_path)

# --- Fix BERT IMDB notebook ---
bert_path = Path(r"c:\Users\Administrador-\Desarrollo\usfq\talleres\bert_imdb_sentiment.ipynb")
nb = json.loads(bert_path.read_text(encoding="utf-8"))
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c.get("source", []))
    if "%pip install" in src:
        c["source"] = [
            "%pip install -q 'transformers>=4.40,<5' pytorch-lightning torchmetrics datasets scikit-learn seaborn\n",
            "import torch\n",
            "print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())\n",
        ]
        print("patched BERT pip cell")
        continue
    if "encode_plus" in src:
        new = src.replace("tokenizer.encode_plus(", "tokenizer(").replace(
            "self.tokenizer.encode_plus(", "self.tokenizer("
        )
        lines = new.splitlines(keepends=True)
        c["source"] = lines
        print("patched encode_plus in a cell")
clear_outputs(nb)
bert_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", bert_path)
