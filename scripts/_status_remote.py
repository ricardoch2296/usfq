import csv
import glob
import os
import re

os.chdir("/home/rchaves/talleres")

print("=== BERT metrics (val/test rows) ===")
with open("logs-bert-imdb/imdb-sentiment/version_0/metrics.csv", newline="") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    if r.get("val_acc"):
        print(
            f"epoch={r['epoch']} val_acc={r['val_acc']} val_f1={r.get('val_f1')} val_loss={r.get('val_loss')}"
        )
for r in rows:
    if r.get("test_loss"):
        print(f"TEST epoch={r['epoch']} test_loss={r['test_loss']}")

print("\n=== CT log (last 25 non-empty) ===")
try:
    lines = [
        ln
        for ln in open("ctransformer_urbansound.log", encoding="utf-8", errors="ignore")
        if ln.strip()
    ]
    for ln in lines[-25:]:
        print(ln.rstrip())
except Exception as e:
    print(e)

print("\n=== GPT progress ===")
try:
    text = open("gpt_hf_lightning.log", encoding="utf-8", errors="ignore").read()
    prog = re.findall(r"Executing:\s+\d+%", text)
    steps = re.findall(r"Step \d+/\d+", text)
    print("progress:", prog[-5:] if prog else None)
    print("steps:", steps[-5:] if steps else None)
    if "Error" in text or "Traceback" in text:
        print("has_error_markers: yes")
except Exception as e:
    print(e)

print("\nDONE files:", glob.glob("*.DONE"))
print("tmux would be checked outside")
