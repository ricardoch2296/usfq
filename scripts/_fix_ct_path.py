import json
from pathlib import Path

p = Path(r"c:\Users\Administrador-\Desarrollo\usfq\talleres\crnn.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
for c in nb["cells"]:
    src = "".join(c.get("source", []))
    if "metrics_path_ct" in src and "Path(" in src:
        src = src.replace(
            'Path(logger_ct.log_dir) / "metrics.csv"',
            'os.path.join(logger_ct.log_dir, "metrics.csv")',
        )
        c["source"] = [line + "\n" for line in src.splitlines()]
        c["source"][-1] = c["source"][-1].rstrip("\n")
        print("fixed")
p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
