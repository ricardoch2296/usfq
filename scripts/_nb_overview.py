import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
path = sys.argv[1]
out = sys.argv[2]
nb = json.load(open(path, encoding="utf-8"))
lines = [f"cells {len(nb['cells'])}"]
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    first = src.splitlines()[0] if src.strip() else "(empty)"
    has_out = bool(c.get("outputs"))
    lines.append(f"{i:3d} [{c['cell_type'][:4]} out={has_out}] {first[:120]}")
open(out, "w", encoding="utf-8").write("\n".join(lines))
