import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
nb = json.load(open(path, encoding="utf-8"))
lines = [f"cells {len(nb['cells'])}"]
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    lines.append(f"=== CELL {i} [{c['cell_type']}] ===")
    lines.append(src)
    lines.append("")
text = "\n".join(lines)
if out:
    open(out, "w", encoding="utf-8").write(text)
else:
    print(text)
