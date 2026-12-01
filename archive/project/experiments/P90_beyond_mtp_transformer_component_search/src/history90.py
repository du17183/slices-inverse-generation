"""Write read-only P90 history receipts and candidate scope."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT.parent

def identity(path):
    return {"path": str(path.relative_to(EXPS)), "sha256": sha256(path.read_bytes()).hexdigest(), "size": path.stat().st_size}

history = []
for directory in sorted(EXPS.glob("P*")):
    number = re.match(r"^P(\d+)", directory.name)
    if not number or not 14 <= int(number[1]) <= 89:
        continue
    files = sorted((directory / "reports").glob("*decision*.md"))
    history.append({
        "stage": int(number[1]), "path": str(directory.relative_to(EXPS)),
        "decisions": [identity(p) for p in files],
    })

links = {
    85: ("train85.py", "architecture85.py"),
    86: ("architecture86.py", "modules86.py", "train86.py", "generate86.py"),
    87: ("train87_impl.py", "worker87.py", "panels87.py"),
    88: ("train88.py", "worker88.py", "masks88.py"),
}
panels = {}
for stage in links:
    folder = next(EXPS.glob(f"P{stage}_*"))
    files = list((folder / "src").glob("*.py"))
    table = folder / "reports" / f"P{stage}_experiment_summary.csv"
    with table.open() as handle:
        rows = list(csv.DictReader(handle))
    config = folder / "test" / "configs" / "cases.json"
    receipts = {}
    for receipt in sorted(folder.glob("**/training/*/done.json")):
        if len(receipt.relative_to(folder).parts) > 7:
            continue
        data = json.loads(receipt.read_text())
        key = str(receipt.parent.relative_to(folder))
        receipts[key] = dict(record=identity(receipt), updates=data.get("update_count", data.get("totals")), checkpoints=[])
        for weight in sorted(receipt.parent.glob("*.pt")):
            receipts[key]["checkpoints"].append({"filename": weight.name, "bytes": weight.stat().st_size})
    panels[stage] = dict(
        selected=[row for row in rows if row.get("budget", row.get("mode", row.get("phase"))) in ("selected","test") or stage == 88],
        all_report_rows=len(rows), result=identity(table),
        source=[identity(p) for p in files if p.name in links[stage]],
        test_manifest=identity(config) if config.is_file() else None, training=receipts,
    )

(ROOT / "manifests/P14_P89_history.json").write_text(json.dumps({
    "historical_stage_index": history, "detailed_panels": panels, "p89_found": any(a["stage"]==89 for a in history),
}, ensure_ascii=False, indent=2) + "\n")
