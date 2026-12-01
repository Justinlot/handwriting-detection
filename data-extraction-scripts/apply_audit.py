"""Apply the results of audit_labels.py to extracted-data/.

Rules (images already marked reviewed=1 in the manifest are never touched):
  relabel : model disagrees with p_pred >= 0.6        -> move to predicted class
  reject  : p_label < 0.1 and p_pred < 0.6            -> move to _rejected/
  suspect : 0.1 <= p_label < 0.3                      -> stays, manifest suspect=1

Every move is logged to extracted-data/audit_changes.csv; `--undo` reverts them.

Usage:  python3 scripts/apply_audit.py [--data extracted-data] [--dry-run] [--undo]
"""
import argparse
import collections
import csv
import shutil
from pathlib import Path

REJECT = "_rejected"


def load_manifest(root):
    with open(root / "manifest.csv", newline="") as fh:
        rd = csv.DictReader(fh)
        fields, rows = list(rd.fieldnames), list(rd)
    for col in ("reviewed", "suspect", "audit"):
        if col not in fields:
            fields.append(col)
            for r in rows:
                r[col] = "0" if col != "audit" else ""
    return fields, rows


def save_manifest(root, fields, rows):
    tmp = root / "manifest.csv.tmp"
    with open(tmp, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fields)
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(root / "manifest.csv")


def move(root, row, label):
    old = row["file"]
    new = f"{label}/{Path(old).name}"
    (root / label).mkdir(exist_ok=True)
    shutil.move(root / old, root / new)
    row["file"], row["label"] = new, label
    return old, new


def apply(root, dry):
    fields, rows = load_manifest(root)
    by_file = {r["file"]: r for r in rows}
    with open(root / "audit.csv", newline="") as fh:
        audit = list(csv.DictReader(fh))
    log, stats, pairs = [], collections.Counter(), collections.Counter()
    for a in audit:
        row = by_file.get(a["file"])
        if row is None or row["reviewed"] == "1" or row["label"] != a["label"]:
            stats["skipped (reviewed/changed)"] += 1
            continue
        p_label, p_pred = float(a["p_label"]), float(a["p_pred"])
        if a["pred"] != a["label"] and p_pred >= 0.6:
            action, target = "relabel", a["pred"]
            pairs[(a["label"], a["pred"])] += 1
        elif p_label < 0.1 and p_pred < 0.6:
            action, target = "reject", REJECT
        elif p_label < 0.3:
            action, target = "suspect", None
        else:
            continue
        stats[action] += 1
        if dry:
            continue
        row["audit"] = action
        if target:
            old_label = row["label"]
            old, new = move(root, row, target)
            log.append([old, new, old_label, target, action])
        else:
            row["suspect"] = "1"
    print(dict(stats))
    print("häufigste Umlabelungen:", pairs.most_common(15))
    if dry:
        return
    save_manifest(root, fields, rows)
    with open(root / "audit_changes.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["old_file", "new_file", "old_label", "new_label", "action"])
        wr.writerows(log)
    print(f"{len(log)} Dateien verschoben, Protokoll: {root / 'audit_changes.csv'}")


def undo(root):
    fields, rows = load_manifest(root)
    by_file = {r["file"]: r for r in rows}
    with open(root / "audit_changes.csv", newline="") as fh:
        log = list(csv.DictReader(fh))
    n = 0
    for e in log:
        row = by_file.get(e["new_file"])
        if row is None or row["reviewed"] == "1":
            continue                       # moved again or reviewed by hand since -> keep
        move(root, row, e["old_label"])
        row["audit"] = ""
        n += 1
    for r in rows:
        if r["suspect"] == "1" and r["reviewed"] != "1":
            r["suspect"], r["audit"] = "0", ""
    save_manifest(root, fields, rows)
    print(f"{n} Verschiebungen rückgängig gemacht")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="extracted-data")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true")
    a = ap.parse_args()
    root = Path(a.data)
    undo(root) if a.undo else apply(root, a.dry_run)
