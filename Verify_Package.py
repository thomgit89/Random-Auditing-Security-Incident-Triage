from pathlib import Path
import csv, hashlib, sys
root = Path(__file__).resolve().parent
errors = []
with (root / "MANIFEST_SHA256.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    p = root / row["file"]
    if not p.is_file() or p.stat().st_size != int(row["bytes"]):
        errors.append(row["file"])
        continue
    with p.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            errors.append(row["file"])
if errors:
    print("Integrity verification failed:", *errors, sep="\n")
    sys.exit(1)
print(f"Verified {len(rows)} distributed files.")
