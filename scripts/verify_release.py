"""Verify the release's SHA-256 inventory using only the Python standard library."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
failures = []
entries = (root / "MANIFEST.sha256").read_text().splitlines()
for entry in entries:
    expected, relative = entry.split("  ", 1)
    path = root / relative
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        failures.append(relative)
if failures:
    raise SystemExit("Release verification failed: " + ", ".join(failures))
print(f"Verified {len(entries)} release files")
