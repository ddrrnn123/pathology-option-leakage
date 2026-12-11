"""Download the per-image model outputs of the dev sets into outputs/ (checked by sha256)."""
import hashlib, sys, tarfile, tempfile, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/ddrrnn123/pathology-option-leakage/releases/download/v1.0/outputs_dev.tar.gz"
SHA256 = "811a28e8eb2989c400aa009d261319311b5b189a2a5d644e1e1365e334109422"

with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "outputs_dev.tar.gz"
    print("downloading", URL)
    urllib.request.urlretrieve(URL, f)
    if hashlib.sha256(f.read_bytes()).hexdigest() != SHA256:
        sys.exit("sha256 mismatch")
    with tarfile.open(f) as t:
        t.extractall(ROOT / "outputs", filter="data")
print("extracted into outputs/")
