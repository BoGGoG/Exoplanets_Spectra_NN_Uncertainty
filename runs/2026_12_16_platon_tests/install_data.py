"""Verify a separately downloaded PLATON data zip and install it as platon/data.
Same checks and order as platon._get_data.get_data (which cannot resume a dropped download).
Usage: python -I install_data.py <data.zip> <platon package dir> <expected md5>"""
import hashlib, os, sys, tempfile, zipfile
from pathlib import Path, PurePosixPath

zip_path, target, md5 = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
if (target / "data").exists():
    sys.exit("data directory already exists")
h = hashlib.md5()
with zip_path.open("rb") as f:
    while block := f.read(2**24):
        h.update(block)
if h.hexdigest() != md5:
    sys.exit(f"wrong md5: {h.hexdigest()}")
print("md5 ok")
with tempfile.TemporaryDirectory(prefix=".platon-download-", dir=target) as s:
    s = Path(s)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            p = PurePosixPath(m.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in m.filename or not p.parts or p.parts[0] != "data":
                sys.exit(f"invalid path in archive: {m.filename}")
        z.extractall(s)
    (s / "md5sum").write_text(md5)
    os.replace(s / "md5sum", target / "md5sum")
    os.replace(s / "data", target / "data")
print("installed")
