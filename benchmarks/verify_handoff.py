"""Audit the immutable handoff evidence in any Phase 3 checkout."""
import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "WINN_CIN_Phase3_Handoff/"
INNER = "originals/WINN_CIN_Phase2_code_and_data.zip"
OUTER_HASH = "1ed9cce356bbbd10029842d0d6a6a7f0f1dada86b449bb627d27327dcf2d4825"
DIRECTIVE_HASH = "ef04a36ad8a4bc15a0f1895d083a4999bb8f268d3035dae9f031dde645f1e3b2"

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verify(archive):
    manifest = (ROOT/"SHA256SUMS.txt").read_bytes()
    records = dict(line.split("  ",1)[::-1] for line in manifest.decode().splitlines())
    if len(records) != 85:
        raise ValueError("Incomplete original manifest")
    local = 0
    for name, expected in records.items():
        path = ROOT/("history/README_Rev2.md" if name == "README.md" else name)
        if name == INNER and not path.exists():
            continue
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Evidence mismatch: {name}")
        local += 1
    if digest((ROOT/"prompts/CODEX_3060_Phase3_Rev3.md").read_bytes()) != DIRECTIVE_HASH:
        raise ValueError("Rev.3 directive mismatch")
    result = {"local_originals":local, "rev3":"verified"}
    if archive is not None:
        if digest(archive.read_bytes()) != OUTER_HASH:
            raise ValueError("Unexpected handoff ZIP digest")
        with ZipFile(archive) as z:
            if z.read(PREFIX+"SHA256SUMS.txt") != manifest:
                raise ValueError("Manifest differs from received ZIP")
            if {n.removeprefix(PREFIX) for n in z.namelist()} != set(records) | {"SHA256SUMS.txt"}:
                raise ValueError("Archive/manifest path set mismatch")
            for name, expected in records.items():
                if digest(z.read(PREFIX+name)) != expected:
                    raise ValueError(name)
            with ZipFile(io.BytesIO(z.read(PREFIX+INNER))) as inner:
                files=[name for name in inner.namelist() if not name.endswith("/")]
                for name in files:
                    if inner.read(name) != (ROOT/"reference/phase2"/name).read_bytes():
                        raise ValueError(name)
                result.update(zip_originals=len(records), inner_files=len(files))
    return result

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path)
    print(verify(parser.parse_args().archive))
