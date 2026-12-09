"""Fetch only the official local-only files used in the DT smoke."""
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://www.cs.umd.edu/~tomg/download/Easy_to_Hard_Datav2/"
ROOT = Path("local-data")

def fetch():
    ROOT.mkdir(exist_ok=True)
    inventory = {}
    recorded = Path("experiments/data_sources.json")
    expected = json.loads(recorded.read_text()) if recorded.exists() else {}
    for group in ("maze_data_train_9", "maze_data_test_9", "maze_data_test_33", "prefix_sums_data"):
        url = BASE + group + ".tar.gz"
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as head:
            size = int(head.headers["Content-Length"])
        if size > 100_000_000:
            raise ValueError(f"Unexpected archive size {group}: {size}")
        archive = ROOT / (group + ".tar.gz")
        if not archive.exists() or archive.stat().st_size != size:
            partial = archive.with_suffix(".partial")
            with urllib.request.urlopen(url, timeout=90) as source, partial.open("wb") as out:
                shutil.copyfileobj(source, out)
            if partial.stat().st_size != size:
                raise OSError("Incomplete download")
            partial.replace(archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if group in expected and expected[group]["sha256"] != digest:
            raise ValueError(f"Archive differs from the recorded experiment: {group}")
        wanted = (["inputs.npy", "solutions.npy"] if group.startswith("maze") else
                  [f"{n}_{kind}.pth" for n in (32, 512) for kind in ("data", "targets")])
        directory = ROOT / group
        directory.mkdir(exist_ok=True)
        with tarfile.open(archive) as tar:
            for name in wanted:
                member = tar.getmember(f"{group}/{name}")
                if not member.isfile():
                    raise ValueError(name)
                destination = directory / name
                partial = destination.with_suffix(".partial")
                with tar.extractfile(member) as source, partial.open("wb") as out:
                    shutil.copyfileobj(source, out)
                partial.replace(destination)
        inventory[group] = {"url": url, "bytes": size, "sha256": digest}
        print(group, inventory[group], flush=True)
    return inventory

if __name__ == "__main__":
    result = fetch()
    Path("experiments").mkdir(exist_ok=True)
    Path("experiments/data_sources.json").write_text(json.dumps(result, indent=2) + "\n")
