"""Resumable, non-executable dataset downloads with safe extraction."""
import hashlib
import os
from pathlib import Path
import shutil
import urllib.request
import zipfile
from .common import read_json, atomic_json, digest


def download_file(url, destination, git_blob=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt = destination.with_suffix(destination.suffix+".download.json")
    if destination.exists():
        if git_blob:
            verify_git_blob(destination, git_blob)
            return
        if receipt.exists() and read_json(receipt).get("sha256") == digest(destination):
            return
        raise ValueError(f"Unverified existing download: {destination}. Preserve/remove it explicitly before retrying.")
    partial = destination.with_suffix(destination.suffix+".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "DenoiseLab-course-project/0.1"}
    if offset: headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        resume = offset > 0 and response.status == 206
        if resume and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise ValueError("Unexpected HTTP range response")
        expected = response.headers.get("Content-Length")
        received = 0
        print(f"Downloading {destination.name}; resume={resume}", flush=True)
        with partial.open("ab" if resume else "wb") as stream:
            last = 0
            while block := response.read(1024*1024):
                stream.write(block); received += len(block)
                if received-last >= 100*1024*1024:
                    print(f"  {(received+(offset if resume else 0))/2**20:.0f} MiB", flush=True); last = received
        if expected is not None and received != int(expected):
            raise ValueError("Incomplete HTTP body; rerun to resume the .part download")
    if git_blob: verify_git_blob(partial, git_blob)
    os.replace(partial, destination)
    atomic_json(receipt, dict(url=url, bytes=destination.stat().st_size, sha256=digest(destination),
                            note="Local content fingerprint; DIV2K upstream does not provide a checksum in this manifest"))


def verify_git_blob(path, expected):
    size = Path(path).stat().st_size
    hasher = hashlib.sha1(f"blob {size}\0".encode())
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""): hasher.update(block)
    if hasher.hexdigest() != expected:
        raise ValueError("Pinned GitHub data checksum mismatch: "+str(path))


def extract_dataset(archive, root, folder, expected):
    root = Path(root).resolve(); target = root/folder
    marker = root/(folder+".extracted.json")
    if marker.exists():
        record = read_json(marker)
        if record["archive_sha256"] != digest(archive): raise ValueError("Dataset archive changed")
        if all((root/rel).is_file() and digest(root/rel) == sha for rel, sha in record["files"].items()): return
        raise ValueError("Extracted dataset changed; restore files or use a new data root")
    with zipfile.ZipFile(archive) as zipped:
        members = [m for m in zipped.infolist() if not m.is_dir() and m.filename.lower().endswith(".png")]
        if len(members) != expected or any(Path(m.filename).parts[0] != folder for m in members):
            raise ValueError("Unexpected archive layout/count")
        for member in members:
            path = (root/member.filename).resolve()
            if not path.is_relative_to(target.resolve()): raise ValueError("Unsafe archive member")
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                # Restart extraction without silently overwriting user images.
                with zipped.open(member) as stream:
                    expected_sha = hashlib.sha256(stream.read()).hexdigest()
                if digest(path) != expected_sha: raise ValueError("Existing image differs: "+str(path))
            else:
                temp = path.with_suffix(".extracting")
                with zipped.open(member) as source, temp.open("wb") as stream: shutil.copyfileobj(source, stream)
                os.replace(temp, path)
    atomic_json(marker, dict(archive_sha256=digest(archive), files={str((root/m.filename).relative_to(root)): digest(root/m.filename) for m in members}))


def download_datasets(project, data_root, selection="all"):
    root = Path(data_root)
    sources = read_json(Path(project)/"resources/datasets.json")
    for record in sources["datasets"]:
        if selection != "all" and record["name"] != selection: continue
        if "archive_url" in record:
            archive = root/"downloads"/(record["name"]+".zip")
            download_file(record["archive_url"], archive)
            extract_dataset(archive, root, record["folder"], record["count"])
        else:
            for image in record["files"]:
                download_file(image["url"], root/record["folder"]/image["name"], image["git_blob_sha1"])
    print("Downloads complete. Run prepare to verify RGB modes, counts and disjoint images.", flush=True)
