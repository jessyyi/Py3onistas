"""Install a pinned project release into a new directory, never during app execution."""

import argparse
import hashlib
import json
from pathlib import Path
from functools import lru_cache
import subprocess
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def verify_assets(directory, manifest):
    """Verify all downloaded bytes against the reviewed repository manifest."""
    for name, expected in manifest["assets"].items():
        if Path(name).name != name:
            raise ValueError("Asset names must be plain filenames.")
        digest = hashlib.sha256()
        with (directory / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")


@lru_cache(maxsize=1)
def install_public_release(destination):
    """Fetch a public approved release with only standard-library networking."""
    manifest = json.loads((ROOT / "deployment/matching-release.json").read_text())
    if manifest["schema_version"] != 1 or manifest["repository"] != "jessyyi/Py3onistas":
        raise ValueError("Unsupported release manifest.")
    destination = destination.resolve()
    if destination.exists():
        verify_assets(destination, manifest)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        for name in manifest["assets"]:
            url = (f"https://github.com/{manifest['repository']}/releases/download/"
                   f"{manifest['release_tag']}/{name}")
            with urlopen(url, timeout=120) as response, (staging / name).open("wb") as output:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    output.write(chunk)
        verify_assets(staging, manifest)
        staging.rename(destination)
    return destination


@lru_cache(maxsize=1)
def try_install_public_release(destination):
    """Remember a failed startup attempt so reruns use sample mode promptly."""
    try:
        return install_public_release(destination), None
    except Exception as exc:
        return None, str(exc)


def install(destination):
    """Download using gh authentication and publish only a complete verified bundle."""
    manifest = json.loads((ROOT / "deployment/matching-release.json").read_text())
    if manifest["schema_version"] != 1 or manifest["repository"] != "jessyyi/Py3onistas":
        raise ValueError("Unsupported release manifest.")
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError("Destination must be new; do not replace a running app's resources.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        command = ["gh", "release", "download", manifest["release_tag"], "--repo",
                   manifest["repository"], "--dir", str(staging)]
        for name in manifest["assets"]:
            command.extend(["--pattern", name])
        subprocess.run(command, check=True)
        verify_assets(staging, manifest)
        staging.rename(destination)
    print(f"Verified matching artifacts installed at {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    install(parser.parse_args().destination)
