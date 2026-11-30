"""Community Cloud entrypoint for an approved public matching release."""

import os
import json
from pathlib import Path
import runpy

from scripts.fetch_matching_artifacts import try_install_public_release

ROOT = Path(__file__).resolve().parent

# Cloud starts the app normally in sample mode unless full delivery is enabled.
if os.getenv("JOBSCOPE_CLOUD_FULL", "0") == "1":
    manifest = json.loads((ROOT / "deployment/matching-release.json").read_text())
    directory, error = try_install_public_release(ROOT / "data/releases" / manifest["release_tag"])
    if directory is not None:
        os.environ["JOBSCOPE_MATCHING_DIR"] = str(directory)
    else:
        os.environ["JOBSCOPE_MATCHING_MODE"] = "sample"
        print(f"Full matching artifacts could not be provisioned: {error}. Using demonstration sample.", flush=True)
else:
    os.environ["JOBSCOPE_MATCHING_MODE"] = "sample"

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
