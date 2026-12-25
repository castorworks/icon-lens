"""Exercise the same training worker with isolated, browser-generated sample pages."""

import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from iconlens.api.training_api import read, run_training
from iconlens.core.paths import EXPERIMENTS, ROOT
from iconlens.data.review_split import write_json
from iconlens.versions.model_versions import BASE


def demo():
    with TemporaryDirectory() as tmp:
        store = Path(tmp)
        for path in sorted((ROOT / "datasets/screens").rglob("*.png")):
            with Image.open(path) as image:
                im = image.convert("RGB")
                key = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
                dest = store / key
                dest.mkdir()
                im.save(dest / "screen.png")
                write_json(
                    dest / "annotations.json",
                    {
                        "id": key,
                        "confirmed": True,
                        "revision": 1,
                        "filename": path.name,
                        "icons": json.loads(
                            path.with_suffix(".json").read_text(encoding="utf8")
                        ),
                    },
                )
        state = run_training(
            EXPERIMENTS,
            store,
            "both",
            BASE,
            demo=True,
        )
        print(state, flush=True)
    while state["status"] == "running":
        time.sleep(3)
        state = read(EXPERIMENTS / state["id"] / "status.json")
    print(state)
    if state["status"] != "done":
        raise RuntimeError(state["stage"])


if __name__ == "__main__":
    demo()
