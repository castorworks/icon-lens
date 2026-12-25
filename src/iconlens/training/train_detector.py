"""Fine-tune the single class detector on UI tiles."""

import argparse
import os
import shutil
from contextlib import chdir
from pathlib import Path

from iconlens.core.paths import DETECTOR, PRETRAINED, ROOT
from iconlens.core.settings import TRAINING

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models" / "config"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def train():
    from ultralytics import YOLO

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=TRAINING["epochs"])
    parser.add_argument("--batch", type=int, default=TRAINING["batch"])
    parser.add_argument("--device", default="0")
    parser.add_argument("--weights", default=str(PRETRAINED))
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/ui/data.yaml")
    parser.add_argument("--output", type=Path, default=DETECTOR)
    args = parser.parse_args()
    model = YOLO(args.weights)
    data = args.data.resolve()
    # Ultralytics opens yolo11n.pt by basename during the offline AMP check.
    # Keep the working-directory change local to this standalone training process.
    with chdir(PRETRAINED.parent if PRETRAINED.is_file() else Path.cwd()):
        model.train(
            data=str(data),
            imgsz=320,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            project=str(ROOT / "runs"),
            name="icons",
            workers=0,
            cache="ram",
            amp=True,
            plots=False,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.1,
            warmup_epochs=0.35,
            cos_lr=True,
            mosaic=0,
            close_mosaic=0,
            scale=0.13,
            translate=0.04,
            fliplr=0,
            fraction=args.fraction,
            seed=123,
            save=True,
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(model.trainer.best, args.output)


if __name__ == "__main__":
    train()
