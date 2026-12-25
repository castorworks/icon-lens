"""Launch a project command directly from a source checkout."""

import runpy
import sys
from pathlib import Path

COMMANDS = {
    "adapt_features": "iconlens.training.adapt_features",
    "benchmark": "iconlens.evaluation.benchmark",
    "benchmark_features": "iconlens.evaluation.benchmark_features",
    "build_iconify": "iconlens.data.build_iconify",
    "build_icons": "iconlens.data.build_icons",
    "compare_onnx": "iconlens.evaluation.compare_onnx",
    "demo_training": "iconlens.training.demo_training",
    "detect_screen": "iconlens.detection.detect_screen",
    "evaluate_screens": "iconlens.evaluation.evaluate_screens",
    "enhance_unified": "iconlens.training.enhance_unified",
    "expand_features": "iconlens.training.expand_features",
    "export_reviews": "iconlens.data.export_reviews",
    "export_onnx": "iconlens.training.export_onnx",
    "feature_data": "iconlens.data.feature_data",
    "generate_ui": "iconlens.data.generate_ui",
    "library_screens": "iconlens.evaluation.library_screens",
    "package_dataset": "iconlens.data.package_dataset",
    "recognize": "iconlens.recognition.recognize",
    "retrain_reviews": "iconlens.training.retrain_reviews",
    "semantics": "iconlens.data.build_semantics",
    "screen_fixtures": "iconlens.data.screen_fixtures",
    "setup_training": "iconlens.training.setup_training",
    "studio_server": "iconlens.api.studio_server",
    "train_detector": "iconlens.training.train_detector",
    "unified_ui": "iconlens.data.unified_ui",
    "unified_views": "iconlens.data.unified_views",
    "train_pipeline": "iconlens.training.train_pipeline",
    "train_unified": "iconlens.training.train_unified",
    "train_features": "iconlens.training.train_features",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Usage: python scripts/run.py COMMAND [arguments]")
        print("\n".join(COMMANDS))
        raise SystemExit(0 if sys.argv[1:] in (["--help"], ["-h"]) else 2)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    command = sys.argv.pop(1)
    runpy.run_module(COMMANDS[command], run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
