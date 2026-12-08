"""Shared by the tools: paths, the harness, and the facts about the machine that go into every result file."""
import os
import platform
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from clickdetect.harness import Harness, cpu_name  # noqa: E402

# The unpacked UAVmulticrop folder (the one holding maize/, sugarbeet/, sunflower/) and a folder for the feature
# cache. Set CLICKDETECT_DATA and CLICKDETECT_CACHE, or pass --data and --cache. Weights go where TORCH_HOME says.
DEFAULT_DATA = os.environ.get("CLICKDETECT_DATA", "data/UAVmulticrop")
DEFAULT_CACHE = os.environ.get("CLICKDETECT_CACHE", "cache")
TUNING_SEEDS = [100, 101, 102]
REPORT_SEEDS = list(range(10))
KS = [1, 3, 5, 10, 20]


def make_harness(data: str, cache: str, backbones: bool = True, limit_gb: float | None = None) -> Harness:
    build = None
    if backbones:
        from clickdetect.backbones import build as build_backbone
        build = lambda key: build_backbone(key, threads=8)  # noqa: E731
    return Harness(Path(data), Path(cache), build, limit_gb)


def environment() -> dict:
    import cv2
    import numpy
    out = {"date": date.today().isoformat(), "python": platform.python_version(), "numpy": numpy.__version__,
           "opencv": cv2.__version__, "cpu": cpu_name(), "os": platform.platform()}
    try:
        import torch
        import torchvision
        out["torch"], out["torchvision"] = torch.__version__, torchvision.__version__
    except ImportError:
        pass
    return out


def parse_ints(text: str) -> list[int]:
    """'0-9' or '1,3,5'."""
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out
