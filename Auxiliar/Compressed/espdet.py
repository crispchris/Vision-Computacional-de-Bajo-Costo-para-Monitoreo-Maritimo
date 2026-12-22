#!/usr/bin/env python3
"""
ESPDet-Pico, from Espressif's own esp-detection.

Fetches esp-detection at a pinned commit into Auxiliar/Compressed/third_party/
and registers its modules with Ultralytics, so compress_model.py can use
Espressif's ESPDet-Pico as the distillation student. Run directly, it only
fetches (if needed) and prints where esp-detection is.

Usage examples
--------------
# Fetch esp-detection once (e.g. from the cluster's login node, before a
# distillation job on a compute node without internet)
python Auxiliar/Compressed/espdet.py

Notes
-----
The distillation student is Espressif's ESPDet-Pico as esp-detection defines
it (cfg/models/espdet_pico.yaml and its modules in nn/), not a lookalike: it
was designed by the chip vendor for the ESP32-S3 and ships in ESP-DL's model
zoo (cat, dog, hand and pedestrian detection).

esp-detection is not a pip package, so this file fetches it: one pinned
commit, verified against its SHA-256, unpacked under ``third_party/`` next to
this file (git ignores it). Only what this project uses is unpacked: ``nn/``
(the modules), ``cfg/`` (the architecture) and ``deploy/`` (Espressif's export
and quantization), plus its LICENSE and README.md. Its example weights and
datasets are not.

register() makes the modules usable in this process, the way esp-detection's
own train.py does it: Ultralytics builds models with ``tasks.parse_model``,
which does not know ESP modules, so esp-detection replaces it with its
``custom_parse_model``. Here the replacement only takes YAMLs that use ESP
modules; every other model (the YOLO26n teacher included) still goes through
Ultralytics' own parser. It also has to run before LOADING an ESPDet
checkpoint: the pickle refers to ``nn.modules.esp_head.ESPDetect``.

Compute nodes often have no internet: ensure() then fails with a message
asking to run this file once from a node that has it (the login node).
"""

import hashlib
import logging
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

REPO = "espressif/esp-detection"
COMMIT = "28de5902a357d99dd9a5db0f52905255641c5a78"     # 2026-03-05, master
SHA256 = "0b54f2bd1d9607765b0a4e2f81da39a3ebaa3463f4d67704ee03a8f2fd15e30c"
URL = f"https://codeload.github.com/{REPO}/tar.gz/{COMMIT}"

ROOT = Path(__file__).resolve().parent / "third_party" / "esp-detection"
YAML = ROOT / "cfg" / "models" / "espdet_pico.yaml"
KEEP = ("LICENSE", "README.md", "nn/", "cfg/", "deploy/")
MARKER = ROOT / ".commit"

#: The modules esp-detection adds; a YAML naming any of them is an ESP model.
ESP_MODULES = frozenset({"DSConv", "DSBottleneck", "DSC3k2", "ESPBlock", "ESPBlockLite",
                         "ESPSerial", "ESPSerialLite", "ESPDetect"})


def ensure() -> Path:
    """esp-detection at COMMIT under ROOT, downloading it if it is not there."""
    if MARKER.exists() and MARKER.read_text(encoding="utf-8").strip() == COMMIT:
        return ROOT

    logger.info("Fetching %s @ %s ...", REPO, COMMIT[:12])
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "esp-detection.tar.gz"
        try:
            urllib.request.urlretrieve(URL, archive)
        except OSError as exc:
            raise SystemExit(
                f"Could not download {URL}: {exc}\nIf this node has no internet, run "
                f"`python {Path(__file__).name}` once from one that does (the login node); "
                f"it unpacks to {ROOT}.") from exc

        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != SHA256:
            raise SystemExit(f"{URL} does not match the pinned SHA-256 "
                             f"({digest} != {SHA256}); not unpacked.")

        prefix = f"esp-detection-{COMMIT}/"
        with tarfile.open(archive) as tar:
            members = []
            for m in tar.getmembers():
                rel = m.name[len(prefix):] if m.name.startswith(prefix) else ""
                if rel and any(rel == k or rel.startswith(k) for k in KEEP):
                    m.name = rel
                    members.append(m)
            staging = Path(tmp) / "out"
            # filter="data" refuses absolute paths, links out of the tree and
            # special files: the archive cannot write outside `staging`.
            tar.extractall(staging, members=members, filter="data")

        if ROOT.exists():
            shutil.rmtree(ROOT)
        ROOT.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), ROOT)

    MARKER.write_text(COMMIT + "\n", encoding="utf-8")
    logger.info("esp-detection unpacked to %s", ROOT)
    return ROOT


def is_esp_yaml(d: dict) -> bool:
    """Whether a model dictionary uses any esp-detection module."""
    layers = list(d.get("backbone", [])) + list(d.get("head", []))
    return any(len(layer) > 2 and layer[2] in ESP_MODULES for layer in layers)


def register() -> None:
    """Make esp-detection's modules buildable and loadable in this process."""
    import ultralytics.nn.tasks as tasks

    if getattr(tasks.parse_model, "_esp_dispatch", False):
        return
    ensure()
    # Appended, not prepended: esp-detection's root also holds train.py,
    # val.py and data/, which must not shadow anything else on the path.
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from nn.esp_tasks import custom_parse_model

    ultralytics_parse_model = tasks.parse_model

    def parse_model(d, ch, verbose=True):
        """esp-detection's parser for ESP YAMLs, Ultralytics' for the rest."""
        if is_esp_yaml(d):
            return custom_parse_model(d, ch, verbose)
        return ultralytics_parse_model(d, ch, verbose)

    parse_model._esp_dispatch = True
    tasks.parse_model = parse_model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(ensure())
