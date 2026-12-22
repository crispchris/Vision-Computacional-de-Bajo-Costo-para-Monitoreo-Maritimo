#!/usr/bin/env python3
"""
Deploy a compressed model to the Arduino sketch. Picks one of the models
``compress_model.py`` left under ``Compressed_models/<base>/<model>/``
(compressed_store.py) and leaves ``Arduino/ship_detector/`` ready to compile
against it, regenerating ``model_config.h`` (geometry) and ``model_data.h``
(the model as a C array); optionally it also compiles, flashes and watches the
board (XIAO ESP32-S3 Sense) with arduino-cli.

Usage examples
--------------
# List the deployable models with their size and mAP
python Auxiliar/Compressed/deploy_to_arduino.py --list

# Deploy one model by name (an exact name wins; else an unambiguous prefix or substring)
python Auxiliar/Compressed/deploy_to_arduino.py --model A_PTF_final_640px_PTQ_P_KD

# Deploy the most recent model
python Auxiliar/Compressed/deploy_to_arduino.py --latest

# See what it would write, writing nothing (models tree and sketch folder given explicitly)
python Auxiliar/Compressed/deploy_to_arduino.py --model NA_PTF_final_640px_PTQ --dry-run --models-dir Compressed_models --sketch-dir Arduino/ship_detector

# Write the headers even if the pre-flight checks fail
python Auxiliar/Compressed/deploy_to_arduino.py --model A_PTF_final_640px_PTQ --force

# Deploy, compile and flash in one go (also from WSL, see below)
python Auxiliar/Compressed/deploy_to_arduino.py --latest --upload

# Flash to a given port with explicit board options (default: the only ESP32 detected, DEFAULT_FQBN)
python Auxiliar/Compressed/deploy_to_arduino.py --latest --upload --port COM7 --fqbn "esp32:esp32:XIAO_ESP32S3:PSRAM=opi,PartitionScheme=max_app_8MB"

# Flash, then stay on the board's serial output. Ctrl+C leaves and puts the
# board into deep sleep so it stops heating up (RESET wakes it)
python Auxiliar/Compressed/deploy_to_arduino.py --latest --upload --monitor

# The same, but Ctrl+C leaves the board inferring; --baud sets the monitor speed
python Auxiliar/Compressed/deploy_to_arduino.py --latest --upload --monitor --keep-running --baud 115200

# Only the serial monitor, deploying nothing
python Auxiliar/Compressed/deploy_to_arduino.py --monitor

# Where does run() spend its time? ESP-DL's per-module profile at boot
python Auxiliar/Compressed/deploy_to_arduino.py --latest --upload --profile --monitor

# Latency benchmark (camera + model only): time 100 frames on the chip, save bench.json in the model folder
python Auxiliar/Compressed/deploy_to_arduino.py --model A_PTF_final_640px_PTQ_KD --upload --bench 100

# Flash the serial evaluation build that deployment_metrics.py --raw-maps / --on-device drive
python Auxiliar/Compressed/deploy_to_arduino.py --model A_PTF_final_640px_PTQ_KD --upload --eval-serial

Notes
-----
--profile, --bench and --eval-serial need --upload, and --eval-serial
excludes --bench. --monitor only opens the monitor on its own or after
--upload; next to --list, --model or --latest without --upload it is an error
(the board would still be running the previous binary).

Why this is separate from compress_model.py
--------------------------------------------
They are two jobs with different timing and different machines. Compressing
runs on the cluster, takes minutes and produces several candidates; deploying
runs on the PC with the board plugged in, takes seconds and picks ONE. Keeping
them together forced a re-export just to switch models.

The board runs the ``.espdl`` exactly as esp-ppq wrote it, byte for byte, with
ESP-DL, the runtime the Arduino esp32 core ships. Nothing about the model is
assumed: its input and its six output maps are READ from the quantized graph
esp-ppq saved next to it (``.native``), and the sketch checks them again
against the model itself at boot. It runs in the project's .venv
(requirements.txt), like compress_model.py.


FROM WSL
========
The Arduino IDE stays installed on Windows and WSL borrows it: --upload finds,
through /mnt/c, the Windows arduino-cli.exe the IDE ships, which uses the
esp32 core installed on Windows and sees the board's COM port directly. Nothing has to be installed on
the Linux side and the USB device does not have to be passed through to WSL.


SKETCH CONTRACT -- what ship_detector.ino has to keep showing
==============================================================
This script regenerates the two headers, never the .ino. If the sketch ever has
to be rewritten, it must keep meeting the points below, which are what make it
verifiable instead of a black box:

  1. INFERENCE BOXES OVER THE CAMERA. The page at ``/`` shows two panes, each
     an <img> with a <canvas> on top that draws one rectangle per detection
     plus its score: the live MJPEG video, and ``/last.jpg``, the very frame
     the model analysed. The boxes come from ``/detections`` as JSON, already
     in camera pixels (the postprocessing undoes the letterbox: ESP-DL's
     ESPDetPostProcessor for ESPDet, the sketch's own YOLO26 decoder).

     The stream lives on a SECOND server, port 81, and grabs its own frames.
     esp_http_server runs all of one server's handlers in a single task and
     ``/stream`` never returns, so on the same server ``/detections`` was
     never answered. Separate frames keep the video smooth instead of at the
     model's rate.

  2. LIVE DATA ON SCREEN. The same page shows, refreshed every 300 ms: the
     model recipe, the model's memory in internal SRAM and in PSRAM, and the
     four per-frame timings (capture, preprocess, run, postprocess), plus the
     number of detections and of frames.

     Without those numbers the board does not say whether it is inferring or
     hung, and there is no way to measure anything for the thesis.

  3. SERIAL DIAGNOSTICS. Boot reports six stages with [ OK ]/[FAIL] (PSRAM,
     camera, WiFi, model, test, tensors), the build stamp ``__DATE__
     __TIME__`` and the reason for the last reset. "test" is Model::test() on
     the input and outputs esp-ppq stored in the .espdl: the board computing
     what the PC simulated. Per frame it prints the four timings and the best
     score even when it does not clear the threshold.

     The build stamp is not decoration: without it you spend hours debugging an
     old binary believing it is the new one. It has happened.

  4. VERIFIABLE FROM THE PC. ``/capture`` returns, for one inference, the
     camera JPEG, the raw int8 input Model::run() read and its six raw output
     maps; ``POST /infer`` runs a JPEG through the same path in place of a
     camera frame and answers the same way. board_check.py relies on both to
     prove that the camera reaches the model and that the board computes what
     the PC computes. The binary layout is SnapHeader in the sketch and HEADER
     in board_check.py.
"""

import argparse
import hashlib
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

# Single source of truth for the paths, the flash budget and the ESP-DL
# contract. compress_model.py only imports numpy at module level, so this does
# not drag torch in.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compress_model import (  # noqa: E402
    ESPDL_HEAD_OUTPUTS, FLASH_FOR_MODEL, OUTPUT_DIR,
)
import compressed_store as store  # noqa: E402
from project_paths import SKETCH_DIR  # noqa: E402  (on sys.path via compress_model)

#: XIAO ESP32-S3 Sense. Without OPI PSRAM the sketch stops at boot, and the
#: default partition (3 MB of app) leaves little room for the model.
DEFAULT_FQBN = "esp32:esp32:XIAO_ESP32S3:PSRAM=opi,PartitionScheme=max_app_8MB"

#: What the board's runtime (ESP-DL) loads.
BOARD_FORMATS = {".espdl": "ESP-DL"}

#: The three detection levels of both heads: map k has its anchors at stride
#: STRIDES[k], offset by half a cell (ESPDetPostProcessor and yolo26.cpp alike).
STRIDES = (8, 16, 32)


# ===========================================================================
# Reading the .espdl
# ===========================================================================
# The .espdl is a FlatBuffers file only ESP-DL reads; esp-ppq saves the very
# same quantized graph next to it as .native, which esp-ppq itself loads. The
# geometry and the exponents are read from there, not assumed.

def read_espdl(artifact: Path) -> dict:
    """Input and output maps of the quantized graph behind `artifact`."""
    from esp_ppq.api import load_native_graph

    native = artifact.with_suffix(".native")
    if not native.exists():
        raise SystemExit(f"{native.name} is missing next to {artifact.name}: compress_model.py "
                         "writes both; without it the model cannot be inspected or simulated")
    graph = load_native_graph(str(native))

    def exponent(var) -> int | None:
        """log2 of the scale esp-ppq gave this variable (ESP-DL's exponent)."""
        ops = ([var.source_op] if var.source_op is not None else []) + list(var.dest_ops)
        for op in ops:
            for cfg, v in getattr(op, "config_with_variable", []):
                if v is var:
                    try:
                        scale = float(cfg.scale)
                    except (TypeError, ValueError):
                        continue
                    return round(math.log2(scale)) if scale > 0 else None
        return None

    inputs = list(graph.inputs.values())
    outputs = graph.outputs
    info = {"bytes": artifact.stat().st_size,
            "inputs": [(v.name, list(v.shape or []), exponent(v)) for v in inputs],
            "outputs": [(name, list(outputs[name].shape or []), exponent(outputs[name]))
                        for name in outputs]}
    shape = info["inputs"][0][1] if inputs else []
    info["size"] = shape[2] if len(shape) == 4 and shape[2] == shape[3] else None
    info["channels"] = shape[1] if len(shape) == 4 else None
    names = [n for n, _, _ in info["outputs"]]
    info["head"] = next((k for k, v in ESPDL_HEAD_OUTPUTS.items() if v == names), None)
    first_scores = ESPDL_HEAD_OUTPUTS[info["head"]][1] if info["head"] else None
    scores = dict((n, s) for n, s, _ in info["outputs"]).get(first_scores, [])
    info["nc"] = scores[1] if len(scores) == 4 else None
    return info


# ===========================================================================
# Inventory of compressed models
# ===========================================================================

def inventory(root: Path = OUTPUT_DIR) -> list[dict]:
    """The deployable models available (<root>/<base>/<model>/), most recent first."""
    legacy = store.legacy_dirs(root)
    if legacy:
        logger.warning("%d model folder(s) straight in %s, from before <base>/ folders: "
                       "run migrate_compressed.py --apply (%s)", len(legacy), root,
                       ", ".join(d.name for d in legacy))
    found = []
    for folder in sorted(store.model_dirs(root), key=lambda p: -p.stat().st_mtime):
        report = folder / "report.json"
        artifacts = [p for p in folder.glob("*") if p.suffix in BOARD_FORMATS]
        if not report.exists() or not artifacts:
            continue
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("%s has an unreadable report.json; skipping", folder.name)
            continue
        found.append({
            "name": folder.name, "folder": folder,
            "artifact": artifacts[0], "report": data,
        })
    return found


def show_inventory(models: list[dict], root: Path = OUTPUT_DIR) -> None:
    """Print the inventory found under `root` as a table: size, mAP50 of the
    .espdl and share kept."""
    if not models:
        print(f"No deployable models in {root}")
        print("Generate one with compress_model.py --quantize ptq (or qat)")
        return

    header = f"{'model':<52}{'px':>5}{'MB':>7}{'mAP50':>8}{'kept':>8}  artifact"
    print(header)
    print("-" * len(header))
    for m in models:
        r = m["report"]
        stages = r.get("stages", {})
        # The .espdl's own mAP (esp-ppq simulating ESP-DL), when measured, and
        # the share of its float model's mAP50-95 it keeps.
        map50 = stages.get("espdl", {}).get("metrics", {}).get("mAP50")
        row = ((r.get("quantization_quality") or {}).get("sets") or {}).get(r.get("metrics_on"))
        kept = (row or {}).get("mAP50-95", {}).get("kept")
        print(f"{m['name']:<52}{r.get('imgsz', '-'):>5}"
              f"{m['artifact'].stat().st_size / 1e6:>7.2f}"
              f"{map50 if map50 is not None else '-':>8}"
              f"{f'{kept:.1%}' if kept is not None else '-':>8}  {m['artifact'].name}")
    print("kept = share of the float model's mAP50-95 the .espdl keeps (reported, never a gate)")


def choose(models: list[dict], pattern: str | None, latest: bool,
           root: Path = OUTPUT_DIR) -> dict:
    """The model to deploy: the latest, or the one `pattern` names (exact name,
    else prefix, else substring); exits if none or several match. `root` is
    only named in the message when there are no models."""
    if not models:
        raise SystemExit(f"No deployable models in {root}")
    if latest:
        return models[0]
    if not pattern:
        raise SystemExit("Pass --model NAME, --latest, or --list")

    # An exact name wins: A_PTF_final_640px_PTQ is also a prefix of
    # A_PTF_final_640px_PTQ_P_KD, and deployment_metrics.py passes full names.
    matches = [m for m in models if m["name"] == pattern]
    if not matches:
        matches = [m for m in models if m["name"].startswith(pattern)]
    if not matches:
        matches = [m for m in models if pattern in m["name"]]
    if not matches:
        raise SystemExit(f"No model matches {pattern!r}. Try --list")
    if len(matches) > 1:
        print(f"{pattern!r} is ambiguous, it matches:")
        for m in matches:
            print(f"  {m['name']}")
        raise SystemExit("Narrow the pattern down")
    return matches[0]


# ===========================================================================
# Header generation
# ===========================================================================

def write_config(dest: Path, model: dict, info: dict) -> Path:
    """model_config.h: the geometry the sketch is compiled against.

    Only what the sketch needs at compile time. Exponents, tensor sizes and
    the output maps are read from the model itself at boot, where they are the
    truth, and checked against these values.
    """
    r = model["report"]
    lines = [
        "// GENERATED by Auxiliar/Compressed/deploy_to_arduino.py -- do not edit by hand.",
        f"// Model:   {model['name']}",
        f"// Recipe:  {r.get('recipe', '?')}",
        f"// Source:  {model['artifact'].name} ({info['bytes']:,} B), flashed exactly as "
        "esp-ppq wrote it",
        "#pragma once",
        "",
        f"#define MODEL_RECIPE \"{r.get('recipe', '?')}\"",
        "",
        "// --- Input, read from the quantized graph ---",
        f"// {info['inputs'][0][1]} (NCHW in esp-ppq; ESP-DL runs it NHWC), int8, "
        f"exponent {info['inputs'][0][2]}.",
        f"constexpr int kInputSize  = {info['size']};",
        f"constexpr int kChannels   = {info['channels']};",
        "",
        "// --- Output: six raw maps (box, score per level) ---",
        "// yolo26: the NMS-free one-to-one branch, decoded as esp-dl's models/yolo26/yolo26.cpp",
        "//         does (top-k by score, no NMS). espdet: ESP-DL's ESPDetPostProcessor (NMS).",
        f"#define MODEL_HEAD_YOLO26 {1 if info['head'] == 'yolo26' else 0}",
    ]
    lines += [f"//   {n:<15} {s}  exponent {e}" for n, s, e in info["outputs"]]
    lines += [f"constexpr int kNumClasses = {info['nc']};", ""]

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # %s, not %d: with --force the size or the class count can be None.
    logger.info("%s: %sx%s, %s classes", dest.name, info["size"], info["size"], info["nc"])
    return dest


def write_array(blob: bytes, source: str, dest: Path, symbol: str = "ship_model") -> Path:
    """model_data.h: the artifact, byte for byte, as a C array.

    ``alignas(16)`` and ``const`` are not decoration. Without const the whole
    model is copied into RAM at boot; the alignment is what ESP-DL's own build
    gives an embedded model (``.balign 16`` in esp-dl's
    data_file_embed_asm_aligned.cmake).
    """
    lines = [
        f"// GENERATED by Auxiliar/Compressed/deploy_to_arduino.py from {source}",
        f"// {len(blob):,} bytes. It has to stay in flash, not in RAM.",
        "#pragma once",
        "#include <cstdint>",
        "",
        f"const unsigned int {symbol}_len = {len(blob)};",
        f"alignas(16) const unsigned char {symbol}[] = {{",
    ]
    lines += ["  " + ", ".join(f"0x{b:02x}" for b in blob[i:i + 16]) + ","
              for i in range(0, len(blob), 16)]
    lines.append("};")

    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("%s: %.2f MB of text for a %.2f MB model",
                dest.name, dest.stat().st_size / 1e6, len(blob) / 1e6)
    return dest


# ===========================================================================
# Pre-flight checks
# ===========================================================================

def check(model: dict, info: dict) -> list[str]:
    """What would make the deployment fail. Better to know before flashing."""
    problems = []
    r = model["report"]

    if model["artifact"].suffix not in BOARD_FORMATS:
        problems.append(f"the board cannot load {model['artifact'].suffix} "
                        f"({', '.join(BOARD_FORMATS)})")

    size, ch, nc = info["size"], info["channels"], info["nc"]
    if len(info["inputs"]) != 1 or not size or ch != 3:
        problems.append(f"input {info['inputs']}: the sketch expects one [1, 3, S, S] image")
    elif r.get("imgsz") and r["imgsz"] != size:
        problems.append(f"the graph takes {size} px but report.json says {r['imgsz']}")

    names = [n for n, _, _ in info["outputs"]]
    if info.get("head") is None:
        problems.append(f"outputs {names}: the sketch decodes exactly one of "
                        + " or ".join(str(v) for v in ESPDL_HEAD_OUTPUTS.values()))
    elif size and nc:
        for (name, shape, _), stride in zip(info["outputs"], [s for s in STRIDES for _ in (0, 1)]):
            is_box = name.startswith("box") or name.endswith("_box")
            want = [1, 4 if is_box else nc, size // stride, size // stride]
            if shape != want:
                problems.append(f"{name} is {shape}, expected {want} (stride {stride})")

    if info["bytes"] > FLASH_FOR_MODEL:
        problems.append(f"{info['bytes']:,} B do not fit the {FLASH_FOR_MODEL:,} B of flash "
                        "left for the model")

    # The correlation with the float model no longer blocks (see
    # compress_model.MLPERF_QUALITY_TARGET): quality is reported, and on the
    # board Model::test() checks the .espdl computes what esp-ppq simulated.

    # "faltantes" is the key that reports from before the translation used; it
    # is still read so those older runs keep being checked.
    missing = r.get("missing") or r.get("faltantes")
    if missing:
        problems.append("the run that produced it did not complete: " + "; ".join(missing))

    return problems


# ===========================================================================
# Compiling and uploading
# ===========================================================================

_ON_WSL = sys.platform == "linux" and Path("/mnt/c/Windows").is_dir()


def find_arduino_cli() -> Path:
    """arduino-cli: on PATH if installed, otherwise the copy the IDE 2 ships."""
    for name in ("arduino-cli", "arduino-cli.exe"):
        if found := shutil.which(name):
            return Path(found)
    bases = [Path("C:/Program Files"), Path.home() / "AppData/Local/Programs"]
    if _ON_WSL:
        bases += [Path("/mnt/c/Program Files"),
                  *Path("/mnt/c/Users").glob("*/AppData/Local/Programs")]
    for base in bases:
        cli = base / "Arduino IDE/resources/app/lib/backend/resources/arduino-cli.exe"
        if cli.is_file():
            return cli
    raise SystemExit("arduino-cli not found: install the Arduino IDE 2 or put "
                     "arduino-cli on the PATH")


def _host_path(p: Path, cli: Path) -> str:
    """The path as the CLI understands it: a Windows .exe called from WSL needs
    the \\\\wsl.localhost\\... form."""
    if _ON_WSL and cli.suffix == ".exe":
        return subprocess.run(["wslpath", "-w", str(p)], capture_output=True,
                              text=True, check=True).stdout.strip()
    return str(p)


def _run_cli(cli: Path, *args: str, capture: bool = False) -> subprocess.CompletedProcess:
    """Run arduino-cli with `args`, optionally capturing its output."""
    # From a WSL folder the .exe inherits a UNC working directory and cmd.exe,
    # which the toolchain spawns, complains about it on every step.
    cwd = "/mnt/c" if _ON_WSL and cli.suffix == ".exe" else None
    return subprocess.run([str(cli), *args], cwd=cwd, capture_output=capture, text=True)


def find_port(cli: Path) -> str:
    """The serial port where an ESP32 is plugged in, if there is exactly one."""
    out = _run_cli(cli, "board", "list", "--format", "json", capture=True)
    try:
        ports = json.loads(out.stdout).get("detected_ports", [])
    except json.JSONDecodeError:
        raise SystemExit(f"arduino-cli board list failed:\n{out.stderr}")
    esp = [p["port"]["address"] for p in ports
           if any(b.get("fqbn", "").startswith("esp32:") for b in p.get("matching_boards", []))]
    if len(esp) == 1:
        return esp[0]
    seen = ", ".join(p["port"]["address"] for p in ports) or "none"
    if not esp:
        # A board in deep sleep (--monitor puts it there on Ctrl+C) drops off USB.
        raise SystemExit(f"No ESP32 detected (ports: {seen}). If the board is asleep, "
                         "press RESET on it; otherwise check the cable, or pass --port")
    raise SystemExit(f"More than one ESP32 detected (ports: {seen}). Pass --port")


def _run_cli_live(cli: Path, *args: str) -> tuple[int, str]:
    """_run_cli, printing the output as it comes AND keeping it to inspect."""
    cwd = "/mnt/c" if _ON_WSL and cli.suffix == ".exe" else None
    proc = subprocess.Popen([str(cli), *args], cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return proc.wait(), "".join(lines)


#: How esptool says the port is held by another program on the PC. Nothing to
#: do with the sketch running on the board: esptool resets the chip into its
#: bootloader and writes over it whatever it is running.
_PORT_BUSY = re.compile(r"could not open port|port is busy|PermissionError|"
                        r"Acceso denegado|Access is denied", re.I)

#: The Arduino IDE 2 opens the port through this helper while its Serial
#: Monitor tab is connected. Stopping it disconnects that tab; the IDE stays open.
_IDE_MONITOR = "serial-monitor.exe"


def _stop_ide_serial_monitors() -> int:
    """Stop the Arduino IDE's serial monitors; returns how many there were."""
    if not (_ON_WSL or sys.platform == "win32"):
        return 0
    listed = subprocess.run(["tasklist.exe", "/FI", f"IMAGENAME eq {_IDE_MONITOR}",
                             "/FO", "CSV", "/NH"], capture_output=True, text=True,
                            errors="replace").stdout
    count = listed.lower().count(_IDE_MONITOR)
    if count:
        subprocess.run(["taskkill.exe", "/IM", _IDE_MONITOR, "/F"],
                       capture_output=True, text=True, errors="replace")
    return count


def upload(sketch_dir: Path, fqbn: str, port: str | None, profile: bool = False,
           bench: int = 0, eval_serial: bool = False) -> str:
    """Compile and flash, over whatever the board is running.

    If the port is held by the Arduino IDE's Serial Monitor, that monitor is
    stopped and the upload retried once. Any other program holding the port
    is only named in the error: it is not this script's to close.
    """
    cli = find_arduino_cli()
    port = port or find_port(cli)
    if not (sketch_dir / "secrets.h").exists():
        logger.warning("No secrets.h in %s: the board will boot serial-only, "
                       "without WiFi or the web page", sketch_dir)
    logger.info("Compiling and uploading to %s with %s (several minutes: "
                "model_data.h is a large file)", port, cli.name)
    command = ("compile", "--upload", "-b", fqbn, "-p", port)
    # PROFILE_MODEL / BENCH_FRAMES / EVAL_SERIAL in ship_detector.ino. compiler.cpp.extra_flags
    # is the property the esp32 core leaves empty for this; build.extra_flags
    # carries the USB CDC defines and must not be overwritten.
    defines = []
    if profile:
        defines.append("-DPROFILE_MODEL=1")
        logger.info("Building with the model profiler: ESP-DL's per-module latencies "
                    "printed once at boot on the serial monitor")
    if bench:
        defines.append(f"-DBENCH_FRAMES={bench}")
        logger.info("Building the latency benchmark: camera + model only, %d frames", bench)
    if eval_serial:
        defines.append("-DEVAL_SERIAL=1")
        logger.info("Building the serial evaluation mode: the PC sends input tensors "
                    "(deployment_metrics.py --raw-maps) or JPEGs (--on-device)")
    if defines:
        command += ("--build-property", "compiler.cpp.extra_flags=" + " ".join(defines))
    command += (_host_path(sketch_dir, cli),)
    code, output = _run_cli_live(cli, *command)

    if code and _PORT_BUSY.search(output):
        stopped = _stop_ide_serial_monitors()
        if stopped:
            logger.warning("%s was held by the Arduino IDE's Serial Monitor: stopped %d "
                           "%s and retrying (the compile is cached).", port, stopped,
                           _IDE_MONITOR)
            code, output = _run_cli_live(cli, *command)
        if code and _PORT_BUSY.search(output):
            raise SystemExit(
                f"{port} is held by another program on the PC (a serial monitor, PuTTY, "
                "a script reading the board...). Close it and run again. What runs on "
                "the board does not matter: the upload resets it and writes over it.")
    if code and "doesn't exist" in output.lower():
        raise SystemExit(
            f"{port} disappeared: the board is not answering over USB. Force its "
            "bootloader by hand -- hold BOOT, press and release RESET, release BOOT -- "
            "and run again.")
    if code:
        raise SystemExit(f"arduino-cli failed (exit {code})")
    return port


#: Sends "sleep" to the sketch (check_sleep_request() in ship_detector.ino) and
#: waits for its answer, through .NET's SerialPort: from WSL the COM port only
#: exists on the Windows side. DTR and RTS stay low, so opening it does not
#: reset the ESP32-S3. Prints SLEEPING, GONE (the port vanished, which deep
#: sleep does, before the answer was read), NO ANSWER, or BUSY (the port could
#: not be opened).
_SLEEP_PS = r"""
$p = New-Object System.IO.Ports.SerialPort '{port}', {baud}
$p.ReadTimeout = 1000
for ($i = 0; $i -lt 10; $i++) {{ try {{ $p.Open(); break }} catch {{ Start-Sleep -Milliseconds 500 }} }}
if (-not $p.IsOpen) {{ 'BUSY'; exit }}
$p.Write("sleep`n")
$state = 'NO ANSWER'
$deadline = (Get-Date).AddSeconds({wait})
while ((Get-Date) -lt $deadline) {{
  try {{ if ($p.ReadLine() -match 'deep sleep') {{ $state = 'SLEEPING'; break }} }}
  catch [System.TimeoutException] {{ }}
  catch {{ $state = 'GONE'; break }}
}}
try {{ $p.Close() }} catch {{ }}
$state
"""


def put_to_sleep(port: str, baudrate: int = 115200, wait_s: int = 15) -> bool:
    """Ask the sketch to enter deep sleep; True once the board confirmed it.

    The sketch checks for the command once per loop, so the answer can take a
    whole inference (Model::run(), ~5 s at 192 px): hence the wait.
    """
    if not (_ON_WSL or sys.platform == "win32") or not re.fullmatch(r"COM\d+", port):
        logger.warning("Sleeping the board is only wired for a Windows COM port (got %s); "
                       "it keeps running. Unplug it to stop it.", port)
        return False
    script = _SLEEP_PS.format(port=port, baud=baudrate, wait=wait_s)
    state = subprocess.run(["powershell.exe", "-NoProfile", "-Command", script],
                           capture_output=True, text=True, errors="replace").stdout.strip()
    state = state.splitlines()[-1] if state else "NO ANSWER"
    if state in ("SLEEPING", "GONE"):
        logger.info("The board is in deep sleep (camera and WiFi off). Press RESET "
                    "on it to wake it up.")
        return True
    if state == "BUSY":
        logger.warning("%s is held by another program: the board keeps running.", port)
    else:
        logger.warning("The board did not confirm the sleep within %d s: it keeps "
                       "running. Is the sketch on it the current one?", wait_s)
    return False


#: Reads the board's serial output until the benchmark's BENCH_JSON line, through
#: .NET's SerialPort as _SLEEP_PS does (from WSL the COM port only exists on the
#: Windows side). DTR and RTS stay low, so opening it does not reset the board.
_BENCH_PS = r"""
$p = New-Object System.IO.Ports.SerialPort '{port}', {baud}
$p.ReadTimeout = 1000
$deadline = (Get-Date).AddSeconds({wait})
while (-not $p.IsOpen -and (Get-Date) -lt $deadline) {{ try {{ $p.Open() }} catch {{ Start-Sleep -Milliseconds 500 }} }}
if (-not $p.IsOpen) {{ 'BUSY'; exit }}
while ((Get-Date) -lt $deadline) {{
  try {{ $l = $p.ReadLine(); $l; if ($l -match '^BENCH_JSON ') {{ break }} }}
  catch [System.TimeoutException] {{ }}
  catch {{ Start-Sleep -Milliseconds 500; try {{ $p.Open() }} catch {{ }} }}
}}
try {{ $p.Close() }} catch {{ }}
"""


def bench_frame_s(report: dict) -> float:
    """Seconds to allow per benchmark frame: compress_model's estimate of the
    slowest frame for this model (ModelCost.frame_ms), doubled for margin,
    and never under 3 s. Without a cost in report.json, 3 s."""
    from compress_model import ModelCost
    cost = report.get("compressed_cost")
    if not cost:
        return 3.0
    return max(3.0, 2 * ModelCost(**cost).frame_ms()[1] / 1000)


def read_bench(port: str, frames: int, baudrate: int = 115200,
               frame_s: float = 3.0) -> dict | None:
    """Wait for the benchmark's result on the serial port; its dict, or None.

    Budget: the boot, then (frames + warm-up) at `frame_s` each. A fixed 3 s
    gave up on A_PTF_final 640 px, whose run() takes ~14.8 s (2026-11-20):
    main() passes the model's own estimate (bench_frame_s).
    """
    if not (_ON_WSL or sys.platform == "win32") or not re.fullmatch(r"COM\d+", port):
        logger.warning("Reading the benchmark is only wired for a Windows COM port (got %s); "
                       "watch it with --monitor", port)
        return None
    wait = int(60 + (frames + 3) * frame_s)
    logger.info("Waiting for the benchmark on %s (up to %d s)...", port, wait)
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                          _BENCH_PS.format(port=port, baud=baudrate, wait=wait)],
                         capture_output=True, text=True, errors="replace").stdout
    for raw in out.splitlines():
        line = raw.rstrip("\r")
        if line.startswith(("BENCH ", "  ")):
            print(line)
        if line.startswith("BENCH_JSON "):
            return json.loads(line[len("BENCH_JSON "):])
    logger.error("No BENCH_JSON line from the board. Last lines:\n%s",
                 "\n".join(out.splitlines()[-15:]))
    return None


def monitor(port: str | None, baudrate: int = 115200, sleep_on_exit: bool = True) -> None:
    """The board's serial output, through arduino-cli, until Ctrl+C.

    Right after a flash the ESP32-S3 resets and its USB port vanishes for a few
    seconds; arduino-cli fails at once while it is gone, so it is retried.
    Leaving with Ctrl+C puts the board into deep sleep, so it does not keep
    inferring and heating up unattended (sleep_on_exit=False leaves it running).
    """
    cli = find_arduino_cli()
    port = port or find_port(cli)
    logger.info("Serial monitor on %s at %d baud. Ctrl+C to leave%s. If the boot "
                "report ([ OK ]/[FAIL], build stamp, URL) is missing, press RESET "
                "on the board.", port, baudrate,
                " (the board then goes to deep sleep)" if sleep_on_exit else "")
    deadline = time.monotonic() + 20
    watched = False
    while True:
        started = time.monotonic()
        try:
            code = _run_cli(cli, "monitor", "-p", port, "-c", f"baudrate={baudrate}").returncode
        except KeyboardInterrupt:
            watched = True
            break
        # A monitor that ran for a while was closed on purpose; one that failed
        # at once is the port still coming back.
        if time.monotonic() - started > 5:
            watched = True
            break
        if code == 0 or time.monotonic() > deadline:
            break
        time.sleep(1)

    if watched and sleep_on_exit:
        print()
        logger.info("Asking the board to sleep...")
        put_to_sleep(port, baudrate)


# ===========================================================================
# CLI
# ===========================================================================

def parse_args(argv=None):
    """Command-line arguments."""
    ap = argparse.ArgumentParser(
        description="Leave Arduino/ship_detector/ ready for a compressed model.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true",
                    help="Show the available models and exit")
    ap.add_argument("--model", metavar="NAME",
                    help="Model folder under Compressed_models/<base>/ (a prefix is enough, "
                         "e.g. A_PTF_final_640px)")
    ap.add_argument("--latest", action="store_true",
                    help="Deploy the most recent model")
    ap.add_argument("--dry-run", action="store_true",
                    help="Show what it would do, writing nothing")
    ap.add_argument("--force", action="store_true",
                    help="Deploy even if the checks fail")
    ap.add_argument("--sketch-dir", type=Path, default=SKETCH_DIR)
    ap.add_argument("--models-dir", type=Path, default=OUTPUT_DIR,
                    help="Where the compressed models are (compress_model.py --output-dir)")
    ap.add_argument("--upload", action="store_true",
                    help="After writing the headers, compile and flash with arduino-cli")
    ap.add_argument("--port", help="Serial port for --upload (default: the only "
                                   "ESP32 detected, e.g. COM7)")
    ap.add_argument("--fqbn", default=DEFAULT_FQBN,
                    help=f"Board and options for --upload (default: {DEFAULT_FQBN})")
    ap.add_argument("--profile", action="store_true",
                    help="With --upload: build with ESP-DL's per-module profile, printed "
                         "once at boot (watch it with --monitor)")
    ap.add_argument("--bench", type=int, default=0, metavar="N",
                    help="With --upload: build the latency benchmark (camera + model only: "
                         "no WiFi, no web server), time N frames on the chip and save the "
                         "statistics as bench.json in the model's folder (N <= 500)")
    ap.add_argument("--eval-serial", action="store_true",
                    help="With --upload: build the serial evaluation mode (no camera, no "
                         "WiFi; deployment_metrics.py --raw-maps and --on-device drive it)")
    ap.add_argument("--monitor", action="store_true",
                    help="Open the board's serial monitor: after flashing with --upload, "
                         "or on its own to only watch the board (next to --list, --model "
                         "or --latest it needs --upload)")
    ap.add_argument("--keep-running", action="store_true",
                    help="Leaving --monitor with Ctrl+C puts the board into deep sleep "
                         "(RESET wakes it); this leaves it inferring instead")
    ap.add_argument("--baud", type=int, default=115200,
                    help="Serial monitor speed; Serial.begin() in the sketch uses 115200")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    """Deploy (and optionally flash, benchmark or monitor); 0 on success."""
    args = parse_args(argv)
    if args.profile and not args.upload:
        raise SystemExit("--profile changes how the sketch is built: use it with --upload")
    if args.bench and not args.upload:
        raise SystemExit("--bench builds the sketch in benchmark mode: use it with --upload")
    if args.eval_serial and (not args.upload or args.bench):
        raise SystemExit("--eval-serial needs --upload and excludes --bench")
    if not 0 <= args.bench <= 500:
        raise SystemExit("--bench takes 1..500 frames (each is kept in the chip's RAM)")
    if args.monitor and not (args.upload or args.model or args.latest or args.list):
        monitor(args.port, args.baud, sleep_on_exit=not args.keep_running)
        return 0
    if args.monitor and not args.upload:
        # Without --upload the board still runs the previous binary, so watching
        # it next to a deploy would show the old model as if it were the new one.
        raise SystemExit("--monitor goes alone (only watch the board) or with --upload "
                         "(watch it after flashing); next to --list, --model or --latest "
                         "it needs --upload")
    models = inventory(args.models_dir)

    if args.list:
        show_inventory(models, args.models_dir)
        return 0

    model = choose(models, args.model, args.latest, args.models_dir)
    blob = model["artifact"].read_bytes()
    info = read_espdl(model["artifact"])
    r = model["report"]
    final = (r.get("final") or {}).get("metrics", {})

    print()
    print(f"Model:      {model['name']}")
    print(f"Artifact:   {model['artifact'].name}  ({info['bytes']:,} B, flashed as esp-ppq "
          "wrote it)")
    for name, shape, exp in info["inputs"]:
        print(f"Input:      {name} {shape}  int8, exponent {exp}")
    for name, shape, exp in info["outputs"]:
        print(f"Output:     {name:<7} {shape}  exponent {exp}")
    if final:
        print(f"mAP50 of the .espdl (esp-ppq simulation): {final.get('mAP50')}")
    quality = r.get("quantization_quality") or {}
    for name, row in (quality.get("sets") or {}).items():
        m50, m95 = row["mAP50"], row["mAP50-95"]
        kept = "-" if m95["kept"] is None else f"{m95['kept']:.1%}"
        print(f"Against its float model ({quality['reference_stage']}, {name}): mAP50 "
              f"{m50['float']} -> {m50['espdl']}, mAP50-95 kept {kept}")
    if r.get("espdl_corr") is not None:
        print(f"Correlation with the float model, worst map: {r['espdl_corr']:.4f} "
              "(diagnostic only)")
    print()

    problems = check(model, info)
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        print()
        if not args.force:
            print("Nothing was written. Use --force to deploy anyway.")
            return 1
        print("Deploying anyway because --force was passed.")
        print()
    else:
        print(f"Checks: one [1,3,S,S] input, {info['head']}'s six maps at stride 8/16/32, fits the "
              "flash, run complete.")
        print()

    if args.dry_run:
        print("--dry-run: nothing was written. It would have written:")
        print(f"  {args.sketch_dir / 'model_config.h'}")
        print(f"  {args.sketch_dir / 'model_data.h'}")
        return 0

    if not args.sketch_dir.is_dir():
        raise SystemExit(f"No sketch at {args.sketch_dir}")

    write_config(args.sketch_dir / "model_config.h", model, info)
    write_array(blob, model["artifact"].name, args.sketch_dir / "model_data.h")

    print()
    print(f"Sketch updated at {args.sketch_dir}")
    print()
    if args.upload:
        port = upload(args.sketch_dir, args.fqbn, args.port, profile=args.profile,
                      bench=args.bench, eval_serial=args.eval_serial)
        if args.eval_serial:
            print(f"Uploaded in serial evaluation mode on {port}.")
            return 0
        print()
        if args.bench:
            result = read_bench(port, args.bench, args.baud, bench_frame_s(model["report"]))
            if result is None:
                return 1
            result.update({"model": model["name"], "artifact": model["artifact"].name,
                           "artifact_bytes": model["artifact"].stat().st_size,
                           "artifact_sha256": hashlib.sha256(blob).hexdigest(),
                           "fqbn": args.fqbn,
                           "measured": time.strftime("%Y-%m-%dT%H:%M:%S")})
            dest = model["folder"] / "bench.json"
            dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"\nSaved {dest}. The board keeps repeating the result; flash the normal "
                  "sketch again (without --bench) to get the camera server back.")
            return 0
        print("Uploaded. In the serial monitor, check that the build stamp is from")
        print("NOW; the URL to open appears there too.")
        if args.monitor:
            print()
            monitor(port, args.baud, sleep_on_exit=not args.keep_running)
        return 0

    print("Now, in the Arduino IDE (or run again with --upload):")
    print("  1. Open Arduino/ship_detector/ship_detector.ino")
    print("  2. Compile and upload")
    print("  3. In the serial monitor, check that the build stamp is from NOW. If")
    print("     it did not change, the upload did not go through and what you see")
    print("     is the previous binary.")
    print("  4. The URL appears in the monitor: open it to see the video with the")
    print("     detection boxes and the live timings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
