#!/usr/bin/env python3
"""
Check, end to end, that the board runs the deployed model on what it sees
by comparing it with the PC running the very same quantized graph that was
flashed, on the very same image. "The page shows no boxes" can mean the camera
does not reach the model, the model runs wrong on the board, or the model
simply does not see a ship: this script separates the three.

Usage examples
--------------
# 1. CAMERA: is the camera image what the model reads, and does the board
#    compute what the PC computes? Compares 5 of the board's own frames.
python Auxiliar/Compressed/board_check.py --board http://<board-ip> --camera 5

# 2. VIDEO THROUGH THE BOARD: 1 frame in 30 of a ship video is POSTed to /infer
#    and goes through the exact camera path on the board (decode, preprocess,
#    run, postprocess). No screen, no glare, known content.
python Auxiliar/Compressed/board_check.py --board http://<board-ip> --video "Videos/Predict/<file>.mp4" --every 30

# The same with at most 50 images of a folder, saving the annotated frames and
# the per-frame results
python Auxiliar/Compressed/board_check.py --board <board-ip> --images Dataset/labeled/correct-labels/train/images --max 50 --save checked.mp4 --json checked.json

# 3. OFFLINE: the same, simulated on the PC, with no board at all. It answers
#    "what would the board detect on this video?" before flashing anything.
python Auxiliar/Compressed/board_check.py --offline --video "Videos/Predict/<file>.mp4" --every 30

# Thresholds other than the defaults (keep them equal to kConfThreshold and
# kIouThreshold in the sketch), and explicit sketch and models folders
python Auxiliar/Compressed/board_check.py --offline --images Dataset/labeled/correct-labels/test/images --conf 0.25 --iou 0.45 --sketch-dir Arduino/ship_detector --models-dir Compressed_models

Notes
-----
Exactly one of --camera, --video or --images is required; --board is
required unless --offline, and --offline does not take --camera (the camera
is on the board). A --board without http:// gets it added.

What each comparison proves:
  input  board vs PC   The board's int8 input tensor against the PC preprocessing
                       the board's OWN JPEG the way ESP-DL's ImagePreprocessor
                       does (letterbox geometry, nearest-neighbour resize and
                       half-up rounding, read from its source). If they match,
                       the camera image is what Model::run() reads. It also
                       measures the decoder's channel order (RGB or BGR).
  output board vs PC   esp-ppq runs the deployed quantized graph on the board's
                       input tensor. If the six maps match to a couple of LSB,
                       ESP-DL on the board computes the same model. (The boot
                       report's Model::test() checks the same on one stored
                       input; this checks it on what the camera sees.)

The model is taken from model_config.h ("// Model:") and its .espdl's size is
checked against the length recorded in model_data.h, so the PC compares against
what was flashed, not against a similar file. The graph simulated is the
.native esp-ppq saved next to that .espdl.

Runs in the project's .venv (requirements.txt).
"""

import argparse
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compressed_store as store  # noqa: E402
from compress_model import ESPDL_HEAD_OUTPUTS, OUTPUT_DIR  # noqa: E402
from deploy_to_arduino import SKETCH_DIR, STRIDES, read_espdl  # noqa: E402

#: Must match SnapHeader in ship_detector.ino.
N_MAPS = 6
HEADER = struct.Struct(f"<4s5I7i{5 * N_MAPS}if")
HEADER_FIELDS = ("magic", "frame", "flags", "jpeg_len", "input_len", "output_len",
                 "input_size", "channels", "classes", "input_exponent", "src_w", "src_h",
                 "maps", *(f"{k}{i}" for k in ("map_h", "map_w", "map_c", "map_exp", "map_bytes")
                           for i in range(N_MAPS)), "run_ms")

#: Geometry of the camera frames (QVGA). Frames sent to /infer are resized to
#: fit it, so the board letterboxes them the same way as its own.
CAMERA_W, CAMERA_H = 320, 240


# ===========================================================================
# The deployed model
# ===========================================================================

def deployed_model(sketch_dir: Path = SKETCH_DIR, models_dir: Path = OUTPUT_DIR) -> tuple[str, Path]:
    """(name, .espdl) of the model model_config.h names, its size checked
    against the length model_data.h records."""
    config = (sketch_dir / "model_config.h").read_text(encoding="utf-8")
    m = re.search(r"^// Model:\s+(\S+)", config, re.M)
    if not m:
        raise SystemExit("model_config.h does not say which model it is; redeploy it")
    name = m.group(1)
    folder = store.find(name, models_dir)   # Compressed_models/<base>/<name>/
    artifacts = sorted(folder.glob("*.espdl")) if folder else []
    if not artifacts:
        raise SystemExit(f"model_config.h names {name}, which has no .espdl in {models_dir}")
    size = artifacts[0].stat().st_size

    with (sketch_dir / "model_data.h").open(encoding="utf-8") as f:
        head = "".join(next(f) for _ in range(8))
    n = re.search(r"_len = (\d+);", head)
    if not n or int(n.group(1)) != size:
        raise SystemExit(
            f"model_data.h holds {n.group(1) if n else '?'} bytes and {name} has "
            f"{size}: the sketch was deployed from something else. Redeploy.")
    return name, artifacts[0]


class Model:
    """The deployed quantized graph, simulated by esp-ppq exactly as ESP-DL runs it."""

    def __init__(self, artifact: Path):
        """Read the graph's geometry and load its .native into esp-ppq's executor."""
        from esp_ppq.api import load_native_graph
        from esp_ppq.executor import TorchExecutor

        self.info = read_espdl(artifact)
        self.size, self.nc = self.info["size"], self.info["nc"]
        if self.info["head"] is None:
            raise SystemExit(f"{artifact.name}: outputs {[n for n, _, _ in self.info['outputs']]} "
                             "are neither ESPDet's nor YOLO26's one-to-one maps")
        self.head = self.info["head"]
        self.names = ESPDL_HEAD_OUTPUTS[self.head]
        self.in_exp = self.info["inputs"][0][2]
        self.map_exp = {n: e for n, _, e in self.info["outputs"]}
        graph = load_native_graph(str(artifact.with_suffix(".native")))
        self.executor = TorchExecutor(graph=graph, device="cpu")

    def run(self, x: np.ndarray, in_exp: int | None = None) -> dict[str, np.ndarray]:
        """int8 NHWC input -> the six maps, NHWC floats (already multiples of their LSB)."""
        import torch
        e = self.in_exp if in_exp is None else in_exp
        real = x.astype(np.float32) * np.float32(2.0 ** e)
        t = torch.from_numpy(real.reshape(1, self.size, self.size, 3).transpose(0, 3, 1, 2).copy())
        outs = self.executor.forward(inputs=t, output_names=self.names)
        return {n: o.detach().cpu().numpy()[0].transpose(1, 2, 0) for n, o in zip(self.names, outs)}

    def input_to_pixels(self, x: np.ndarray, in_exp: int) -> np.ndarray:
        """A raw int8 input tensor back to (H, W, C) in 0..255 pixel levels."""
        return x.astype(np.float32).reshape(self.size, self.size, 3) * np.float32(2.0 ** in_exp) * 255


# ===========================================================================
# ESP-DL's pipeline, in numpy
# ===========================================================================

def letterbox_geometry(w: int, h: int, size: int) -> tuple[int, int, int, int]:
    """ImagePreprocessor::preprocess() with letterbox: (left, top, content_w, content_h)."""
    f32 = np.float32
    sx, sy = f32(size) / f32(w), f32(size) / f32(h)
    scale = min(sx, sy)
    top = bottom = left = right = 0
    if sx < sy:
        pad = size - int(scale * f32(h))
        top, bottom = pad // 2, pad - pad // 2
    else:
        pad = size - int(scale * f32(w))
        left, right = pad // 2, pad - pad // 2
    return left, top, size - left - right, size - top - bottom


def board_letterbox(rgb: np.ndarray, size: int, swap_red_blue: bool = False) -> np.ndarray:
    """ESP-DL's ImagePreprocessor letterbox (grey 114, nearest neighbour), in
    0..255 pixels: the size x size image the board quantizes. Returns HWC uint8."""
    f32 = np.float32
    h, w = rgb.shape[:2]
    left, top, cw, ch = letterbox_geometry(w, h, size)
    # Nearest neighbour: src index = min(int(i * src/dst), src - 1).
    xs = np.minimum((np.arange(cw, dtype=f32) * (f32(w) / f32(cw))).astype(np.int32), w - 1)
    ys = np.minimum((np.arange(ch, dtype=f32) * (f32(h) / f32(ch))).astype(np.int32), h - 1)
    img = np.full((size, size, 3), 114, np.uint8)
    src = rgb[ys][:, xs]
    img[top:top + ch, left:left + cw] = src[..., ::-1] if swap_red_blue else src
    return img


def board_preprocess(rgb: np.ndarray, size: int, in_exp: int, swap_red_blue: bool = False) -> np.ndarray:
    """ESP-DL's ImagePreprocessor (mean 0, std 255, letterbox grey 114), operation
    by operation in float32: the raw int8 input tensor, NHWC."""
    f32 = np.float32
    img = board_letterbox(rgb, size, swap_red_blue)
    # quantize((p - 0) / 255, 2^-e): round half up, clipped to int8.
    v = img.astype(f32) * f32(1.0 / 255.0)
    q = np.floor(v * f32(2.0 ** -in_exp) + f32(0.5))
    return np.clip(q, -128, 127).astype(np.int8)


def decode(maps: dict[str, np.ndarray], conf: float, iou_thr: float, m: "Model",
           max_dets: int = 16):
    """The board's decoder, in MODEL pixels: anchors at stride s offset by s/2,
    box = centre -/+ ltrb * s, score threshold; then greedy NMS for ESPDet
    (ESPDetPostProcessor), or for YOLO26's one-to-one maps the top
    `max_dets` by score with no NMS (esp-dl's yolo26.cpp, as the sketch ports
    it). Returns ([(x1, y1, x2, y2, score)], best score over every cell)."""
    boxes, scores = [], []
    for k, s in enumerate(STRIDES):
        b, sc = maps[m.names[2 * k]], maps[m.names[2 * k + 1]]
        hh, ww = sc.shape[:2]
        gy, gx = np.mgrid[0:hh, 0:ww]
        cx, cy = gx * s + s // 2, gy * s + s // 2
        boxes.append(np.stack([cx - b[..., 0] * s, cy - b[..., 1] * s,
                               cx + b[..., 2] * s, cy + b[..., 3] * s], -1).reshape(-1, 4))
        scores.append(1 / (1 + np.exp(-sc.max(-1).reshape(-1))))
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    keep = np.flatnonzero(scores >= conf)
    keep = keep[np.argsort(-scores[keep])]
    if m.head == "yolo26":
        chosen = keep[:max_dets]
        return [(*boxes[i], scores[i]) for i in chosen], float(scores.max())
    chosen = []
    for i in keep:
        if len(chosen) >= max_dets:
            break
        if all(_iou(boxes[i], boxes[j]) <= iou_thr for j in chosen):
            chosen.append(i)
    return [(*boxes[i], scores[i]) for i in chosen], float(scores.max())


def _iou(a, b):
    """IoU of two xyxy boxes."""
    w =max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


#: kJpegMax in ship_detector.ino: /infer rejects anything larger.
JPEG_MAX = 64 * 1024


def to_camera_jpeg(bgr: np.ndarray, quality: int = 90) -> bytes:
    """Fit a frame inside QVGA, as the camera would deliver it, as baseline JPEG
    (quality lowered in steps of 10, down to 30, until it fits JPEG_MAX)."""
    h, w = bgr.shape[:2]
    r = min(CAMERA_W / w, CAMERA_H / h)
    small = cv2.resize(bgr, (max(1, round(w * r)), max(1, round(h * r))),
                       interpolation=cv2.INTER_AREA)
    while True:
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality,
                                               cv2.IMWRITE_JPEG_PROGRESSIVE, 0])
        if not ok:
            raise RuntimeError("could not encode the frame")
        if len(buf) <= JPEG_MAX or quality <= 30:
            return buf.tobytes()
        quality -= 10


def decode_jpeg_rgb(jpeg: bytes) -> np.ndarray:
    """Decode a JPEG with OpenCV into an RGB array."""
    bgr =cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("the JPEG does not decode on the PC")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ===========================================================================
# Talking to the board
# ===========================================================================

def parse_snapshot(body: bytes, names: list[str]) -> dict:
    """Unpack a /capture or /infer answer (SnapHeader + JPEG + input + maps)."""
    if len(body) < HEADER.size or body[:4] != b"SHP3":
        raise RuntimeError("the answer is not an ESP-DL snapshot (SHP3); is the current "
                           "sketch flashed?")
    h = dict(zip(HEADER_FIELDS, HEADER.unpack_from(body)))
    p = HEADER.size
    h["jpeg"] = body[p:p + h["jpeg_len"]]
    p += h["jpeg_len"]
    h["input"] = np.frombuffer(body[p:p + h["input_len"]], np.int8)
    p += h["input_len"]
    h["maps_raw"], h["map_exp"] = {}, {}
    for i, name in enumerate(names):
        shape = (h[f"map_h{i}"], h[f"map_w{i}"], h[f"map_c{i}"])
        nbytes = int(np.prod(shape)) * h[f"map_bytes{i}"]
        dtype = np.int8 if h[f"map_bytes{i}"] == 1 else np.int16
        h["maps_raw"][name] = np.frombuffer(body[p:p + nbytes], dtype).reshape(shape)
        h["map_exp"][name] = h[f"map_exp{i}"]
        p += nbytes
    if p != len(body):
        raise RuntimeError(f"snapshot of {len(body)} B, the header accounts for {p}")
    s = h["input_size"]
    if h["input_len"] != s * s * h["channels"]:
        raise RuntimeError(f"input of {h['input_len']} B for a {s}x{s}x{h['channels']} tensor: "
                           "padded layout, which this script does not unpack")
    h["maps"] = {n: q.astype(np.float32) * np.float32(2.0 ** h["map_exp"][n])
                 for n, q in h["maps_raw"].items()}
    return h


def http(url: str, data: bytes | None = None, timeout: float = 40) -> bytes:
    """GET `url`, or POST `data` to it as a JPEG; the body of the answer."""
    req =urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "image/jpeg"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url}: HTTP {e.code} {e.read()[:200]!r}") from None


# ===========================================================================
# Comparisons
# ===========================================================================

def compare_input(snap: dict, m: Model) -> dict:
    """The board's input tensor against the PC preprocessing the board's JPEG,
    both in 0..255 pixel levels."""
    rgb = decode_jpeg_rgb(snap["jpeg"])
    e = snap["input_exponent"]
    board = m.input_to_pixels(snap["input"], e)
    res = {}
    for name, swap in (("RGB", False), ("BGR", True)):
        pc = m.input_to_pixels(board_preprocess(rgb, m.size, e, swap), e)
        diff = np.abs(board - pc)
        res[name] = {"mean": float(diff.mean()), "p99": float(np.percentile(diff, 99)),
                     "exact": float((diff < 0.5).mean()),
                     "corr": float(np.corrcoef(board.ravel(), pc.ravel())[0, 1])}
    res["order"] = "RGB" if res["RGB"]["mean"] <= res["BGR"]["mean"] else "BGR"
    res["digest"] = hash(snap["input"].tobytes())
    return res


def compare_output(snap: dict, m: Model) -> dict:
    """esp-ppq on the board's own input against the board's six maps, in LSB of each map."""
    pc = m.run(snap["input"], snap["input_exponent"])
    box, score = [], []
    for name in m.names:
        lsb = 2.0 ** snap["map_exp"][name]
        d = (np.abs(pc[name].astype(np.float64) - snap["maps"][name].astype(np.float64)) / lsb).ravel()
        (box if name.startswith("box") or name.endswith("_box") else score).append(d)
    box, score = np.concatenate(box), np.concatenate(score)
    return {"boxes_max": float(box.max()), "boxes_p99": float(np.percentile(box, 99)),
            "scores_max": float(score.max()), "scores_p99": float(np.percentile(score, 99)),
            "pc_maps": pc}


def verdict(ok: bool) -> str:
    """The OK/FAIL tag of a summary line."""
    return "OK  " if ok else "FAIL"


def report_snapshot(snap, m, args, label) -> dict:
    """Compare one snapshot's input and maps with the PC, print it; the results."""
    ci, co = compare_input(snap, m), compare_output(snap, m)
    board_dets, board_best = decode(snap["maps"], args.conf, args.iou, m)
    pc_dets, pc_best = decode(co["pc_maps"], args.conf, args.iou, m)
    o = ci[ci["order"]]
    print(f"\n{label}  frame {snap['frame']}  run {snap['run_ms']:.0f} ms")
    print(f"  input   board vs PC ({ci['order']}): mean |diff| {o['mean']:.2f} levels, "
          f"p99 {o['p99']:.0f}, exact {100 * o['exact']:.1f}%, corr {o['corr']:.4f}"
          f"   [other order: corr {ci['BGR' if ci['order'] == 'RGB' else 'RGB']['corr']:.4f}]")
    print(f"  output  board vs PC on the board's input: boxes max {co['boxes_max']:.0f} LSB "
          f"(p99 {co['boxes_p99']:.0f}), scores max {co['scores_max']:.0f} LSB "
          f"(p99 {co['scores_p99']:.0f})")
    print(f"  best score: board {board_best:.3f}  PC {pc_best:.3f}   "
          f"detections >= {args.conf}: board {len(board_dets)}  PC {len(pc_dets)}")
    for d in board_dets[:3]:
        print(f"     board  score={d[4]:.2f}  [{d[0]:.0f} {d[1]:.0f} {d[2]:.0f} {d[3]:.0f}] model px")
    return {"in": ci, "out": co, "board_dets": board_dets, "board_best": board_best,
            "pc_best": pc_best}


def summarise(results: list[dict]) -> None:
    """Print the OK/FAIL verdicts over every compared snapshot."""
    if not results:
        return
    ins = [r["in"][r["in"]["order"]] for r in results]
    orders = {r["in"]["order"] for r in results}
    in_ok = all(i["corr"] > 0.97 and i["mean"] < 4 for i in ins)
    frozen = len(results) > 1 and len({r["in"]["digest"] for r in results}) == 1
    out_ok = all(r["out"]["scores_p99"] <= 2 and r["out"]["boxes_p99"] <= 2 for r in results)
    print("\n" + "=" * 72)
    print(f"[{verdict(in_ok)}] the model input IS the frame: worst corr "
          f"{min(i['corr'] for i in ins):.4f}, worst mean |diff| "
          f"{max(i['mean'] for i in ins):.2f} levels (JPEG decoders differ by a few)")
    if orders == {"BGR"}:
        print("[FAIL] the board decodes the JPEG as BGR: set kSwapRedBlue = true in "
              "ship_detector.ino and reflash")
    elif orders == {"RGB"}:
        print("[OK  ] channel order RGB, as the model was trained")
    if frozen:
        print("[FAIL] every frame gave a byte-identical input tensor: the camera image "
              "is not changing what the model reads")
    print(f"[{verdict(out_ok)}] the board computes the model like the PC: worst p99 "
          f"boxes {max(r['out']['boxes_p99'] for r in results):.0f} LSB, scores "
          f"{max(r['out']['scores_p99'] for r in results):.0f} LSB")
    print("=" * 72)


# ===========================================================================
# Modes
# ===========================================================================

def frames_from(args):
    """(label, BGR frame) from --video or --images."""
    if args.video:
        cap = cv2.VideoCapture(str(args.video))
        if not cap.isOpened():
            raise SystemExit(f"cannot open {args.video}")
        i = sent = 0
        while sent < args.max:
            ok, frame = cap.read()
            if not ok:
                break
            if i % args.every == 0:
                yield f"frame {i:6d}", frame
                sent += 1
            i += 1
        cap.release()
    else:
        files = sorted(p for p in Path(args.images).iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        for p in files[:args.max]:
            yield p.name, cv2.imread(str(p))


def run_camera(args, m):
    """--camera: compare N new camera frames from /capture (60 s per frame at most)."""
    results, last = [], None
    deadline = time.time() + 60 * args.camera
    while len(results) < args.camera and time.time() < deadline:
        snap = parse_snapshot(http(f"{args.board}/capture"), m.names)
        if snap["frame"] == last or snap["flags"] & 1:
            time.sleep(0.5)
            continue
        last = snap["frame"]
        results.append(report_snapshot(snap, m, args, "camera"))
    summarise(results)


def run_frames(args, m):
    """--video/--images: each frame through /infer, or simulated with --offline."""
    writer, results, rows = None, [], []
    for label, frame in frames_from(args):
        jpeg = to_camera_jpeg(frame)
        if args.offline:
            x = board_preprocess(decode_jpeg_rgb(jpeg), m.size, m.in_exp)
            dets, best = decode(m.run(x), args.conf, args.iou, m)
            print(f"{label}  best {best:.3f}  detections {len(dets)}")
            rows.append({"frame": label, "best": best, "dets": len(dets)})
        else:
            t = time.time()
            snap = parse_snapshot(http(f"{args.board}/infer", data=jpeg), m.names)
            r = report_snapshot(snap, m, args, f"{label} ({time.time() - t:.1f} s)")
            results.append(r)
            dets, best = r["board_dets"], r["board_best"]
            rows.append({"frame": label, "best": best, "dets": len(dets)})

        if args.save:
            shown = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            draw(shown, dets, m.size)
            if writer is None:
                writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"),
                                         2, (shown.shape[1], shown.shape[0]))
            writer.write(shown)
    if writer:
        writer.release()
        print(f"\nannotated frames: {args.save}")

    if rows:
        best = np.array([r["best"] for r in rows])
        hit = sum(r["dets"] > 0 for r in rows)
        who = "PC simulating the board" if args.offline else "board"
        print(f"\n{who}: {len(rows)} frames, {hit} with >= 1 detection at conf "
              f">= {args.conf}; best score median {np.median(best):.3f}, max {best.max():.3f}")
    summarise(results)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")


def draw(img, dets, size):
    """Boxes from model pixels back onto the QVGA frame (undo ESP-DL's letterbox)."""
    h, w = img.shape[:2]
    left, top, cw, ch = letterbox_geometry(w, h, size)
    kx, ky = w / cw, h / ch
    for x1, y1, x2, y2, sc in dets:
        p1 = (int((x1 - left) * kx), int((y1 - top) * ky))
        p2 = (int((x2 - left) * kx), int((y2 - top) * ky))
        cv2.rectangle(img, p1, p2, (80, 255, 80), 1)
        cv2.putText(img, f"{sc:.2f}", (p1[0], max(10, p1[1] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 255, 80), 1)


def parse_args(argv=None):
    """Command-line arguments, validated (--board normalised to http://...)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", help="Board URL, e.g. http://<board-ip>")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int, metavar="N",
                     help="Compare N of the board's own camera frames")
    src.add_argument("--video", type=Path, help="Send frames of this video")
    src.add_argument("--images", type=Path, help="Send the images in this folder")
    ap.add_argument("--offline", action="store_true",
                    help="Simulate the board on the PC instead of sending frames")
    ap.add_argument("--every", type=int, default=30, help="With --video: 1 frame in N")
    ap.add_argument("--max", type=int, default=40, help="Maximum frames or images")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="Threshold; keep it equal to kConfThreshold in the sketch")
    ap.add_argument("--iou", type=float, default=0.45,
                    help="NMS IoU; keep it equal to kIouThreshold in the sketch")
    ap.add_argument("--save", type=Path, help="Write the frames with the boxes to this .mp4")
    ap.add_argument("--json", type=Path, help="Write the per-frame results here")
    ap.add_argument("--sketch-dir", type=Path, default=SKETCH_DIR)
    ap.add_argument("--models-dir", type=Path, default=OUTPUT_DIR,
                    help="Where the deployed model's folder is (compress_model.py --output-dir)")
    args = ap.parse_args(argv)
    if args.offline and args.camera:
        ap.error("--offline needs --video or --images: the camera is on the board")
    if not args.offline and not args.board:
        ap.error("pass --board URL, or --offline to simulate it")
    if args.board:
        args.board = args.board.rstrip("/")
        if not args.board.startswith("http"):
            args.board = "http://" + args.board
    return args


def main(argv=None) -> int:
    """Load the deployed model and run the chosen mode."""
    args = parse_args(argv)
    name, artifact = deployed_model(args.sketch_dir, args.models_dir)
    m = Model(artifact)
    print(f"model {name}: {m.size}x{m.size}, {m.nc} class(es), input int8 NHWC exponent "
          f"{m.in_exp}, six maps; esp-ppq simulating the same graph as model_data.h")
    if args.camera:
        run_camera(args, m)
    else:
        run_frames(args, m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
