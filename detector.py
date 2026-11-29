"""Local vehicle/parking-occupancy detector.

Runs YOLOv8n (ONNX) on the machine itself, then decides per parking spot using:
  - vehicle-only classes (people/bicycles are ignored)
  - geometry: the vehicle must actually sit inside the stall polygon
  - tracking: a vehicle must stay nearly still for a while before it counts
    as parked, which is what rejects a car simply driving past

No internet connection is needed at runtime.
"""
from __future__ import annotations

import ast
import base64
import json
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "models", "yolov8n.onnx")
CALIB_FILE = os.path.join(HERE, "calibration.json")
CONFIG_FILE = os.path.join(HERE, "vision_config.json")

VEHICLES = {"car", "truck", "bus", "motorcycle"}
IGNORED = {"person", "bicycle"}          # never count as a parked vehicle
OBJECT_CLASSES = None                     # everything else non-ignored => "object"

DEFAULT_CONFIG = {
    "conf": 0.35,          # minimum detection confidence
    "iou": 0.45,           # non-max suppression
    "min_area": 0.012,     # bbox must be at least this fraction of the frame
    "min_overlap": 0.48,   # fraction of the bbox that must be inside the stall
    "enter_s": 1.6,        # seconds a vehicle must be stable before the tracker counts it
    "confirm_s": 0.4,      # short state-machine debounce after the tracker confirms it
    "object_s": 2.2,       # same for a non-vehicle object
    "exit_s": 3.0,         # seconds of absence before a spot becomes empty again
    "max_speed": 0.06,     # image-widths / second; faster => passing, not parked
    "max_drift": 0.09,     # total movement allowed during the confirm window
    "window_s": 1.5,       # motion is measured over this window
    "imgsz": 640,
    "enabled": True,
}

# The machine sits between the two spaces. These are sensible starting polygons:
# left spot = left half of the picture, right spot = right half, both slightly
# narrower at the top (perspective). Auto-calibration adjusts the inner edges.
DEFAULT_SPOTS = [
    {"id": 1, "points": [[0.03, 0.16], [0.465, 0.16], [0.49, 0.98], [0.02, 0.98]]},
    {"id": 2, "points": [[0.535, 0.16], [0.97, 0.16], [0.98, 0.98], [0.51, 0.98]]},
]


def _load_json(path, fallback):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return json.loads(json.dumps(fallback))


def _save_json(path, data):
    """Persist when the filesystem allows it; otherwise keep settings in memory."""
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except OSError:
        pass


def decode_image(data: str) -> np.ndarray:
    """Accept a raw base64 string or a data: URL and return a BGR image."""
    try:
        if "," in data[:80] and data.strip().startswith("data:"):
            data = data.split(",", 1)[1]
        raw = base64.b64decode(data)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("not an image")
        return img
    except Exception as e:
        raise ValueError(f"Could not read image: {e}")


def point_in_poly(x: float, y: float, poly: np.ndarray) -> bool:
    return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def bbox_overlap_poly(box, poly: np.ndarray) -> float:
    """Fraction of the bounding-box area that lies inside the stall polygon."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    return _poly_overlap_mask(x1, y1, x2, y2, poly)


def _poly_overlap_mask(x1, y1, x2, y2, poly) -> float:
    h = max(1, y2 - y1)
    w = max(1, x2 - x1)
    rect = np.zeros((h, w), np.uint8)
    stall = np.zeros((h, w), np.uint8)
    rx1, ry1 = max(0, x1), max(0, y1)
    sx1, sy1 = rx1 - x1, ry1 - y1
    rw = min(w - sx1, max(0, x2 - rx1))
    rh = min(h - sy1, max(0, y2 - ry1))
    if rw <= 0 or rh <= 0:
        return 0.0
    rect[sy1:sy1 + rh, sx1:sx1 + rw] = 255
    shifted = poly - np.array([x1, y1], dtype=np.float32)
    cv2.fillPoly(stall, [np.round(shifted).astype(np.int32)], 255)
    inter = cv2.countNonZero(cv2.bitwise_and(rect, stall))
    return inter / float(w * h)


@dataclass
class Track:
    tid: int
    cls: str
    conf: float
    bbox: tuple
    first_seen: float
    last_seen: float
    history: list = field(default_factory=list)

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def area(self):
        x1, y1, x2, y2 = self.bbox
        return max(0.0, (x2 - x1) * (y2 - y1))


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, (ax2 - ax1) * (ay2 - ay1)) + max(0.0, (bx2 - bx1) * (by2 - by1)) - inter
    return inter / ua if ua > 0 else 0.0


class Detector:
    def __init__(self):
        self.lock = threading.RLock()
        self.cfg = _load_json(CONFIG_FILE, DEFAULT_CONFIG)
        for k, v in DEFAULT_CONFIG.items():
            self.cfg.setdefault(k, v)
        saved = _load_json(CALIB_FILE, None)
        self.spots = saved["spots"] if isinstance(saved, dict) and saved.get("spots") else DEFAULT_SPOTS
        self.calib_meta = saved.get("meta", {}) if isinstance(saved, dict) else {}

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(MODEL_FILE, opts, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        try:
            self.names = {int(k): str(v) for k, v in ast.literal_eval(meta["names"]).items()}
        except Exception:
            self.names = {i: n for i, n in enumerate(
                "person bicycle car motorcycle airplane bus train truck boat traffic light fire hydrant".split())}

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.tracks = []
        self.next_tid = 1
        self.stall_state = {}
        self.last_frame = None
        self.last_result = None

    # ---------- configuration ----------
    def get_config(self):
        return {
            "thresholds": self.cfg,
            "spots": self.spots,
            "calibration": self.calib_meta,
            "model": os.path.basename(MODEL_FILE),
            "vehicle_classes": sorted(VEHICLES),
            "input_name": self.input_name,
        }

    def update_config(self, changes: dict):
        allowed = set(DEFAULT_CONFIG)
        with self.lock:
            for k, v in changes.items():
                if k in allowed and isinstance(v, (int, float, bool)):
                    self.cfg[k] = v
            _save_json(CONFIG_FILE, self.cfg)
        return self.cfg

    def save_spots(self, spots, meta=None):
        clean = []
        for s in spots:
            pts = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in s["points"][:8]]
            if len(pts) >= 3:
                clean.append({"id": int(s["id"]), "points": pts})
        if len(clean) < 1:
            raise ValueError("need at least one spot polygon")
        with self.lock:
            self.spots = clean
            self.calib_meta = meta or {"method": "manual", "at": time.time()}
            _save_json(CALIB_FILE, {"spots": clean, "meta": self.calib_meta})
            self.stall_state.clear()
            self.tracks.clear()
        return clean

    def reset(self):
        with self.lock:
            self.tracks.clear()
            self.stall_state.clear()
            self.last_frame = None
            self.last_result = None

    # ---------- inference ----------
    def _letterbox(self, img, size):
        h, w = img.shape[:2]
        scale = min(size / w, size / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, np.uint8)
        dx, dy = (size - nw) // 2, (size - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = small
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        return (blob.astype(np.float32) / 255.0), scale, dx, dy

    def detect(self, img):
        h, w = img.shape[:2]
        size = int(self.cfg["imgsz"])
        blob, scale, dx, dy = self._letterbox(img, size)
        out = self.session.run([self.output_name], {self.input_name: blob})[0]
        if out.ndim == 3:
            out = out[0]
        raw = out.T  # (anchors, 4 + classes)
        scores = raw[:, 4:]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(cls_ids)), cls_ids]
        keep = confs >= float(self.cfg["conf"])
        if not np.any(keep):
            return []
        boxes, cls, conf = raw[keep, :4], cls_ids[keep], confs[keep]
        cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (cx - bw / 2 - dx) / scale
        y1 = (cy - bh / 2 - dy) / scale
        x2 = (cx + bw / 2 - dx) / scale
        y2 = (cy + bh / 2 - dy) / scale
        dets = []
        # class-wise NMS
        for cid in np.unique(cls):
            idx = np.where(cls == cid)[0]
            b = [[float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])] for i in idx]
            c = [float(conf[i]) for i in idx]
            picked = cv2.dnn.NMSBoxes(b, c, float(self.cfg["conf"]), float(self.cfg["iou"]))
            if picked is None or len(picked) == 0:
                continue
            for j in np.array(picked).reshape(-1).tolist():
                i = idx[j]
                bx = (max(0.0, x1[i]), max(0.0, y1[i]), min(float(w), x2[i]), min(float(h), y2[i]))
                if (bx[2] - bx[0]) <= 1 or (bx[3] - bx[1]) <= 1:
                    continue
                dets.append({
                    "class": self.names.get(int(cid), str(cid)),
                    "class_id": int(cid),
                    "conf": float(conf[i]),
                    "bbox": [round(float(v), 1) for v in bx],
                })
        dets.sort(key=lambda d: -d["conf"])
        return dets

    # ---------- tracking ----------
    def _update_tracks(self, dets, now):
        with self.lock:
            for tr in self.tracks:
                tr.history = [h for h in tr.history if now - h[0] <= 2.5]
            alive = [t for t in self.tracks if now - t.last_seen <= 0.8]
            self.tracks = alive
            matched = set()
            for d in dets:
                best, best_iou = None, 0.2
                for tr in self.tracks:
                    if tr.tid in matched:
                        continue
                    score = _iou(d["bbox"], tr.bbox)
                    if d["class"] == tr.cls:
                        score += 0.05
                    if score > best_iou:
                        best, best_iou = tr, score
                if best is None:
                    best = Track(self.next_tid, d["class"], d["conf"], tuple(d["bbox"]), now, now)
                    self.next_tid += 1
                    self.tracks.append(best)
                else:
                    best.cls, best.conf, best.bbox, best.last_seen = d["class"], d["conf"], tuple(d["bbox"]), now
                best.history.append((now, best.center[0], best.center[1], best.area))
                matched.add(best.tid)
            return list(self.tracks)

    @staticmethod
    def _motion(track, now, window):
        recent = [h for h in track.history if now - h[0] <= window]
        if len(recent) < 2:
            return 999.0, 999.0
        dt = max(0.05, recent[-1][0] - recent[0][0])
        dx = max(h[1] for h in recent) - min(h[1] for h in recent)
        dy = max(h[2] for h in recent) - min(h[2] for h in recent)
        speed = ((recent[-1][1] - recent[0][1]) ** 2 + (recent[-1][2] - recent[0][2]) ** 2) ** 0.5 / dt
        return speed, (dx ** 2 + dy ** 2) ** 0.5

    # ---------- calibration ----------
    def auto_calibrate(self, img):
        """Use the default two-stall geometry, then refine inner edges with line detection."""
        h, w = img.shape[:2]
        spots = [{"id": s["id"], "points": [list(p) for p in s["points"]]} for s in DEFAULT_SPOTS]
        info = {"method": "default", "lines": []}
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 60, 160)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=int(h * 0.18),
                                    minLineLength=int(h * 0.22), maxLineGap=int(h * 0.06))
            if lines is not None:
                candidates = []
                for l in np.asarray(lines).reshape(-1, 4):
                    x1, y1, x2, y2 = map(float, l)
                    if min(y1, y2) < h * 0.08 or max(y1, y2) > h * 0.97:
                        continue
                    ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
                    dev = abs(90 - ang)
                    if dev > 32:  # want roughly vertical stall dividers
                        continue
                    length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
                    candidates.append((length, x1, y1, x2, y2))
                candidates.sort(reverse=True)
                left = [c for c in candidates if (c[1] + c[3]) / 2 < w * 0.5]
                right = [c for c in candidates if (c[1] + c[3]) / 2 >= w * 0.5]
                if left and right:
                    def edge_x(c, y):
                        _, x1, y1, x2, y2 = c
                        if abs(y2 - y1) < 2:
                            return (x1 + x2) / 2
                        return x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                    ltop = min(1.0, max(0.30, edge_x(left[0], h * 0.18) / w))
                    lbot = min(1.0, max(0.30, edge_x(left[0], h * 0.92) / w))
                    rtop = min(1.0, max(0.50, edge_x(right[0], h * 0.18) / w))
                    rbot = min(1.0, max(0.50, edge_x(right[0], h * 0.92) / w))
                    if 0.32 < ltop < 0.49 and 0.32 < lbot < 0.49 and 0.51 < rtop < 0.68 and 0.51 < rbot < 0.68:
                        spots[0]["points"][1] = [round(ltop, 4), 0.16]
                        spots[0]["points"][2] = [round(lbot, 4), 0.98]
                        spots[1]["points"][0] = [round(rtop, 4), 0.16]
                        spots[1]["points"][3] = [round(rbot, 4), 0.98]
                        info = {"method": "hough",
                                "lines": [[round(c[1]), round(c[2]), round(c[3]), round(c[4])]
                                          for c in (left[0], right[0])]}
        except Exception as e:
            info = {"method": "default", "error": str(e)}
        self.save_spots(spots, {"method": info["method"], "at": time.time()})
        return {"spots": self.spots, "calibration": info}

    # ---------- main decision ----------
    def observe(self, img, still=False, apply=False):
        t0 = time.time()
        h, w = img.shape[:2]
        now = time.time()
        dets = self.detect(img)
        tracks = self._update_tracks(dets, now)
        results = {}
        with self.lock:
            for s in self.spots:
                sid = int(s["id"])
                poly = np.array([[float(p[0]) * w, float(p[1]) * h] for p in s["points"]], np.float32)
                vehicles, objects = [], []
                for tr in tracks:
                    if now - tr.last_seen > 0.5:
                        continue
                    cx, cy = tr.center
                    if not point_in_poly(cx, cy, poly):
                        continue
                    overlap = bbox_overlap_poly(tr.bbox, poly)
                    if overlap < float(self.cfg["min_overlap"]):
                        continue
                    if tr.area < float(self.cfg["min_area"]) * w * h:
                        continue
                    item = {"track": tr.tid, "class": tr.cls, "conf": round(tr.conf, 2),
                            "overlap": round(overlap, 2)}
                    if tr.cls in VEHICLES:
                        speed, drift = self._motion(tr, now, float(self.cfg["window_s"]))
                        stable = (now - tr.first_seen >= float(self.cfg["enter_s"])
                                  and speed <= float(self.cfg["max_speed"]) * w
                                  and drift <= float(self.cfg["max_drift"]) * w)
                        item.update(speed=round(speed, 1), drift=round(drift, 1), stable=bool(stable))
                        if stable or still:
                            vehicles.append(item)
                    elif tr.cls not in IGNORED:
                        speed, drift = self._motion(tr, now, float(self.cfg["window_s"]))
                        stable = (now - tr.first_seen >= float(self.cfg["object_s"])
                                  and drift <= float(self.cfg["max_drift"]) * w)
                        item.update(speed=round(speed, 1), drift=round(drift, 1), stable=bool(stable))
                        if stable or still:
                            objects.append(item)

                raw = "car" if vehicles else ("object" if objects else "empty")
                reason = ("vehicle %s #%d conf %.2f overlap %.0f%%" %
                          (vehicles[0]["class"], vehicles[0]["track"], vehicles[0]["conf"],
                           vehicles[0]["overlap"] * 100)) if vehicles else (
                          "object #%d" % objects[0]["track"] if objects else "no vehicle in stall")
                if still:
                    state, changed = raw, False
                    st = self.stall_state.setdefault(sid, {"state": raw, "candidate": raw, "since": now})
                    st["state"] = raw
                else:
                    st = self.stall_state.setdefault(sid, {"state": "empty", "candidate": "empty", "since": now})
                    if raw != st["candidate"]:
                        st["candidate"], st["since"] = raw, now
                    need = float(self.cfg["exit_s"] if raw == "empty" else self.cfg["confirm_s"])
                    changed = False
                    if st["state"] != raw and now - st["since"] >= need:
                        st["state"], changed = raw, True
                    state = st["state"]
                results[str(sid)] = {"state": state, "changed": changed, "raw": raw,
                                      "reason": reason, "vehicles": vehicles, "objects": objects,
                                      "points": s["points"]}

        self.last_frame = img.copy()
        self.last_result = results
        track_info = []
        for tr in tracks:
            speed, drift = self._motion(tr, now, float(self.cfg["window_s"]))
            track_info.append({"id": tr.tid, "class": tr.cls, "age": round(now - tr.first_seen, 2),
                               "speed": round(speed, 1), "drift": round(drift, 1),
                               "bbox": [round(float(v), 1) for v in tr.bbox]})
        return {
            "width": w, "height": h, "still": still,
            "ms": round((time.time() - t0) * 1000, 1),
            "detections": dets,
            "spots": results,
            "tracks": track_info,
            "apply": apply,
        }


detector = Detector()
