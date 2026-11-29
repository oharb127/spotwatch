"""SpotWatch built-in camera agent.

Runs on the machine that has the camera. It captures frames, uploads them to the
SpotWatch cloud service, and the service runs YOLO and updates P1/P2. The website
then reads /api/spots as usual.

Examples
--------
  python device_agent.py                       # camera index 0, 4 fps
  python device_agent.py --camera rtsp://...   # IP camera stream
  python device_agent.py --snapshot http://192.168.1.50:8080/shot.jpg   # phone camera
  python device_agent.py --image test_parked.png --once --still
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import cv2
import httpx
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG_FILE = HERE / "device_config.json"

DEFAULTS = {
    "url": "https://spotwatch.onrender.com",
    "token": "",
    "device_id": socket.gethostname(),
    "camera": "0",
    "fps": 4,
    "width": 1280,
    "height": 720,
    "image": "",
    "snapshot": "",
    "verify_ssl": True,
    "timeout": 30,
}


def load_config(argv=None) -> dict:
    p = argparse.ArgumentParser(description="SpotWatch built-in camera agent")
    p.add_argument("--url", help="SpotWatch base URL")
    p.add_argument("--token", help="device token (or DEVICE_TOKEN env)")
    p.add_argument("--device", help="device id shown in the dashboard")
    p.add_argument("--camera", help="camera index, video file, or RTSP URL")
    p.add_argument("--fps", type=float, help="frames per second to upload (default 4)")
    p.add_argument("--width", type=int, help="requested capture width")
    p.add_argument("--height", type=int, help="requested capture height")
    p.add_argument("--image", help="use a still image instead of a camera (testing)")
    p.add_argument("--snapshot", help="JPEG snapshot URL from a phone/IP camera app")
    p.add_argument("--once", action="store_true", help="send one frame and exit")
    p.add_argument("--still", action="store_true", help="test mode: skip motion debounce")
    p.add_argument("--insecure", action="store_true", help="skip TLS verification (testing only)")
    a = p.parse_args(argv)

    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        try:
            cfg.update({k: v for k, v in json.loads(CONFIG_FILE.read_text(encoding="utf-8")).items()
                        if k in DEFAULTS})
        except Exception as e:
            print(f"Warning: could not read {CONFIG_FILE.name}: {e}")

    cfg["token"] = os.getenv("DEVICE_TOKEN", cfg["token"])
    cfg["url"] = os.getenv("SPOTWATCH_URL", cfg["url"])
    for key, val in (("url", a.url), ("token", a.token), ("device_id", a.device),
                     ("camera", a.camera), ("fps", a.fps), ("width", a.width),
                     ("height", a.height), ("image", a.image), ("snapshot", a.snapshot)):
        if val is not None:
            cfg[key] = val
    if a.insecure:
        cfg["verify_ssl"] = False

    if not cfg["token"]:
        p.error("missing device token: pass --token, set DEVICE_TOKEN, or create device_config.json")
    return cfg, a


def open_camera(cfg: dict):
    if cfg["image"] or cfg["snapshot"]:
        return None
    cam = str(cfg["camera"])
    cap = cv2.VideoCapture(int(cam) if cam.isdigit() else cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["height"]))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {cfg['camera']!r}")
    return cap


def read_frame(cap, cfg: dict, client=None):
    if cfg["snapshot"]:
        if client is None:
            raise RuntimeError("snapshot mode needs an HTTP client")
        r = client.get(cfg["snapshot"], timeout=min(10, float(cfg["timeout"])))
        r.raise_for_status()
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"snapshot URL did not return an image: {cfg['snapshot']}")
        return img
    if cap is None:
        img = cv2.imread(cfg["image"])
        if img is None:
            raise RuntimeError(f"cannot read image {cfg['image']!r}")
        return img
    ok, img = cap.read()
    if not ok or img is None:
        raise RuntimeError("camera did not return a frame")
    return img


def upload(client: httpx.Client, cfg: dict, img, still: bool) -> dict:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        raise RuntimeError("could not encode frame as JPEG")
    r = client.post(
        cfg["url"].rstrip("/") + "/api/device/frame",
        headers={"X-Device-Token": str(cfg["token"])},
        data={"device_id": cfg["device_id"], "still": str(still).lower()},
        files={"image": ("frame.jpg", buf.tobytes(), "image/jpeg")},
        timeout=cfg["timeout"],
    )
    if r.status_code == 401:
        raise SystemExit("Device token rejected. Check DEVICE_TOKEN on the server and on this machine.")
    r.raise_for_status()
    return r.json()


def main(argv=None):
    cfg, args = load_config(argv)
    cap = open_camera(cfg)
    client = httpx.Client(verify=bool(cfg["verify_ssl"]))
    interval = 1.0 / max(0.1, float(cfg["fps"]))
    source = cfg["snapshot"] or cfg["image"] or f"camera {cfg['camera']}"

    print(f"SpotWatch device '{cfg['device_id']}' -> {cfg['url']}")
    print(f"Source: {source} | {cfg['fps']} fps | token configured: yes")
    print("Press Ctrl+C to stop.\n")

    backoff = 2.0
    try:
        while True:
            started = time.time()
            try:
                result = upload(client, cfg, read_frame(cap, cfg, client), bool(args.still))
                states = " ".join(f"P{k}={v['state']}" for k, v in result["spots"].items())
                changed = [f"P{k}={v['state']}" for k, v in result["spots"].items() if v["changed"]]
                print(f"[{time.strftime('%H:%M:%S')}] {states} | {result['ms']} ms"
                      + (f" | CHANGED {', '.join(changed)}" if changed else ""))
                if changed:
                    sys.stdout.flush()
                backoff = 2.0
            except KeyboardInterrupt:
                raise
            except SystemExit:
                raise
            except Exception as e:
                print(f"[{time.strftime('%H:%M:%S')}] error: {e} — retrying in {backoff:.0f}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 15)

            if args.once:
                break
            wait = interval - (time.time() - started)
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        client.close()
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    main()
