# SpotWatch

A ticket parking machine to detect parked cars.

One Python program (FastAPI) with a clean, mobile-first UI. It watches two fixed
parking spaces (P1, P2) and reports **empty / car / object**. Runs locally or as a
single free web service on Render.

## Test in one go

Open **`/test`** — the Test Centre. Step 1 simulates cars in both spaces (no camera
needed), step 2 links to the real camera detector, step 3 shows the live result and
links to the pay page. Everything is on one page.

## Publish to the cloud (Render, free)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/oharb127/spotwatch)

1. This folder is already a Git repository with one commit. If you start from a
   fresh copy, run:
   ```
   git init -b main
   git add .
   git commit -m "SpotWatch cloud-ready"
   ```
2. Create a **public GitHub repository** named `spotwatch` (empty, no README), then:
   ```
   git remote add origin https://github.com/<your-username>/spotwatch.git
   git push -u origin main
   ```
   With GitHub CLI installed, this is one command instead:
   ```
   gh repo create spotwatch --public --source=. --remote=origin --push
   ```
3. On Render: **Dashboard → New → Blueprint** → connect that repository → **Apply**.
   Render reads `render.yaml`, installs `requirements.txt`, and starts
   `uvicorn server:app --host 0.0.0.0 --port $PORT`.
4. You get a public HTTPS URL like `https://spotwatch.onrender.com`.
   Open `https://spotwatch.onrender.com/test` and run the three steps.

`key.pem` / `cert.pem` are only for local HTTPS and are **not** committed or used on
Render — the platform provides HTTPS. Settings come from environment variables in
`render.yaml` (`PATROL_TOPIC`, `NTFY`, `GRACE_S`, `WARN_S`, `DEVICE_TOKEN`,
`PLATE_MIN_CONF`); change them in the Render dashboard without touching code.

Free Render services sleep when idle; the first request after a while takes a few
seconds while the 13 MB model loads.

## Run locally

- Double-click **`run.bat`** → http://localhost:8000
- For the phone camera: double-click **`run_https.bat`** → open
  **https://192.168.1.2:8443** on the phone (accept the self-signed certificate).
  Browsers only allow camera access over HTTPS, even on a local network.
  If the phone cannot connect, allow port 8443 through Windows Firewall (Administrator):
  ```
  netsh advfirewall firewall add rule name="SpotWatch 8443" dir=in action=allow protocol=TCP localport=8443
  ```

Pages: `/test` Test Centre · `/` Patrol board · `/pay?spot=1` Driver ·
`/camera` Detector · `/sim` 3D simulator.

## Built-in camera (device agent)

The camera lives in the machine. A small agent runs on the machine's mini PC,
captures frames and uploads them over HTTPS. The cloud runs YOLO and updates the
patrol/pay pages. Only short JPEG frames are sent — no continuous video is stored.

1. In Render → **Environment**, set `DEVICE_TOKEN` to a long random secret
   (`render.yaml` declares it as `sync: false`). The server refuses device frames
   without it.
2. On the machine, create `device_config.json` next to `device_agent.py` (it is
   git-ignored):
   ```json
   {
     "url": "https://spotwatch.onrender.com",
     "token": "YOUR_DEVICE_TOKEN",
     "device_id": "parking-machine-1",
     "camera": "0",
     "fps": 4,
     "width": 1280,
     "height": 720
   }
   ```
   `camera` can be a USB index (`0`), a video file, or an RTSP URL.
3. Install dependencies once: `pip install -r requirements.txt`
4. Run the agent:
   ```
   python device_agent.py                        # USB camera 0
   python device_agent.py --camera rtsp://user:pass@ip/stream
   python device_agent.py --image test_parked.png --once --still
   ```
5. The patrol board and Test Centre show **Camera online** while frames arrive;
   `/api/device/status` reports the last frame age and detected states.

Frames can also be sent manually:
```
curl -X POST https://spotwatch.onrender.com/api/device/frame \
  -H "X-Device-Token: YOUR_DEVICE_TOKEN" \
  -F device_id=parking-machine-1 -F image=@frame.jpg
```

### Use your phone as the camera (no camera purchase)

Any old phone can be the built-in camera. On Android, install a free IP-camera app
such as **IP Webcam**, start the server, and note the LAN address it shows, for
example `http://192.168.1.50:8080`. The snapshot URL is usually that address plus
`/shot.jpg`. On iPhone, use an app that exposes an MJPEG/RTSP or snapshot URL.

1. Put the phone where the built-in camera would point and keep it charging.
2. Connect the phone and the machine to the same Wi-Fi/LAN.
3. On the machine, either add `"snapshot"` to `device_config.json`:
   ```json
   "snapshot": "http://192.168.1.50:8080/shot.jpg"
   ```
   or pass it directly:
   ```
   python device_agent.py --snapshot http://192.168.1.50:8080/shot.jpg --fps 3
   ```
4. The phone does **not** need HTTPS or a public URL — only the machine talks to
   it locally, and the machine sends frames to SpotWatch over HTTPS.

If the app gives an RTSP URL instead, use `--camera rtsp://...` rather than
`--snapshot`. Both paths end in the same YOLO occupancy check.

If the machine later runs its own detector, it can skip frames and send only
occupancy events to `POST /api/device/state` with the same token:
```
curl -X POST https://spotwatch.onrender.com/api/device/state \
  -H "X-Device-Token: YOUR_DEVICE_TOKEN" -H "Content-Type: application/json" \
  -d '{"device_id":"parking-machine-1","spots":[{"id":1,"state":"car"},{"id":2,"state":"empty"}]}'
```

## Plates and tickets — both issue modes

Occupancy comes from the camera. Plate text is **pluggable**: any ANPR engine can
post a result, so you can test Plate Recognizer Stream later without changing the
app. High-confidence plates are accepted automatically; low-confidence plates go
to the patrol board for employee confirmation.

```
curl -X POST https://spotwatch.onrender.com/api/device/plate \
  -H "X-Device-Token: YOUR_DEVICE_TOKEN" -H "Content-Type: application/json" \
  -d '{"spot":1,"plate":"ABC123","confidence":0.93,"vehicle":"sedan"}'
```

A spot must already have a car before a plate can be attached. `PLATE_MIN_CONF`
(default `0.80`) controls the automatic/confirm split. Employees can correct a
plate directly on the patrol card. Every arrival, plate result, payment and exit
is written to `spotwatch.db` (SQLite) and can be read from `/api/activity`.

**Cloud note:** Render's free instance has an ephemeral disk, so SQLite records
there survive restarts of the process but not a new deployment. Keep the machine
as the long-term record store, or move to managed Postgres before going live.

## About the 3D simulator

The supplied `street_sim_3d_download.html` has blocky 3D cars and a "Car passes by"
button. **YOLOv8 cannot recognise those shapes** (zero detections even at very low
confidence), so the simulator is **not** a vision test. Its detector boxes are hidden;
**Sync A/B to SpotWatch** pushes its own occupancy (A→P1, B→P2) into the app so you
can test the board, payment flow, grace period and alerts without a camera.

Real vision testing: `/camera` with the phone camera, an uploaded photo, or an image
URL. Synthetic checks: `test_scenarios.py`, `test_tracker.py`.

## How the detector avoids false alarms

- Only `car`, `truck`, `bus`, `motorcycle` count; people and bicycles are ignored.
- A vehicle must be inside the stall polygon with enough bbox overlap.
- It must stay nearly still for `enter_s` seconds (default 1.6 s) — a passing car is
  rejected by `max_speed` / `max_drift`.
- `confirm_s` (0.4 s) is a short debounce after the tracker confirms it.
- After a vehicle disappears, the spot clears only after `exit_s` (3 s), so brief
  occlusions do not flip the state.
- Calibration: default trapezoids refined by Hough lines; corners can be dragged once
  in **Fine-tune corners** and saved to `calibration.json` (in-memory fallback on
  read-only cloud filesystems).
- All thresholds are editable under **Tuning** on `/camera`.

Inference is local in the service (`models/yolov8n.onnx`, ~13 MB) via `onnxruntime` +
OpenCV — no third-party vision API is used.

## Next steps after the first published test

1. **Durable cloud records** — move `spotwatch.db` to managed Postgres so tickets
   survive cloud redeploys (the live board state is still in memory).
2. **Real payments** — replace the mock `/api/pay` with a gateway + receipts.
3. **Login/auth** — separate driver, patrol and admin roles before the URL is public.
4. **QR code at the machine** — print a code linking to `/pay?spot=1`.
5. **Enforcement/towing workflow** — logs, evidence images, appeal path.
6. **Real-street tuning** — calibrate on the actual camera angle/lighting before
   trusting detections for enforcement.

The public URL is for testing only: there is no auth and payments are simulated.
