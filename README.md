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
`render.yaml` (`PATROL_TOPIC`, `NTFY`, `GRACE_S`, `WARN_S`); change them in the
Render dashboard without touching code.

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

1. **Make state persistent** — SQLite/Postgres for spots, sessions and payments
   (today everything is in memory and resets on restart).
2. **Real payments** — replace the mock `/api/pay` with a gateway + receipts.
3. **Login/auth** — separate driver, patrol and admin roles before the URL is public.
4. **QR code at the machine** — print a code linking to `/pay?spot=1`.
5. **Enforcement/towing workflow** — logs, evidence images, appeal path.
6. **Real-street tuning** — calibrate on the actual camera angle/lighting before
   trusting detections for enforcement.

The public URL is for testing only: there is no auth and payments are simulated.
