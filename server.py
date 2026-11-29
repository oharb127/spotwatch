import asyncio, base64, json, os, secrets, time
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from detector import detector, decode_image
import anpr
import store

# ---- settings (override with environment variables on the cloud) ----
NTFY = os.getenv("NTFY", "https://ntfy.sh")
PATROL_TOPIC = os.getenv("PATROL_TOPIC", "spotwatch-patrol-CHANGE-ME-4821")
GRACE_S = int(os.getenv("GRACE_S", "120"))  # free seconds to pay after a car is confirmed
WARN_S = int(os.getenv("WARN_S", "300"))    # warn the driver this many seconds before time is up
DEVICE_TOKEN = os.getenv("DEVICE_TOKEN", "")  # required for the built-in camera agent
PLATE_MIN_CONF = anpr.MIN_CONF              # plates below this need employee confirmation
# --------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ZONES_FILE = os.path.join(HERE, "zones.json")
zones = json.load(open(ZONES_FILE)) if os.path.exists(ZONES_FILE) else []
spots = {}
device_status = {"device": "", "last_frame": 0.0, "frames": 0, "last_ms": 0,
                 "last_states": {}, "last_error": ""}

def spot(sid):
    return spots.setdefault(sid, dict(id=sid, state="empty", since=time.time(), paid_until=0,
                                      grace_until=0, session="", warned=False, alerted=False,
                                      plate="", plate_confidence=0.0, plate_review=False))

def topic(s):
    return f"spotwatch-{s['id']}-{s['session']}"

def view(s):
    deadline = s["paid_until"] or s["grace_until"]
    left = int(deadline - time.time()) if s["state"] == "car" else 0
    return {**s, "left": left, "paid": bool(s["paid_until"]), "topic": topic(s)}

async def push(tp, title, msg, prio="default", tags="parking"):
    try:
        async with httpx.AsyncClient(timeout=5) as c:
            await c.post(f"{NTFY}/{tp}", content=msg.encode(),
                         headers={"Title": title, "Priority": prio, "Tags": tags})
    except Exception as e:
        print("ntfy failed:", e)

async def watcher():
    while True:
        now = time.time()
        for s in list(spots.values()):
            if s["state"] != "car":
                continue
            left = (s["paid_until"] or s["grace_until"]) - now
            if s["paid_until"] and 0 < left <= WARN_S and not s["warned"]:
                s["warned"] = True
                await push(topic(s), "Parking almost over",
                           f"Spot {s['id']}: about {int(left // 60) + 1} min left. Open the pay page to add time.",
                           "high", "alarm_clock")
            if left <= 0 and not s["alerted"]:
                s["alerted"] = True
                kind = "EXPIRED" if s["paid_until"] else "UNPAID"
                await push(PATROL_TOPIC, f"Spot {s['id']} {kind}",
                           f"Car in spot {s['id']} has not paid / time ran out.", "urgent", "rotating_light")
        await asyncio.sleep(2)

@asynccontextmanager
async def lifespan(app):
    store.init()
    store.close_all_active("interrupted")
    task = asyncio.create_task(watcher())
    yield
    task.cancel()

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class StateIn(BaseModel):
    state: str
    source: str = "api"

class PlateIn(BaseModel):
    device_id: str = "camera"
    spot: int | None = None
    session: str = ""
    plate: str = ""
    confidence: float = 0
    vehicle: str = ""

class ConfirmIn(BaseModel):
    plate: str

class DeviceStatesIn(BaseModel):
    device_id: str = "camera"
    spots: list[dict]

class PayIn(BaseModel):
    spot: int
    minutes: int

class FrameIn(BaseModel):
    image: str
    still: bool = False
    apply: bool = False

class UrlIn(BaseModel):
    url: str

class SpotsIn(BaseModel):
    spots: list[dict]

class SimIn(BaseModel):
    spots: list[dict] | None = None

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/api/config")
def config():
    return {"patrol_topic": PATROL_TOPIC, "ntfy": NTFY,
            "grace_s": GRACE_S, "warn_s": WARN_S,
            "plate_min_conf": PLATE_MIN_CONF, "device_auth": bool(DEVICE_TOKEN)}

# ---- original zone/payment API (kept for compatibility) ----
@app.get("/api/zones")
def get_zones():
    return zones

@app.put("/api/zones")
def put_zones(z: list[dict]):
    global zones
    zones = z
    try:
        with open(ZONES_FILE, "w", encoding="utf-8") as f:
            json.dump(z, f)
    except OSError:
        pass  # read-only filesystem on some cloud hosts: keep it in memory
    return {"ok": True}

@app.get("/api/spots")
def get_spots():
    for s in detector.spots:
        spot(int(s["id"]))
    return [view(s) for s in sorted(spots.values(), key=lambda s: s["id"])]

@app.get("/api/spots/{sid}")
def get_spot(sid: int):
    return view(spot(sid))

@app.post("/api/sim/sync")
async def sim_sync(b: SimIn):
    """Push simulator occupancy into the app (UI-flow test, no AI involved)."""
    items = b.spots if b.spots is not None else [
        {"id": 1, "state": "car"}, {"id": 2, "state": "car"}]
    out = []
    for item in items:
        sid = int(item.get("id", 1))
        state = item.get("state", "empty")
        if state not in ("empty", "car", "object"):
            raise HTTPException(400, "bad state")
        out.append(await set_state(sid, StateIn(state=state)))
    return out

@app.post("/api/spots/{sid}/state")
async def set_state(sid: int, b: StateIn):
    if b.state not in ("empty", "car", "object"):
        raise HTTPException(400, "bad state")
    s = spot(sid)
    if b.state == s["state"]:
        return view(s)
    now = time.time()
    if s["state"] == "car" and s["session"]:
        store.close_session(s["session"], "completed", now)
        store.add_event("vehicle_left", spot=sid, session=s["session"], state="empty")
    s.update(state=b.state, since=now, paid_until=0, grace_until=0, session="", warned=False,
             alerted=False, plate="", plate_confidence=0.0, plate_review=False)
    if b.state == "car":
        s.update(session=secrets.token_hex(4), grace_until=now + GRACE_S)
        store.open_session(s["session"], sid, now)
        store.add_event("vehicle_arrived", spot=sid, session=s["session"],
                        state="car", detail=b.source)
    elif b.state == "object":
        store.add_event("object_detected", spot=sid, state="object", detail=b.source)
        await push(PATROL_TOPIC, f"Object in spot {sid}",
                   "Something that is not a car is blocking this spot.", "high", "warning")
    return view(s)

async def apply_vision(result, source="camera"):
    """Make the board match what the detector sees, even if it drifted earlier."""
    for sid, d in result["spots"].items():
        sid = int(sid)
        if d["state"] != spot(sid)["state"]:
            await set_state(sid, StateIn(state=d["state"], source=source))

@app.post("/api/pay")
def pay(b: PayIn):
    # MOCK payment. Replace with a real gateway + receipt before production use.
    s = spot(b.spot)
    if s["state"] != "car":
        raise HTTPException(409, "No car detected in this spot")
    if not 1 <= b.minutes <= 240:
        raise HTTPException(400, "minutes must be 1-240")
    s.update(paid_until=max(s["paid_until"], time.time()) + b.minutes * 60, warned=False, alerted=False)
    receipt = store.payment(s["session"], b.spot, s.get("plate", ""), b.minutes)
    store.add_event("payment", spot=b.spot, session=s["session"], plate=s.get("plate", ""),
                    detail=f"+{b.minutes} min", data=receipt)
    v = view(s)
    v["ticket"] = receipt["ticket"]
    return v

# ---- vision / camera API ----
def _image(data: str):
    try:
        return decode_image(data)
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.get("/api/vision/config")
def vision_config():
    return detector.get_config()

@app.put("/api/vision/config")
def put_vision_config(c: dict):
    return {"thresholds": detector.update_config(c)}

@app.put("/api/vision/spots")
def put_vision_spots(b: SpotsIn):
    return {"spots": detector.save_spots(b.spots)}

@app.post("/api/vision/reset")
def reset_vision():
    detector.reset()
    return {"ok": True}

@app.post("/api/vision/auto")
async def auto_calibrate(b: FrameIn):
    img = await asyncio.to_thread(_image, b.image)
    result = await asyncio.to_thread(detector.auto_calibrate, img)
    result["spots"] = detector.spots
    return result

@app.post("/api/vision/observe")
async def observe(b: FrameIn):
    img = await asyncio.to_thread(_image, b.image)
    result = await asyncio.to_thread(detector.observe, img, b.still, b.apply)
    if b.apply:
        await apply_vision(result, "camera")
    return result

@app.post("/api/vision/observe_url")
async def observe_url(b: UrlIn):
    if not b.url.lower().startswith(("http://", "https://")):
        raise HTTPException(400, "url must start with http:// or https://")
    try:
        async with httpx.AsyncClient(timeout=10, follow_redirects=True) as c:
            r = await c.get(b.url)
            r.raise_for_status()
            if len(r.content) > 8_000_000:
                raise HTTPException(400, "image is too large (max 8 MB)")
            img = decode_image(base64.b64encode(r.content).decode())
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not fetch image: {e}")
    result = await asyncio.to_thread(detector.observe, img, True, False)
    ctype = r.headers.get("content-type", "image/jpeg").split(";")[0]
    if not ctype.startswith("image/"):
        ctype = "image/jpeg"
    result["image"] = f"data:{ctype};base64," + base64.b64encode(r.content).decode()
    return result

# ---- built-in camera device ----
def _check_device_token(token: str | None):
    if not DEVICE_TOKEN or not token or not secrets.compare_digest(token, DEVICE_TOKEN):
        raise HTTPException(401, "invalid device token")

@app.post("/api/device/frame")
async def device_frame(
    image: UploadFile = File(...),
    device_id: str = Form("camera"),
    still: bool = Form(False),
    x_device_token: str | None = Header(None, alias="X-Device-Token"),
):
    """A built-in camera uploads one frame; the cloud runs YOLO and updates the spots."""
    _check_device_token(x_device_token)
    raw = await image.read()
    if len(raw) > 8_000_000:
        raise HTTPException(400, "image too large (max 8 MB)")
    try:
        img = await asyncio.to_thread(_image, base64.b64encode(raw).decode())
        result = await asyncio.to_thread(detector.observe, img, still, False)
    except HTTPException:
        raise
    except Exception as e:
        device_status["last_error"] = str(e)
        raise HTTPException(400, f"Frame failed: {e}")
    await apply_vision(result, "device")
    device_status.update(device=device_id, last_frame=time.time(),
                         frames=device_status["frames"] + 1,
                         last_ms=result["ms"], last_error="",
                         last_states={k: v["state"] for k, v in result["spots"].items()})
    return {
        "ok": True, "device": device_id, "ms": result["ms"],
        "server_time": time.time(),
        "spots": {k: {"state": v["state"], "changed": v["changed"], "reason": v["reason"]}
                  for k, v in result["spots"].items()},
    }

@app.get("/api/device/status")
def get_device_status():
    age = None if not device_status["last_frame"] else round(time.time() - device_status["last_frame"], 1)
    return {**device_status, "online": age is not None and age <= 12, "age_s": age}

@app.post("/api/device/state")
async def device_state(b: DeviceStatesIn, x_device_token: str | None = Header(None, alias="X-Device-Token")):
    """For an edge device that runs its own detector: send only occupancy states."""
    _check_device_token(x_device_token)
    out = []
    for item in b.spots:
        sid = int(item.get("id", 1))
        state = item.get("state")
        if state not in ("empty", "car", "object"):
            raise HTTPException(400, "bad state")
        out.append(await set_state(sid, StateIn(state=state, source="device-state")))
    device_status.update(device=b.device_id, last_frame=time.time(),
                         frames=device_status["frames"] + 1, last_error="",
                         last_states={str(int(x.get("id", 1))): x.get("state") for x in b.spots})
    return out

@app.post("/api/device/plate")
def device_plate(b: PlateIn, x_device_token: str | None = Header(None, alias="X-Device-Token")):
    """ANPR result from any engine. Occupancy still comes from the camera frames."""
    _check_device_token(x_device_token)
    plate = anpr.normalize_plate(b.plate)
    sess = b.session
    sid = b.spot
    if not sess and sid:
        sess = store.active_session(int(sid))
    if not sess:
        raise HTTPException(409, "No active parking session for that spot")
    s = next((x for x in spots.values() if x["session"] == sess), None)
    if s is None:
        raise HTTPException(404, "Session not found on the live board")
    status = anpr.decision(b.confidence, plate)
    conf = float(b.confidence or 0)
    if status == "accepted":
        store.attach_plate(sess, plate, conf)
        store.set_review(sess, False)
        s.update(plate=plate, plate_confidence=conf, plate_review=False)
    elif status == "review":
        store.set_review(sess, True)
        s.update(plate=plate, plate_confidence=conf, plate_review=True)
    store.add_event("plate_" + status, device=b.device_id, spot=s["id"], session=sess,
                    plate=plate, plate_confidence=conf, vehicle=b.vehicle)
    return {"ok": True, "status": status, "spot": s["id"], "session": sess,
            "plate": plate, "confidence": conf, "needs_review": status == "review"}

@app.post("/api/spots/{sid}/plate")
def confirm_plate(sid: int, b: ConfirmIn):
    """Employee corrects or confirms a plate the ANPR engine was unsure about."""
    s = spot(sid)
    if s["state"] != "car" or not s["session"]:
        raise HTTPException(409, "No active car in this spot")
    plate = anpr.normalize_plate(b.plate)
    if not plate:
        raise HTTPException(400, "plate is required")
    store.attach_plate(s["session"], plate, 1.0)
    store.set_review(s["session"], False)
    s.update(plate=plate, plate_confidence=1.0, plate_review=False)
    store.add_event("plate_confirmed", spot=sid, session=s["session"], plate=plate,
                    plate_confidence=1.0, detail="employee")
    return view(s)

@app.get("/api/activity")
def activity():
    return {"events": store.recent(10), "counts": store.counts(), "db": store.mode()}

def page(name):
    return FileResponse(os.path.join(HERE, "static", name + ".html"))

@app.get("/")
def home(): return page("patrol")
@app.get("/camera")
def camera(): return page("camera")
@app.get("/test")
def test(): return page("test")
@app.get("/sim")
def sim():
    """Serve the supplied 3D simulator as a UI-flow test (no AI detection)."""
    html = open(os.path.join(HERE, "street_sim_3d_download.html"), encoding="utf-8").read()
    hook = """
<script>
(function(){
  const box=document.getElementById('showBox');
  if(box){box.checked=false;box.parentElement.style.display='none';}
  window.__truth=()=>zones.map(z=>({n:z.n,occ:z.occ,inside:z.inside,dwell:+z.dwell.toFixed(1)}));
  const btn=document.createElement('button');
  btn.textContent='Sync A/B to SpotWatch';
  btn.style.cssText='background:#2563eb;color:#fff;border:0;border-radius:8px;padding:9px 14px;font-weight:700;cursor:pointer';
  btn.onclick=async()=>{
    for(const [i,z] of zones.slice(0,2).entries()){
      await fetch('/api/spots/'+(i+1)+'/state',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({state:z.occ?'car':'empty'})});
    }
    btn.textContent='Synced ✓';setTimeout(()=>btn.textContent='Sync A/B to SpotWatch',1500);
  };
  const note=document.createElement('div');
  note.textContent='UI test only — the 3D cars cannot be detected by the AI. Sync pushes A→P1 and B→P2.';
  note.style.cssText='font:12px system-ui;color:#666;margin-top:8px';
  document.querySelector('.row').append(btn);
  btn.after(note);
})();
</script>
"""
    return HTMLResponse(html.replace("</body>", hook + "\n</body>"))

@app.get("/pay")
def pay_page(): return page("pay")

app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")
