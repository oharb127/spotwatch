import asyncio, base64, json, os, secrets, time
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from detector import detector, decode_image

# ---- settings (override with environment variables on the cloud) ----
NTFY = os.getenv("NTFY", "https://ntfy.sh")
PATROL_TOPIC = os.getenv("PATROL_TOPIC", "spotwatch-patrol-CHANGE-ME-4821")
GRACE_S = int(os.getenv("GRACE_S", "120"))  # free seconds to pay after a car is confirmed
WARN_S = int(os.getenv("WARN_S", "300"))    # warn the driver this many seconds before time is up
# --------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ZONES_FILE = os.path.join(HERE, "zones.json")
zones = json.load(open(ZONES_FILE)) if os.path.exists(ZONES_FILE) else []
spots = {}

def spot(sid):
    return spots.setdefault(sid, dict(id=sid, state="empty", since=time.time(), paid_until=0,
                                      grace_until=0, session="", warned=False, alerted=False))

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
    task = asyncio.create_task(watcher())
    yield
    task.cancel()

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class StateIn(BaseModel):
    state: str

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
            "grace_s": GRACE_S, "warn_s": WARN_S}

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
    s.update(state=b.state, since=now, paid_until=0, grace_until=0, session="", warned=False, alerted=False)
    if b.state == "car":
        s.update(session=secrets.token_hex(4), grace_until=now + GRACE_S)
    elif b.state == "object":
        await push(PATROL_TOPIC, f"Object in spot {sid}",
                   "Something that is not a car is blocking this spot.", "high", "warning")
    return view(s)

@app.post("/api/pay")
def pay(b: PayIn):
    # MOCK payment. Replace with Stripe Checkout / a real gateway before real use.
    s = spot(b.spot)
    if s["state"] != "car":
        raise HTTPException(409, "No car detected in this spot")
    if not 1 <= b.minutes <= 240:
        raise HTTPException(400, "minutes must be 1-240")
    s.update(paid_until=max(s["paid_until"], time.time()) + b.minutes * 60, warned=False, alerted=False)
    return view(s)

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
        for sid, d in result["spots"].items():
            if d["changed"]:
                await set_state(int(sid), StateIn(state=d["state"]))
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
