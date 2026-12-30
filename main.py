"""
LUNA v2 - context-aware AI security + care camera (single file, detection runs offline)

Accuracy upgrades over v1:
  * Smart-pose falls   : needs a clearly visible torso (shoulders + hips). Close-ups / cropped bodies
                         show "NO FULL BODY" and never raise a fall. Torso-angle hysteresis + 1s confirmation.
  * Real "held" check  : weapon must be near the person's WRIST (pose keypoints), not just overlapping a box.
  * Stable detections  : an object/weapon must persist across several frames before Luna believes it.
  * Per-class confidence, bigger models (see PRESET), optional custom weapon model (weapon.pt).
  * Background inference thread: the video stays smooth while the AI thinks.
  * Every alert is written to luna_log.csv (handy real data for your report).
  * WEAPON WATCH: 3 tiers - POTENTIAL GUN (needs weapon.pt), POTENTIAL WEAPON (knife/scissors/bat),
    and CHECK (a blade-like object held in a hand that the AI called something else, e.g. a thin "phone").
  * WEAPON ENSEMBLE: drop any number of weapon-trained models (*.pt) into a folder called weapon_models/.
    Luna keeps only their gun/knife-type classes, and trusts a weapon when 2 models agree (voting).
  * FACE ID (optional, needs the face_recognition library): enroll household members with the E key.
    Known people are named on screen, only STRANGERS raise alerts, and fall alerts say who fell.
  * Dim-light boost (CLAHE + gamma), people fallback when pose can't see a body, and blade-family
    matching so a knife that flickers between "knife / scissors / phone" is still tracked as ONE object.

Keys: B memorize room | M HOME/AWAY | C clear zone | D debug | E enroll a face | R reset | T telegram test | Q quit
Mouse: drag to draw the door zone.        Run: python main.py
"""
import os, re, glob, time, math, csv, queue, threading, textwrap, traceback
from collections import deque
import cv2
import numpy as np
import requests
from ultralytics import YOLO

try:
    import winsound
except ImportError:
    winsound = None
try:
    import torch
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"


def load_env():
    """Reads KEY=VALUE lines from a .env file next to main.py (terminal variables win)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    try:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
    except FileNotFoundError:
        pass


load_env()

# ============================ SETTINGS ============================
CAMERA_INDEX = 0
FRAME_WIDTH = 960
PANEL_WIDTH = 380

PRESETS = {   # pick one: FAST (weak laptops) / BALANCED / ACCURATE (best detection, slowest)
    "FAST":     dict(obj="yolov8n.pt", pose="yolov8n-pose.pt", obj_imgsz=480, pose_imgsz=480),
    "BALANCED": dict(obj="yolov8s.pt", pose="yolov8n-pose.pt", obj_imgsz=640, pose_imgsz=512),
    "ACCURATE": dict(obj="yolov8m.pt", pose="yolov8s-pose.pt", obj_imgsz=640, pose_imgsz=640),
}
PRESET = "BALANCED"
WEAPON_MODEL = "weapon.pt"     # OPTIONAL single weapon model (kept for convenience)
WEAPON_DIR = "weapon_models"   # OPTIONAL: put several weapon-trained .pt files here - they vote together
# a class from a weapon model is used only if its name contains one of these words (ignores fire, smoke, plates...)
WEAPON_ALLOW_WORDS = ("gun", "pistol", "rifle", "firearm", "handgun", "revolver", "shotgun",
                      "knife", "blade", "dagger", "machete", "sword", "grenade")
VOTES_NEEDED = 2               # models that must agree on a weapon (capped by how many can see that kind)
SOLO_CONF = 0.70               # ...unless one model alone is this sure
OBJ_EVERY = 2                  # run the object model every Nth cycle (pose runs every cycle)

WEAPON_CLASSES = {"knife", "scissors", "baseball bat"}
BASELINE_CLASSES = {"laptop", "cell phone", "backpack", "handbag", "bottle", "tv", "book", "suitcase"}
LOOKALIKE_CLASSES = {"cell phone", "remote", "toothbrush", "fork", "spoon"}   # things COCO mistakes a knife for
ELONGATED_RATIO = 3.2          # long side / short side of a box that looks "blade-like"
CUSTOM_CONF = 0.40             # confidence needed for weapon.pt detections
GUN_WORDS = ("gun", "pistol", "rifle", "firearm", "handgun", "revolver", "shotgun")
OBJECT_CLASSES = WEAPON_CLASSES | BASELINE_CLASSES | LOOKALIKE_CLASSES

MIN_CONF, DEFAULT_CONF, POSE_CONF = 0.25, 0.45, 0.35
CLASS_CONF = {"knife": 0.25, "scissors": 0.25, "baseball bat": 0.30, "person": 0.40}   # weapons get a lower bar...
WEAPON_NEED, WEAPON_WINDOW = 2, 5      # ...but must be seen in 2 of the last 5 object scans
DARK_MEAN = 90                         # average brightness below this -> low-light boost is applied
NEAR_CAMERA_AREA = 0.06                # weapon covering 6%+ of the frame with nobody visible = held right at the lens
OBJECT_NEED, OBJECT_WINDOW = 2, 4
MATCH_TOL = 0.08                       # same-object distance, fraction of frame width (x1.5 for weapons)

FACE_DIR = "known_faces"       # one clear photo per person: alex.jpg, alex_2.jpg ... (or use the E key)
FACE_TOL = 0.45                # lower = stricter matching (0.6 is the library default)
FACE_EVERY = 4                 # run face recognition every Nth cycle
FACE_VOTES = 2                 # same name must be seen this many times before Luna trusts it
WRIST_CONF, KP_CONF = 0.35, 0.50
HELD_OVERLAP_NO_HANDS = 0.60           # fallback when wrists are hidden: weapon 60% inside person box
MISSING_AFTER = 4.0
SAME_SPOT_FRAC = 0.12

UP_ANGLE, LYING_ANGLE = 35, 60         # torso tilt from vertical: <35 upright, >60 lying, between = unsure
LYING_CONFIRM = 1.0                    # seconds the lying pose must hold (75% of samples)
FALL_WINDOW = 3.0                      # must have been clearly upright this recently
UNRESPONSIVE_AFTER = 10.0
MOVE_FRAC = 0.06
BORDER = 6

ALERT_COOLDOWN = 20
TG_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip().strip("\"'")
TG_CHAT = os.getenv("TELEGRAM_CHAT_ID", "").strip().strip("\"'")
SNAP_DIR, LOG_FILE, WIN = "snapshots", "luna_log.csv", "Luna"

LEVELS = ["SAFE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
LEVEL_COLORS = [(80, 200, 80), (0, 220, 220), (0, 170, 255), (0, 100, 255), (0, 0, 255)]
HEALTH_COLORS = {"OK": (80, 200, 80), "NO_BODY": (150, 150, 150), "LYING": (0, 220, 220),
                 "FALL": (0, 140, 255), "UNRESPONSIVE": (0, 0, 255)}
HEALTH_RANK = {"OK": 0, "NO_BODY": 1, "LYING": 2, "FALL": 3, "UNRESPONSIVE": 4}
HEALTH_TEXT = {"OK": "OK", "NO_BODY": "NO FULL BODY IN VIEW", "LYING": "LYING DOWN",
               "FALL": "FALL DETECTED", "UNRESPONSIVE": "UNRESPONSIVE"}

# ============================ SHARED STATE ============================
S = {"mode": "HOME", "zone": None, "drag": None, "preview": None, "w": FRAME_WIDTH, "h": 540,
     "debug": False, "run": True, "want_base": False, "want_reset": False, "last_person_t": 0.0,
     "enroll": None, "enroll_t": 0.0}
BASE, HEALTH, IDENT = [], {}, {}
UPRIGHT = deque(maxlen=300)
EVENTS = deque(maxlen=8)
LAST_ALERT = {}
ALERTQ = queue.Queue()
LOCK = threading.Lock()
SH = {"frame": None, "fid": 0, "res": None}


# ============================ HELPERS ============================
def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def overlap_frac(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def in_zone(box, z):
    cx, cy = center(box)
    return z[0] <= cx <= z[2] and z[1] <= cy <= z[3]


def weapon_category(label):
    return "GUN" if any(w in label.lower() for w in GUN_WORDS) else "MELEE"


def weapon_allowed(label):
    return any(w in label.lower() for w in WEAPON_ALLOW_WORDS)


def read_dets(res, names, custom=False, src="coco"):
    out = []
    if res.boxes is None or len(res.boxes) == 0:
        return out
    xyxy = res.boxes.xyxy.cpu().numpy()
    cls = res.boxes.cls.cpu().numpy().astype(int)
    conf = res.boxes.conf.cpu().numpy()
    for b, c, cf in zip(xyxy, cls, conf):
        label = names[int(c)]
        if custom and not weapon_allowed(label):
            continue                                   # fire / smoke / license plate etc. are not weapons
        if cf < (CUSTOM_CONF if custom else CLASS_CONF.get(label, DEFAULT_CONF)):
            continue
        is_w = custom or label in WEAPON_CLASSES
        out.append(dict(label=label, box=tuple(int(v) for v in b), conf=float(cf), weapon=is_w,
                        cat=weapon_category(label) if is_w else None, src=src))
    return out


def read_people(res):
    people = []
    if res.boxes is None or len(res.boxes) == 0:
        return people
    boxes = res.boxes.xyxy.cpu().numpy()
    ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [None] * len(boxes)
    kp = kc = None
    if res.keypoints is not None:
        kp = res.keypoints.xy.cpu().numpy()
        if res.keypoints.conf is not None:
            kc = res.keypoints.conf.cpu().numpy()
    for i, b in enumerate(boxes):
        people.append(dict(id=int(ids[i]) if ids[i] is not None else -(i + 1),
                           box=tuple(int(v) for v in b),
                           kp=kp[i] if kp is not None else None, kc=kc[i] if kc is not None else None,
                           pose_state=None, angle=None, torso=None, health="OK"))
    return people


BLADE_FAMILY = WEAPON_CLASSES | LOOKALIKE_CLASSES


def family(label):
    """A knife often flips between 'knife', 'scissors' and 'cell phone' - treat those as one object."""
    l = label.lower()
    if label in BLADE_FAMILY or any(w in l for w in ("knife", "blade", "dagger", "machete", "sword", "scissors")):
        return "blade"
    if any(w in l for w in GUN_WORDS):
        return "gun"
    return label


def pretty_name(label):
    return "Sharp object (knife/scissors)" if label.lower() in ("knife", "scissors") else label.title()


def fuse_weapons(dets, capable):
    """Merge overlapping weapon boxes from different models into ONE detection and count the votes.
    capable = {"GUN": n, "MELEE": n} = how many models can even see that kind of weapon."""
    others = [d for d in dets if not d["weapon"]]
    clusters = []
    for d in sorted((d for d in dets if d["weapon"]), key=lambda d: -d["conf"]):
        for c in clusters:
            b = c["best"]
            if b["cat"] == d["cat"] and max(overlap_frac(d["box"], b["box"]), overlap_frac(b["box"], d["box"])) >= 0.5:
                c["srcs"].add(d["src"])
                break
        else:
            clusters.append(dict(best=d, srcs={d["src"]}))
    out = list(others)
    for c in clusters:
        b = dict(c["best"])
        b["votes"] = len(c["srcs"])
        need = min(VOTES_NEEDED, max(1, capable.get(b["cat"], 1)))
        if b["votes"] >= need or b["conf"] >= SOLO_CONF:
            out.append(b)
    return out


def enhance(frame):
    """Brightens dark scenes (CLAHE + gamma) for the AI only. Returns (frame, was_dark)."""
    if cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean() >= DARK_MEAN:
        return frame, False
    l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    lut = np.array([255 * (i / 255) ** 0.6 for i in range(256)], np.uint8)
    return cv2.LUT(out, lut), True


def stable_filter(objs, hist):
    """Keep only detections that persisted across recent scans (kills flicker and ghosts)."""
    keep = []
    for o in objs:
        need, window = (WEAPON_NEED, WEAPON_WINDOW) if o["weapon"] else (OBJECT_NEED, OBJECT_WINDOW)
        tol = MATCH_TOL * S["w"] * (1.5 if o["weapon"] else 1.0)
        past = hist[-(window - 1):]
        hits = 1 + sum(any(family(q["label"]) == family(o["label"]) and
                           math.dist(center(q["box"]), center(o["box"])) < tol for q in f) for f in past)
        if hits >= need:
            keep.append(o)
    return keep


# ============================ FACE ID ============================
class NoFaces:
    ok = False
    names, encs = [], []

    def has_known(self):
        return False


class FaceID:
    """Matches faces against photos in known_faces/. Only encodings are kept in memory."""

    def __init__(self):
        self.ok, self.names, self.encs = False, [], []
        try:
            import face_recognition
            self.fr = face_recognition
            self.ok = True
        except Exception as e:
            print(f"[faces] Face ID disabled ({e}). Luna still works with HOME/AWAY modes.")
            return
        os.makedirs(FACE_DIR, exist_ok=True)
        self.reload()

    def has_known(self):
        return self.ok and len(self.encs) > 0

    def reload(self):
        self.names, self.encs = [], []
        for f in sorted(os.listdir(FACE_DIR)):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            enc = self.fr.face_encodings(self.fr.load_image_file(os.path.join(FACE_DIR, f)))
            if enc:
                self.names.append(re.sub(r"[_\-\d]+$", "", stem).replace("_", " ").title())
                self.encs.append(enc[0])
            else:
                print(f"[faces] no face found in {f} - use a clearer, front-facing photo")
        print(f"[faces] enrolled: {sorted(set(self.names)) or 'nobody yet (press E to add someone)'}")

    def identify(self, frame):
        """-> [(name or 'unknown', (x1, y1, x2, y2))] in full-frame coordinates."""
        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb = np.ascontiguousarray(small[:, :, ::-1])
        locs = self.fr.face_locations(rgb)
        out = []
        for (t, r, b, l), enc in zip(locs, self.fr.face_encodings(rgb, locs)):
            name = "unknown"
            if self.encs:
                d = self.fr.face_distance(self.encs, enc)
                i = int(np.argmin(d))
                if d[i] < FACE_TOL:
                    name = self.names[i]
            out.append((name, (l * 2, t * 2, r * 2, b * 2)))
        return out

    def enroll(self, frame, name):
        """Saves a face crop of the ONE person in view. -> (done, message)"""
        clean = re.sub(r"[^A-Za-z0-9 ]", "", name).strip().replace(" ", "_")
        if not clean:
            return True, "Enroll cancelled (no name)"
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        locs = self.fr.face_locations(rgb)
        if len(locs) == 0:
            return False, "No face seen - look at the camera"
        if len(locs) > 1:
            return False, "Several faces in view - only the new person should be visible"
        t, r, b, l = locs[0]
        m = int(0.4 * (b - t))
        crop = frame[max(0, t - m): min(frame.shape[0], b + m), max(0, l - m): min(frame.shape[1], r + m)]
        path, n = os.path.join(FACE_DIR, clean + ".jpg"), 2
        while os.path.exists(path):
            path, n = os.path.join(FACE_DIR, f"{clean}_{n}.jpg"), n + 1
        cv2.imwrite(path, crop)
        self.reload()
        return True, f"Enrolled {name}"


def record_faces(people, found):
    """Give every recognised face a vote for the person (tracked body) it sits on."""
    for name, box in found:
        cx, cy = center(box)
        for p in people:
            if p["id"] >= 0 and p["box"][0] <= cx <= p["box"][2] and p["box"][1] <= cy <= p["box"][3]:
                IDENT.setdefault(p["id"], deque(maxlen=6)).append(name)
                break


def who(tid):
    """Name of a recognised person, 'unknown' (face seen, no match) or None (face not seen yet)."""
    votes = IDENT.get(tid)
    if not votes:
        return None
    known = [n for n in votes if n != "unknown"]
    if known:
        best = max(set(known), key=known.count)
        if known.count(best) >= FACE_VOTES and known.count(best) > list(votes).count("unknown"):
            return best
    return "unknown" if len(votes) >= 2 else None


def health_text(status, name=None):
    named = bool(name) and name != "unknown"
    if status == "FALL":
        return f"Possible FALL detected - {name if named else 'someone'} may need help"
    return (f"{name} is UNRESPONSIVE after a fall - needs help NOW" if named
            else "Person UNRESPONSIVE after a fall - needs help NOW")


# ============================ CARE MODULE ============================
def analyze_pose(p, W, H):
    """-> (state UP|MID|DOWN|None, angle, torso line, torso center). None = cannot judge reliably."""
    x1, y1, x2, y2 = p["box"]
    kp, kc = p["kp"], p["kc"]
    if kp is not None and kc is not None and min(kc[5], kc[6], kc[11], kc[12]) > KP_CONF:
        sh, hip = (kp[5] + kp[6]) / 2, (kp[11] + kp[12]) / 2
        if 0 <= hip[1] < H - BORDER and 0 <= hip[0] < W and 0 <= sh[1] and 0 <= sh[0] < W:
            angle = math.degrees(math.atan2(abs(sh[0] - hip[0]), abs(sh[1] - hip[1]) + 1e-6))
            state = "UP" if angle < UP_ANGLE else "DOWN" if angle > LYING_ANGLE else "MID"
            tc = (sh + hip) / 2
            return state, angle, (tuple(int(v) for v in sh), tuple(int(v) for v in hip)), (float(tc[0]), float(tc[1]))
    clipped = x1 <= BORDER or y1 <= BORDER or x2 >= W - BORDER or y2 >= H - BORDER
    if not clipped and (x2 - x1) > 1.6 * (y2 - y1):      # whole body visible and clearly horizontal
        return "DOWN", None, None, None
    return None, None, None, None


def recent_upright_near(c, now, max_dist):
    return any(now - t <= FALL_WINDOW and math.dist(c, pc) < max_dist for t, pc in UPRIGHT)


def get_state(tid, c, now, active):
    if tid in HEALTH:
        return HEALTH[tid]
    for oid, o in list(HEALTH.items()):       # tracker gave a fallen person a new id -> inherit
        if oid not in active and now - o["last_seen"] < 3 and (o["fall"] or o["lying_since"]) \
                and math.dist(c, o["c"]) < 0.25 * S["w"]:
            HEALTH[tid] = HEALTH.pop(oid)
            return HEALTH[tid]
    HEALTH[tid] = dict(hist=deque(maxlen=12), lying_since=None, ref=c, last_move=now,
                       fall=False, unresp=False, last_seen=now, c=c)
    return HEALTH[tid]


def update_health(people, now, W, H):
    events, active = [], {p["id"] for p in people}
    for p in people:
        state, angle, torso, tc = analyze_pose(p, W, H)
        p["pose_state"], p["angle"], p["torso"] = state, angle, torso
        c = tc or center(p["box"])
        st = get_state(p["id"], c, now, active)
        st["last_seen"], st["c"] = now, c
        flagged = "UNRESPONSIVE" if st["unresp"] else "FALL" if st["fall"] else None
        if state is None:                                   # can't see the torso -> never judge
            p["health"] = flagged or "NO_BODY"
            continue
        st["hist"].append((now, state))
        if state == "UP":
            UPRIGHT.append((now, c))
        last2 = [s for _, s in list(st["hist"])[-2:]]
        recent = [s for t, s in st["hist"] if now - t <= LYING_CONFIRM]
        if len(last2) == 2 and all(s == "UP" for s in last2):     # clearly standing/sitting again
            st.update(lying_since=None, fall=False, unresp=False, ref=c, last_move=now)
            p["health"] = "OK"
            continue
        if len(recent) >= 3 and sum(s == "DOWN" for s in recent) / len(recent) >= 0.75:
            size = max(p["box"][2] - p["box"][0], p["box"][3] - p["box"][1])
            if st["lying_since"] is None:
                st.update(lying_since=now, ref=c, last_move=now)
                if recent_upright_near(c, now, 0.35 * W):
                    st["fall"] = True
                    events.append(("FALL", p["id"]))
            if math.dist(c, st["ref"]) > MOVE_FRAC * size:
                st.update(ref=c, last_move=now)
            if st["fall"] and not st["unresp"] and now - st["last_move"] > UNRESPONSIVE_AFTER:
                st["unresp"] = True
                events.append(("UNRESPONSIVE", p["id"]))
            p["health"] = "UNRESPONSIVE" if st["unresp"] else "FALL" if st["fall"] else "LYING"
        else:
            p["health"] = flagged or ("LYING" if st["lying_since"] else "OK")
    for tid in [t for t, s in HEALTH.items() if now - s["last_seen"] > 30]:
        del HEALTH[tid]
    return events


def overall_health(people):
    return max((p["health"] for p in people), key=lambda h: HEALTH_RANK[h], default="OK")


# ============================ THREAT RULES ============================
def is_held(w, p):
    """Weapon counts as held if it is at the person's WRIST; box overlap only if wrists are hidden."""
    bx = w["box"]
    bw, bh = bx[2] - bx[0], bx[3] - bx[1]
    wsize, wc = max(bw, bh), center(bx)
    ph = max(1, p["box"][3] - p["box"][1])
    kp, kc, seen = p["kp"], p["kc"], False
    if kp is not None and kc is not None:
        for i in (9, 10):
            if kc[i] > WRIST_CONF:
                seen = True
                wx, wy = kp[i]
                inside = bx[0] - 0.5 * bw <= wx <= bx[2] + 0.5 * bw and bx[1] - 0.5 * bh <= wy <= bx[3] + 0.5 * bh
                if inside or math.dist((wx, wy), wc) < 0.6 * wsize + 0.08 * ph:
                    return True
    if seen:
        return False                      # hands visible and nowhere near it -> not held
    return overlap_frac(bx, p["box"]) >= HELD_OVERLAP_NO_HANDS


def update_baseline(objects, people, now, W):
    missing = []
    for it in BASE:
        present = any(o["label"] == it["label"] and
                      math.dist(center(o["box"]), it["pos"]) < SAME_SPOT_FRAC * W for o in objects)
        if present:
            it.update(last_seen=now, missing_since=None, theft=False, alerted=False)
        elif now - it["last_seen"] > MISSING_AFTER:
            if it["missing_since"] is None:
                it["missing_since"] = now
                it["theft"] = S["last_person_t"] >= it["last_seen"] - 1
            if people:
                it["theft"] = True
            missing.append(it)
    return missing


def check_threat(people, weapons, missing, mode, zone):
    cands = [(0, "No threats detected")]
    for w in weapons:
        name = pretty_name(w["label"])
        holders = [p for p in people if is_held(w, p)]
        in_z = bool(holders and zone and in_zone(holders[0]["box"], zone))
        ztxt = " in door zone" if in_z else ""
        if w.get("cat") == "POTENTIAL":
            cands.append((3 if in_z else 2, f"Possible sharp object held{ztxt} ({w['src']})"))
        elif w.get("cat") == "GUN":
            if holders:
                cands.append((4, f"Potential FIREARM held{ztxt}: {name}"))
            else:
                cands.append((3, f"Potential FIREARM visible: {name}"))
        elif in_z:
            cands.append((4, f"Potential weapon held in door zone: {name}"))
        elif holders:
            cands.append((3, f"Potential weapon held: {name}"))
        elif not people and w["box"] and (w["box"][2] - w["box"][0]) * (w["box"][3] - w["box"][1]) \
                >= NEAR_CAMERA_AREA * S["w"] * S["h"]:
            cands.append((3, f"Potential weapon close to camera: {name}"))
        else:
            cands.append((1, f"Potential weapon seen (not held): {name}"))
    for p in people:
        zoned = bool(zone) and in_zone(p["box"], zone)
        who_ = p.get("who")
        if who_ not in (None, "unknown"):                    # recognised household member
            if mode == "AWAY":
                cands.append((1, f"Known person at home: {who_}"))
        elif who_ == "unknown":                              # face seen but not in the family list
            if zoned:
                cands.append((4 if mode == "AWAY" else 3, "Unknown person in door zone"))
            else:
                cands.append((3 if mode == "AWAY" else 2, "Unknown person detected"))
        elif mode == "AWAY" and zoned:
            cands.append((4, "Person in door zone while AWAY"))
        elif mode == "AWAY":
            cands.append((3, "Person detected while AWAY"))
        elif zoned:
            cands.append((2, "Person in door zone"))
    for it in missing:
        cands.append((3, f"Possible THEFT: {it['label']}") if it["theft"] else (2, f"Item missing: {it['label']}"))
    return max(cands, key=lambda c: c[0])


# ============================ BRAIN (runs in a background thread) ============================
class Brain:
    def __init__(self, obj_model, pose_model, weapon_models=None, faces=None):
        self.faces = faces or NoFaces()
        if weapon_models is None:
            weapon_models = []
        elif not isinstance(weapon_models, list):
            weapon_models = [("weapon", weapon_models)]
        self.obj, self.pose, self.wms = obj_model, pose_model, weapon_models
        self.capable = {"MELEE": 1, "GUN": 0}              # COCO can see knives/scissors/bats, never guns
        for _, m in self.wms:
            for cat in {weapon_category(n) for n in m.names.values() if weapon_allowed(n)}:
                self.capable[cat] += 1
        self.obj_ids = [i for i, n in obj_model.names.items() if n in (OBJECT_CLASSES | {"person"})]
        self.fb_people = []
        self.hist, self.stable, self.cycle, self.done = deque(maxlen=10), [], 0, deque(maxlen=10)
        self.cfg = PRESETS[PRESET]

    def derive(self, stable, people):
        """A blade-like lookalike (e.g. a long thin 'cell phone') held in a hand becomes a CHECK item."""
        out = []
        for o in stable:
            if o["label"] in LOOKALIKE_CLASSES and not o["weapon"]:
                bw, bh = o["box"][2] - o["box"][0], o["box"][3] - o["box"][1]
                if max(bw, bh) / max(1, min(bw, bh)) >= ELONGATED_RATIO and any(is_held(o, p) for p in people):
                    out.append(dict(label=f"possible sharp object ({o['label']})", box=o["box"], conf=o["conf"],
                                    weapon=True, cat="POTENTIAL", src=o["label"]))
                    continue
                if o["label"] not in BASELINE_CLASSES:
                    continue                  # fork / spoon / toothbrush / remote are only watched as lookalikes
            out.append(o)
        return out

    def step(self, frame):
        t0, H, W = time.time(), frame.shape[0], frame.shape[1]
        self.cycle += 1
        frame, dark = enhance(frame)
        if S["enroll"] and self.faces.ok:
            done, msg = self.faces.enroll(frame, S["enroll"])
            if done or time.time() - S["enroll_t"] > 20:
                EVENTS.appendleft((time.strftime("%H:%M:%S"), msg if done else "Enroll timed out - try again"))
                S["enroll"] = None
        if S["want_reset"]:
            S["want_reset"] = False
            BASE.clear(); HEALTH.clear(); UPRIGHT.clear(); IDENT.clear(); self.hist.clear(); self.stable = []; self.fb_people = []
        pose_people = read_people(self.pose.track(frame, persist=True, conf=POSE_CONF, imgsz=self.cfg["pose_imgsz"],
                                                  device=DEVICE, verbose=False)[0])
        health_events = update_health(pose_people, t0, W, H)
        if self.cycle % OBJ_EVERY == 1 or not self.hist:
            raw = read_dets(self.obj(frame, classes=self.obj_ids, conf=MIN_CONF, imgsz=self.cfg["obj_imgsz"],
                                     device=DEVICE, verbose=False)[0], self.obj.names)
            for nm, wm in self.wms:
                raw += read_dets(wm(frame, conf=MIN_CONF, imgsz=self.cfg["obj_imgsz"], device=DEVICE,
                                    verbose=False)[0], wm.names, custom=True, src=nm)
            if self.wms:
                raw = fuse_weapons(raw, self.capable)
            st_all = stable_filter(raw, list(self.hist))
            self.stable = [o for o in st_all if o["label"] != "person"]
            self.fb_people = [o for o in st_all if o["label"] == "person"]
            self.hist.append(raw)
        # pose model blind (dark / close-up / cropped)? fall back to the object model's person boxes
        people = pose_people or [dict(id=-(1000 + i), box=o["box"], kp=None, kc=None, pose_state=None,
                                      angle=None, torso=None, health="NO_BODY") for i, o in enumerate(self.fb_people)]
        if people:
            S["last_person_t"] = t0
        if people and self.faces.has_known() and self.cycle % FACE_EVERY == 0:
            record_faces(people, self.faces.identify(frame))
        for pp in people:
            pp["who"] = who(pp["id"]) if pp["id"] >= 0 and self.faces.has_known() else None
        objs = self.derive(self.stable, people)
        if S["want_base"]:
            S["want_base"] = False
            BASE.clear()
            for o in self.stable:
                if not o["weapon"] and o["label"] in BASELINE_CLASSES:
                    BASE.append(dict(label=o["label"], pos=center(o["box"]), last_seen=t0,
                                     missing_since=None, theft=False, alerted=False))
            EVENTS.appendleft((time.strftime("%H:%M:%S"), f"Baseline saved: {len(BASE)} items"))
        weapons = [o for o in objs if o["weapon"]]
        for w in weapons:
            w["held"] = any(is_held(w, p) for p in people)
        missing = update_baseline(self.stable, people, t0, W) if BASE else []
        level, reason = check_threat(people, weapons, missing, S["mode"], S["zone"])
        health = overall_health(people)

        if level >= 3:
            ALERTQ.put(dict(key="threat-" + reason, text=f"{LEVELS[level]}: {reason}", cooldown=ALERT_COOLDOWN))
        for it in missing:
            if not it["theft"] and not it["alerted"]:
                it["alerted"] = True
                ALERTQ.put(dict(key="missing-" + it["label"], text=f"Item missing: {it['label']}",
                                sound=False, cooldown=ALERT_COOLDOWN))
        for status, tid in health_events:
            ALERTQ.put(dict(key="health-" + status, text=health_text(status, who(tid)), cooldown=60))

        counts = {}
        for o in objs:
            counts[o["label"]] = counts.get(o["label"], 0) + 1
        t1 = time.time()
        self.done.append(t1)
        hz = (len(self.done) - 1) / (self.done[-1] - self.done[0]) if len(self.done) > 1 else 0.0
        return dict(people=people, objects=objs, level=level, reason=reason, health=health, counts=counts,
                    n_people=len(people), missing=[dict(label=m["label"], theft=m["theft"]) for m in missing],
                    weapons=[dict(label=w["label"], cat=w["cat"], held=w["held"]) for w in weapons],
                    ms=(t1 - t0) * 1000, hz=hz, dark=dark,
                    known=sorted({pp["who"] for pp in people if pp.get("who") not in (None, "unknown")}),
                    unknown=sum(1 for pp in people if pp.get("who") == "unknown"))


def worker(brain):
    last = -1
    while S["run"]:
        with LOCK:
            frame, fid = SH["frame"], SH["fid"]
        if frame is None or fid == last:
            time.sleep(0.003)
            continue
        last = fid
        try:
            res = brain.step(frame)
            with LOCK:
                SH["res"] = res
        except Exception:
            traceback.print_exc()
            time.sleep(0.5)


# ============================ DRAWING ============================
def draw_scene(view, res, zone, debug):
    if zone:
        ov = view.copy()
        cv2.rectangle(ov, zone[:2], zone[2:], (0, 0, 255), -1)
        cv2.addWeighted(ov, 0.15, view, 0.85, 0, view)
        cv2.rectangle(view, zone[:2], zone[2:], (0, 0, 255), 2)
        cv2.putText(view, "DOOR ZONE", (zone[0] + 6, zone[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    for o in res["objects"]:
        x1, y1, x2, y2 = o["box"]
        if o["weapon"]:
            color = (0, 120, 255) if o["cat"] == "POTENTIAL" else (0, 0, 255)
            tag = {"GUN": "POTENTIAL GUN", "MELEE": "POTENTIAL WEAPON", "POTENTIAL": "CHECK"}[o["cat"]]
            text = f"{tag}: {o['label']} {o['conf']:.2f}" + (f" [{o['votes']} models agree]" if o.get("votes", 1) > 1 else "")
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 3)
            cv2.rectangle(view, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, max(th + 10, y1)), color, -1)
            cv2.putText(view, text, (x1 + 3, max(th + 3, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        else:
            cv2.rectangle(view, (x1, y1), (x2, y2), (255, 140, 0), 2)
            cv2.putText(view, f"{o['label']} {o['conf']:.2f}", (x1, max(14, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 140, 0), 2)
    for p in res["people"]:
        color = HEALTH_COLORS[p["health"]]
        x1, y1, x2, y2 = p["box"]
        w_ = p.get("who")
        if w_ == "unknown" and p["health"] in ("OK", "NO_BODY"):
            color = (0, 0, 255)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
        base = w_ if w_ not in (None, "unknown") else ("UNKNOWN" if w_ == "unknown" else "person")
        extra = {"OK": "", "NO_BODY": " (partial view)"}.get(p["health"], " " + p["health"])
        cv2.putText(view, f"{base}{extra} #{p['id']}", (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        if p["torso"]:
            cv2.line(view, p["torso"][0], p["torso"][1], (0, 255, 255), 3)
        if debug:
            txt = f"{p['pose_state']} {p['angle']:.0f}deg" if p["angle"] is not None else f"pose: {p['pose_state']}"
            cv2.putText(view, txt, (x1 + 4, y2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if p["kp"] is not None and p["kc"] is not None:
                for i in (9, 10):
                    if p["kc"][i] > WRIST_CONF:
                        cv2.circle(view, (int(p["kp"][i][0]), int(p["kp"][i][1])), 7, (0, 255, 0), -1)
    if S["drag"] and S["preview"]:
        cv2.rectangle(view, S["drag"], S["preview"], (0, 255, 255), 1)


def draw_panel(h, res, fps):
    panel = np.full((h, PANEL_WIDTH, 3), (22, 18, 16), np.uint8)
    y = [28]

    def put(text, scale=0.5, color=(220, 220, 220), thick=1, gap=22):
        if y[0] < h - 46:                                   # never draw over the key hints
            cv2.putText(panel, text, (14, y[0]), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        y[0] += gap

    def wrap(text, color=(220, 220, 220), width=38, limit=3, scale=0.47, gap=19):
        for ln in textwrap.wrap(text, width)[:limit]:
            put(ln, scale, color, 1, gap)

    lvl, health = res["level"], res["health"]
    put("LUNA", 0.95, (255, 255, 255), 2, 28)
    put(f"{S['mode']} mode   {time.strftime('%H:%M:%S')}", 0.45, (160, 160, 160), 1, 18)
    put(f"video {fps:.0f} fps   AI {res['hz']:.1f}/s ({res['ms']:.0f} ms)   {PRESET}" + ("  +LIGHT" if res.get("dark") else ""), 0.4, (120, 120, 120), 1, 28)
    put("THREAT LEVEL", 0.45, (150, 150, 150), 1, 26)
    put(LEVELS[lvl], 0.95, LEVEL_COLORS[lvl], 2, 26)
    wrap(res["reason"], LEVEL_COLORS[lvl])
    y[0] += 8
    put("HEALTH", 0.45, (150, 150, 150), 1, 24)
    put(HEALTH_TEXT[health], 0.62, HEALTH_COLORS[health], 2, 28)
    put(f"People: {res['n_people']}", 0.55, (255, 255, 255), 1, 24)
    if res.get("known") or res.get("unknown"):
        wrap("Known: " + (", ".join(res["known"]) or "-") + f"   Unknown: {res['unknown']}", (140, 255, 140))
    others = ", ".join(f"{k} x{v}" for k, v in res["counts"].items()) or "none"
    wrap("Objects: " + others, (255, 190, 100))
    y[0] += 6
    put("WEAPON WATCH", 0.45, (150, 150, 150), 1, 22)
    if res["weapons"]:
        names = {"GUN": "POTENTIAL GUN", "MELEE": "POTENTIAL WEAPON", "POTENTIAL": "CHECK"}
        for w in res["weapons"][:2]:
            put(f"{names[w['cat']]}: {w['label'][:22]}" + (" (HELD)" if w["held"] else ""), 0.48, (60, 60, 255), 2, 20)
    else:
        put("clear", 0.5, (80, 200, 80), 1, 22)
    y[0] += 4
    put("ROOM BASELINE: " + (f"{len(BASE)} items" if BASE else "not set (press B)"), 0.48, (150, 150, 150), 1, 22)
    for it in res["missing"][:4]:
        put(("THEFT?: " if it["theft"] else "MISSING: ") + it["label"], 0.55,
            (0, 0, 255) if it["theft"] else (0, 170, 255), 2, 22)
    y[0] += 8
    put("RECENT ALERTS", 0.45, (150, 150, 150), 1, 22)
    for t, msg in list(EVENTS)[:3]:
        wrap(f"{t}  {msg}", (200, 200, 255), width=40, limit=2, scale=0.42, gap=17)
        y[0] += 3
    cv2.putText(panel, "B baseline  M mode  C clear zone  D debug", (14, h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1)
    cv2.putText(panel, "R reset  T telegram  E enroll face  Q quit", (14, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1)
    return panel


# ============================ ALERTS ============================
def send_telegram(text, photo=None, report=False):
    def note(msg):
        print("[telegram]", msg)
        if report:
            EVENTS.appendleft((time.strftime("%H:%M:%S"), "Telegram: " + msg))
    if not (TG_TOKEN and TG_CHAT):
        note("NOT configured (token / chat id missing)")
        return

    def run():
        try:
            base = f"https://api.telegram.org/bot{TG_TOKEN}"
            if photo and os.path.exists(photo):
                with open(photo, "rb") as f:
                    r = requests.post(base + "/sendPhoto", data={"chat_id": TG_CHAT, "caption": text},
                                      files={"photo": f}, timeout=15)
            else:
                r = requests.post(base + "/sendMessage", data={"chat_id": TG_CHAT, "text": text}, timeout=15)
            note("delivered OK" if r.ok else f"ERROR {r.status_code}: {r.text}")
        except Exception as e:
            note(f"failed: {e}")
    threading.Thread(target=run, daemon=True).start()


def beep():
    if winsound:
        winsound.Beep(1000, 250); winsound.Beep(1400, 250)


def log_row(text, path):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "mode", "alert", "snapshot"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), S["mode"], text, path])


def raise_alert(key, text, canvas, sound=True, cooldown=ALERT_COOLDOWN):
    now = time.time()
    if now - LAST_ALERT.get(key, 0) < cooldown:
        return
    LAST_ALERT[key] = now
    os.makedirs(SNAP_DIR, exist_ok=True)
    path = os.path.join(SNAP_DIR, time.strftime("%Y%m%d_%H%M%S") + ".jpg")
    cv2.imwrite(path, canvas)
    EVENTS.appendleft((time.strftime("%H:%M:%S"), text))
    log_row(text, path)
    print(f"[ALERT] {text} -> {path}")
    if sound:
        threading.Thread(target=beep, daemon=True).start()
    send_telegram(f"LUNA: {text}\n{time.strftime('%Y-%m-%d %H:%M:%S')}", path)


def on_mouse(ev, x, y, flags, param):
    x = min(x, S["w"] - 1)
    if ev == cv2.EVENT_LBUTTONDOWN:
        S["drag"], S["preview"], S["zone"] = (x, y), (x, y), None
    elif ev == cv2.EVENT_MOUSEMOVE and S["drag"]:
        S["preview"] = (x, y)
    elif ev == cv2.EVENT_LBUTTONUP and S["drag"]:
        x0, y0 = S["drag"]
        z = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
        S["zone"] = z if (z[2] - z[0] > 20 and z[3] - z[1] > 20) else None
        S["drag"] = S["preview"] = None


EMPTY = dict(people=[], objects=[], level=0, reason="Starting up - loading AI...", health="OK", counts={},
             n_people=0, missing=[], weapons=[], ms=0, hz=0, dark=False)


# ============================ MAIN ============================
def ask_name():
    name = input("\nEnroll a face - type the person's name and press Enter (only with their permission): ")
    S["enroll"], S["enroll_t"] = (name.strip() or None), time.time()
    if S["enroll"]:
        print("Now look straight at the camera, alone in the frame...")


def load_weapon_models():
    paths = sorted(glob.glob(os.path.join(WEAPON_DIR, "*.pt")))
    if os.path.exists(WEAPON_MODEL):
        paths.append(WEAPON_MODEL)
    models = []
    for path in paths:
        m = YOLO(path)
        names = list(m.names.values())
        used = [n for n in names if weapon_allowed(n)]
        ignored = [n for n in names if not weapon_allowed(n)]
        print(f"  {os.path.basename(path)}: using {used}; ignoring {ignored}")
        if used:
            models.append((os.path.basename(path), m))
        else:
            print("  -> no weapon classes in this model, skipped")
    return models


def main():
    cfg = PRESETS[PRESET]
    print(f"Loading models [{PRESET}] on device: {DEVICE} (first run downloads them)...")
    wms = load_weapon_models()
    faces = FaceID()
    brain = Brain(YOLO(cfg["obj"]), YOLO(cfg["pose"]), wms, faces)
    print(f"Weapon models: {len(wms)} loaded | can see guns: {brain.capable['GUN']}, "
          f"knives/blades: {brain.capable['MELEE']} (COCO + custom)")
    if not wms:
        print(f"  none - knives/scissors/bats only. Put weapon-trained .pt files in the '{WEAPON_DIR}' folder for guns.")
    print("Telegram:", f"configured (token length {len(TG_TOKEN)})" if TG_TOKEN and TG_CHAT
          else "NOT configured - set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID in THIS terminal")

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Cannot open camera. Try CAMERA_INDEX = 1.")
        return
    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    threading.Thread(target=worker, args=(brain,), daemon=True).start()

    fps, t_fps, frames = 0.0, time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.02)
            continue
        if frame.shape[1] != FRAME_WIDTH:
            frame = cv2.resize(frame, (FRAME_WIDTH, int(frame.shape[0] * FRAME_WIDTH / frame.shape[1])))
        H, W = frame.shape[:2]
        S["w"], S["h"] = W, H
        with LOCK:
            SH["frame"], SH["fid"] = frame, SH["fid"] + 1
            res = SH["res"] or EMPTY
        view = frame.copy()
        draw_scene(view, res, S["zone"], S["debug"])
        cv2.putText(view, time.strftime("%Y-%m-%d %H:%M:%S"), (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        frames += 1
        if time.time() - t_fps >= 1:
            fps, frames, t_fps = frames / (time.time() - t_fps), 0, time.time()
        canvas = np.hstack([view, draw_panel(H, res, fps)])

        while not ALERTQ.empty():
            a = ALERTQ.get_nowait()
            raise_alert(a["key"], a["text"], canvas, a.get("sound", True), a.get("cooldown", ALERT_COOLDOWN))

        cv2.imshow(WIN, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("m"):
            S["mode"] = "AWAY" if S["mode"] == "HOME" else "HOME"
        elif key == ord("c"):
            S["zone"] = None
        elif key == ord("d"):
            S["debug"] = not S["debug"]
        elif key == ord("b"):
            S["want_base"] = True
        elif key == ord("r"):
            S["want_reset"] = True; EVENTS.clear(); LAST_ALERT.clear()
        elif key == ord("e"):
            if brain.faces.ok:
                EVENTS.appendleft((time.strftime("%H:%M:%S"), "Enroll: type the name in the terminal"))
                threading.Thread(target=ask_name, daemon=True).start()
            else:
                EVENTS.appendleft((time.strftime("%H:%M:%S"), "Face ID not installed"))
        elif key == ord("t"):
            send_telegram("LUNA test message - Telegram is working!", report=True)

    S["run"] = False
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()