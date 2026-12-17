#!/usr/bin/env python3
"""
ORBY  -  Raspberry Pi main application
=====================================================================
Hardware: Raspberry Pi 4 + Pi Camera, ESP32 + TB6612FNG + 2 N20 motors
          (with encoders), 2S battery + buck converter.
          No LiDAR, speaker or microphone.

Two modes, chosen on the dashboard:

  MANUAL      You drive with the drive pad / arrow keys.
              The camera still reports person, emotion and falls.

  AUTONOMOUS  1. SCANNING  - the robot turns on the spot in small steps,
                             looking for a person.
              2. ASKING    - person found: robot stops and asks on the
                             dashboard "Should I lock this person?".
                             Answer Yes/No there, or the person raises a
                             hand above their head for 2 s to say yes.
              3. LOCKED    - robot remembers the person's appearance,
                             follows them, reads emotion, watches for falls.
              4. SEARCHING - person out of sight: robot turns towards
                             where it last saw them; same person comes back
                             -> re-locked automatically, no new question.
              5. FALL      - robot stops, keeps the person in view and
                             raises an alarm on the dashboard.
              Every event (lock, emotion change, lost/found, fall with a
              snapshot) appears in the dashboard's activity log.

Run:      ./run.sh          Dashboard:  http://<pi-ip>:5000/
Tunable values are in CONFIG (Chapter-3 design values).
=====================================================================
"""
import os
import time
import json
import threading
import collections
import re
import math
import random

from flask import Flask, Response, request, jsonify, render_template_string, abort

import cv2
import numpy as np

try:
    import mediapipe as mp
    HAVE_MP = hasattr(mp, "solutions")
    if not HAVE_MP:
        print("[warn] this mediapipe build has no 'solutions' API - vision off "
              "(install mediapipe==0.10.18 on Python 3.11, see install.sh)")
except Exception as e:                       # pragma: no cover
    HAVE_MP = False
    print("[warn] mediapipe not available:", e)

try:
    import serial
    from serial.tools import list_ports
    HAVE_SERIAL = True
except Exception:
    HAVE_SERIAL = False

# ------------------------------------------------------------------ CONFIG
CONFIG = {
    # --- camera ---
    "cam_source": "auto",      # "auto" | "picam" | index int (USB, e.g. 0)
    "frame_w": 640,
    "frame_h": 480,
    "noir_tuning": True,       # Pi Camera NoIR: use the NoIR colour tuning file

    # --- serial link to ESP32 ---
    "serial_port": os.environ.get("ORBY_SERIAL", "auto"),  # "auto" = USB ESP32 if present, else /dev/serial0
    "serial_baud": 115200,
    # "cmd"  = the firmware already on the robot: Pi sends CMD:F/B/L/R/S and the
    #          ESP32 sends back "x,y,yaw,distance" lines (same as mapper.py)
    # "orby" = orby_firmware.ino (F,<spd> / D,<l>,<r>)
    # "auto" = ask the ESP32 ("P" -> "OK ORBY"); ORBY firmware -> "orby", else "cmd"
    "protocol": "auto",
    # motor direction is set on the dashboard ("Robot setup"), not here
    # follow-mode tuning for the "cmd" firmware (it has no speed control,
    # so turning is done in short pulses)
    "cmd_turn_th": 40,         # |left-right| PWM above which the robot turns
    "cmd_fwd_th": 20,          # mean PWM above which the robot drives forward
    "cmd_pulse_s": 0.12,       # length of one turn pulse
    "cmd_rest_s": 0.25,        # pause after a turn pulse (lets the camera settle)

    # --- obstacle guard (uses the ESP32 distance reading) ---
    "obstacle_stop_m": 0.30,   # forward motion is blocked closer than this (needs a distance sensor)

    # --- occupancy-grid map (from mapper.py) ---
    "map_cells": 300,          # 300 x 300 cells
    "map_res_m": 0.03,         # 3 cm per cell  -> 9 m x 9 m

    # --- drive ---
    "base_speed": 170,         # PWM 0..255 for manual buttons

    # --- fall detection (report Table 3.3) ---
    "torso_angle_th": 60.0,    # deg from vertical => lying
    "fall_vote": (3, 5),       # "lying" must be seen in 3 of the last 5 frames (no flicker)
    "fall_drop": 0.35,         # body centre drops this much of the body height ...
    "fall_drop_s": 2.0,        # ... within this many seconds = fast drop
    "fall_window_s": 3.0,      # must be lying within this long after the drop
    "fall_box_ratio": 1.3,     # body box this much wider than tall = lying
    "fall_confirm_s": 3.0,     # must stay down this long
    "min_visibility": 0.5,

    # --- emotion (report sec 3.10) ---
    "emotion_smooth_frames": 6,
    "pose_input_w": 320,       # pose model input width (smaller = faster on the Pi)
    # emotion = change from this person's own neutral face (see EmotionDetector)
    "emo_baseline_n": 12,      # face samples needed before emotions are reported
    "emo_happy_mw": 1.07,      # mouth width vs neutral
    "emo_happy_cl": 0.022,     # lip-corner lift vs neutral
    "emo_surp_mo": 0.10,       # mouth opening vs neutral
    "emo_surp_br": 1.06,       # eyebrow raise vs neutral
    "emo_sad_cl": -0.018,      # lip corners pulled down vs neutral
    "emo_angry_bi": 0.93,      # inner-eyebrow gap vs neutral (frown)
    "emo_angry_br": 0.97,      # eyebrows lowered vs neutral

    # --- person following (report Table 3.5) ---
    "follow_kp": 0.4,          # turning gain
    "follow_kd": 0.6,          # distance gain
    "href_pct": 45.0,          # reference box height (% of frame)
    "max_pwm": 200,            # wheel PWM limit
    "deadband_px": 40,         # horizontal dead-band
    "follow_min_cmd": 8,       # wheel commands smaller than this are treated as 0
    "lost_timeout_s": 3.0,     # stop if target lost this long
    "search_pwm": 120,         # turning speed while searching
    "search_turn_s": 0.35,     # each search turn ...
    "search_pause_s": 0.6,     # ... followed by a pause so the camera can see
    # --- autonomous mode ---
    "scan_pwm": 140,           # turning speed while scanning / searching
    "scan_turn_s": 0.35,       # each scan step turns this long ...
    "scan_pause_s": 1.0,       # ... then pauses so the camera gets sharp frames
    "confirm_seen_s": 0.6,     # person must be seen this long before asking
    "ask_leave_s": 4.0,        # person gone this long while asking -> keep scanning
    "decline_cooldown_s": 30,  # after "No", ignore that person for this long
    "sig_match_th": 0.45,      # appearance similarity needed to be "the locked person"
    "mismatch_s": 1.5,         # wrong person in view this long -> treated as lost
    "lost_s": 2.0,             # locked person unseen this long -> SEARCHING
    "search_s": 15.0,          # search this long, then go back to SCANNING
    "getup_s": 3.0,            # after a fall, upright this long -> back to LOCKED
    "emotion_stable_s": 4.0,   # emotion must hold this long before it is logged
    "gesture_hold_s": 2.0,     # hand above head this long = "yes, lock me"
    "cam_vfov_deg": 48.8,      # Pi Camera V2 vertical field of view (person distance estimate)
    "shoulder_w_m": 0.38,      # typical adult shoulder width (person distance estimate)
    "torso_len_m": 0.50,       # typical adult shoulder-to-hip length (distance estimate)
    "cam_hfov_deg": 62.2,      # Pi Camera V2 horizontal field of view

    # --- camera capture (faces are cropped from this sharper image) ---
    "capture_w": 800,
    "capture_h": 600,
    "capture_fps": 10,

    # --- keep the Pi cool ---
    "fps_active": 8,           # processing rate with a person in view / following / driving
    "fps_scan": 5,             # while searching the room
    "fps_idle": 3,             # nobody in view, robot not moving
    "emo_hz": 4,               # face model at most this often
    "hot_c": 75,               # above this the Pi slows the vision down
    "very_hot_c": 80,          # above this emotion detection pauses (falls still watched)

    # --- person detection (filters out false / flickering detections) ---
    "pose_det_conf": 0.6,      # MediaPipe pose detection confidence
    "pose_track_conf": 0.6,
    "person_min_vis": 0.6,     # landmark visibility counted as "seen"
    "person_min_h_pct": 12,    # smaller bodies than this (% of frame) are ignored
    "person_confirm_frames": 4,  # frames in a row before "person in view"
    "person_drop_frames": 4,     # missed frames in a row before "person gone"

    # --- following (distance from the camera, not box size) ---
    "follow_band_m": 0.15,     # +/- this around the follow distance = stand still
    "follow_v_gain": 130,      # forward PWM per metre too far
    "follow_turn_kp": 120,     # turning PWM at the frame edge
    "follow_turn_kd": 25,      # damping from the person's sideways speed
    "follow_turn_db": 0.07,    # centre dead-band (fraction of half the frame)
    "follow_turn_first": 0.30, # off-centre more than this -> turn before driving
    "follow_lead_s": 0.25,     # aim where the person WILL be (camera + processing delay)
    "edge_exit": 0.55,         # person last seen this far off-centre -> turn after them at once
    "edge_turn_s": 1.5,        # ... for up to this long
    "follow_slew": 45,         # max PWM increase per frame (smooth start)
    "center_pwm": 75,          # gentle turn used to centre a new person before asking
    "center_ok": 0.30,         # |offset| below this counts as centred

    # --- identity (clothing colours: chest + legs) ---
    "sig_min_th": 0.55,        # similarity never accepted below this
    "sig_margin": 0.15,        # accept if within this of the locked person's usual score
    "sig_max_th": 0.85,

    # --- emotion with MediaPipe Face Landmarker blendshapes (52 facial muscle scores) ---
    "emo_model": os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task"),
    "emo_min_face_px": 45,     # face narrower than this (pixels) -> "move closer"
    "emo_ema": 0.5,            # smoothing of the scores (higher = faster reaction)
    "emo_hold": 3,             # a new emotion must win this many times in a row
    "emo_base_pct": 30,        # personal neutral = 30th percentile of recent scores
    "emo_vote": (4, 7),        # an emotion must win 4 of the last 7 readings
    "emo_th": {"Happy": 0.25, "Surprised": 0.25, "Angry": 0.22, "Sad": 0.13,
               "Fear": 0.25, "Disgust": 0.25},   # rise above the person's neutral face

    # --- reliable frames only ---
    "blur_rel": 0.45,          # frame sharper than 45 % of normal, else ignored (motion blur)
    "turn_gate": 110,          # turning faster than this (PWM) -> camera frames ignored
    "after_turn_s": 0.3,       # ... and for this long after the turn stops

    # --- patrol: move around the room while looking for a person ---
    "patrol_scan_steps": 8,    # first look around: this many turn+pause steps
    "patrol_pwm": 120,         # driving speed while patrolling
    "patrol_drive_s": 3.0,     # drive forward this long, then look around again
    "stuck_s": 1.2,            # driving but not moving this long = bumped into something
    "stuck_min_m": 0.03,       # wheel-encoder progress below this = not moving
    "still_motion": 2.0,       # camera picture change below this = not moving
    "backup_s": 0.8,           # after a bump: reverse this long ...
    "escape_turn_s": (0.5, 1.2),   # ... then turn a random amount
    "sonar_avoid_m": 0.45,     # with a distance sensor: avoid closer than this
    "probe_turn_s": 0.45,      # with a sensor: look this long to each side to find the clear way

    # --- locked person out of sight: escalating alarms (seconds) ---
    "missing_alarm_s": (30, 60, 120),   # alert 1, alert 2, then FALL DETECTED

    # --- stay on the locked person ---
    "roi_expand": (1.8, 1.35), # pose is run on a crop this much bigger than the person

    # --- status light + battery ---
    "batt_low_v": 6.9,         # 2S pack, only used if the ESP32 battery divider is fitted
    "emotion_light_s": 3.0,    # purple light shown this long after a new emotion
}

# ------------------------------------------------------------------ SETTINGS
# Changed live from the dashboard ("Robot setup") and saved to settings.json
SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")
SETTINGS = {
    "invert_left": False,      # motor direction (Setup -> "Reverse forward / backward")
    "invert_right": False,
    "swap_sides": False,       # tick if left/right turns are mirrored
    "vision_in_manual": True,  # person / emotion / fall also while driving manually
    "gesture_yes": True,       # raised hand counts as "yes, lock me"
    "odom_scale": 1.0,         # distance calibration (map)
    "yaw_scale": 1.0,          # turning calibration (map)
    "follow_dist": 1.2,        # metres the robot keeps from the locked person
    "patrol": True,            # autonomous: move around the room while looking for people
    "light_mode": "auto",      # status light: "auto" = follows the robot, or a fixed code / "O" = off
    "light_bright": 50,        # status light brightness 5..255
    "dir_rev": 2,              # settings format: 2 = motor direction fixed (Nov 2026)
}
FLOAT_SETTINGS = ("odom_scale", "yaw_scale", "follow_dist")
LIGHT_CODES = ("auto", "N", "S", "P", "A", "F", "E", "L", "W", "X", "O")


def clean_settings():
    """Make sure every setting has the right type (a bad value once switched the light off)."""
    if SETTINGS.get("light_mode") not in LIGHT_CODES:
        SETTINGS["light_mode"] = "auto"
    b = SETTINGS.get("light_bright")
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        SETTINGS["light_bright"] = 50
    else:
        SETTINGS["light_bright"] = int(max(5, min(255, b)))
    for k in FLOAT_SETTINGS:
        try:
            SETTINGS[k] = float(SETTINGS[k])
        except (TypeError, ValueError):
            SETTINGS[k] = {"odom_scale": 1.0, "yaw_scale": 1.0, "follow_dist": 1.2}[k]
    for k in ("invert_left", "invert_right", "swap_sides", "vision_in_manual", "gesture_yes", "patrol"):
        SETTINGS[k] = bool(SETTINGS[k])
_loaded = {}
try:
    with open(SETTINGS_FILE) as _f:
        _loaded = json.load(_f)
    SETTINGS.update({k: v for k, v in _loaded.items() if k in SETTINGS})
except Exception:
    pass
clean_settings()
if _loaded and "dir_rev" not in _loaded:
    # older versions saved the motor direction the wrong way round: flip it once
    SETTINGS["invert_left"] = not SETTINGS["invert_left"]
    SETTINGS["invert_right"] = not SETTINGS["invert_right"]
    SETTINGS["dir_rev"] = 2
    try:
        with open(SETTINGS_FILE, "w") as _f:
            json.dump(SETTINGS, _f, indent=1)
        print("[settings] motor direction corrected (one-time update)")
    except Exception:
        pass


def save_settings():
    try:
        with open(SETTINGS_FILE, "w") as f:
            json.dump(SETTINGS, f, indent=1)
    except Exception as e:
        print("[settings] save failed:", e)


# ------------------------------------------------------------------ SHARED STATE
state = {
    "mode": "MANUAL",             # MANUAL | AUTONOMOUS
    "auto": "IDLE",               # SCANNING | ASKING | LOCKED | SEARCHING | FALL
    "fall": False,
    "fall_pending": False,
    "fall_count": 0,
    "fall_time": "",
    "emotion": "—",
    "person": False,
    "locked": False,
    "lock_since": "",
    "lock_img": None,             # snapshot id of the locked person
    "ask_img": None,              # snapshot id shown in the "lock?" question
    "match": None,                # appearance similarity of person in view
    "fps": 0.0,
    "last_drive": "S",
    "link": False,
    "protocol": "?",
    "dist": None,
    "has_dist": False,
    "obstacle": False,
    "x": 0.0, "y": 0.0, "yaw": 0.0,
    "serial_status": "not started",
    "last_raw": "",
    "lines_rx": 0,
    "person_dist": None,          # estimated distance to the person (m)
    "emo_conf": None,             # confidence of the emotion label (%)
    "emo_scores": {},             # emotion -> % of its threshold
    "emo_engine": "",
    "light": "N",                 # status-light state sent to the ESP32
    "batt_v": None,               # battery volts (only with the divider fitted)
    "low_batt": False,
    "power_note": "",
    "fw_info": "",                # what the ESP32 firmware reports about itself
    "patrol": "",                 # what the robot is doing while searching
    "cpu_temp": None,             # Raspberry Pi CPU temperature (deg C)
    "proc_fps": None,             # processing rate chosen to keep the Pi cool
    "missing_level": 0,           # 0 ok, 1 = 30 s alert, 2 = 1 min alert, 3 = fall (not seen 2 min)
    "missing_s": 0,               # seconds the locked person has not been seen
}
state_lock = threading.Lock()
latest_jpeg = [None]
VIEWERS = [0]                 # open video streams (no viewer -> no JPEG encoding)
jpeg_lock = threading.Lock()

# ------------------------------------------------------------------ EVENTS + SNAPSHOTS
EVENTS = collections.deque(maxlen=300)
SNAPS = collections.OrderedDict()
_ev_lock = threading.Lock()
_ev_id = [0]


def snapshot(img, box=None):
    """Store a JPEG (optionally cropped to box) and return its id."""
    if img is None:
        return None
    if box is not None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        px, py = int((x2 - x1) * 0.15), int((y2 - y1) * 0.1)
        x1, y1 = max(0, x1 - px), max(0, y1 - py)
        x2, y2 = min(w, x2 + px), min(h, y2 + py)
        if x2 - x1 > 20 and y2 - y1 > 20:
            img = img[y1:y2, x1:x2]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return None
    with _ev_lock:
        _ev_id[0] += 1
        sid = _ev_id[0]
        SNAPS[sid] = buf.tobytes()
        while len(SNAPS) > 40:
            SNAPS.popitem(last=False)
    return sid


def log_event(kind, text, img=None):
    """kind: info | ok | warn | alert | emotion"""
    with _ev_lock:
        _ev_id[0] += 1
        EVENTS.append({"id": _ev_id[0], "t": time.strftime("%H:%M:%S"),
                       "kind": kind, "text": text, "img": img})
    print(f"[event] {time.strftime('%H:%M:%S')} {kind}: {text}")

# ================================================================== MAP
# No LiDAR on this robot, so walls cannot be mapped.  The map shows what the
# robot CAN measure: its own path (wheel encoders), where people were seen
# (camera bearing + estimated distance), where it locked on, lost the person,
# and where falls happened.  Distances are calibrated on the dashboard.
map_lock = threading.Lock()


class Odometry:
    """Re-integrates the ESP32 pose on the Pi so it can be calibrated live."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = None
        self.x = self.y = self.th = 0.0
        self.dist = 0.0
        self.path = collections.deque(maxlen=6000)   # (t, x, y)
        self.marks = collections.deque(maxlen=800)   # dicts
        self.path.append((time.time(), 0.0, 0.0))

    def update(self, fx, fy, fyaw_deg):
        if self.prev is None:
            self.prev = (fx, fy, fyaw_deg)
            return
        px, py, pyaw = self.prev
        self.prev = (fx, fy, fyaw_deg)
        dx, dy = fx - px, fy - py
        d = math.hypot(dx, dy)
        if d > 0.5:                       # ESP32 restarted / glitch: skip the jump
            return
        h = math.radians(pyaw)
        if math.cos(h) * dx + math.sin(h) * dy < 0:
            d = -d
        dyaw = (fyaw_deg - pyaw + 180.0) % 360.0 - 180.0
        d *= SETTINGS["odom_scale"]
        dth = math.radians(dyaw) * SETTINGS["yaw_scale"]
        self.x += d * math.cos(self.th + dth / 2)
        self.y += d * math.sin(self.th + dth / 2)
        self.th = (self.th + dth + math.pi) % (2 * math.pi) - math.pi
        self.dist += abs(d)
        lt, lx, ly = self.path[-1]
        if math.hypot(self.x - lx, self.y - ly) >= 0.02:
            self.path.append((time.time(), round(self.x, 3), round(self.y, 3)))


ODOM = Odometry()
LAST_PERSON = [None]          # (time, x, y) of the latest person estimate
ENC_OK = [False]              # True once the wheel encoders have reported movement
MOTION = [99.0]               # how much the camera picture changed since the last frame


def update_map(wx, wy, yaw_deg, dist_m=None):
    with map_lock:
        d0 = ODOM.dist
        ODOM.update(wx, wy, yaw_deg)
        if ODOM.dist - d0 > 0.002:
            ENC_OK[0] = True
        x, y, th = ODOM.x, ODOM.y, ODOM.th
    with state_lock:
        state.update(x=round(x, 2), y=round(y, 2), yaw=round(math.degrees(th), 1))


def reset_map():
    with map_lock:
        ODOM.reset()
    with state_lock:
        state.update(x=0.0, y=0.0, yaw=0.0)


def person_world(lm, w, h):
    """Estimate where the person stands (map coordinates) from shoulder width + torso length."""
    dist = person_distance(lm, w, h)
    if dist is None or not 0.3 < dist < 8.0:
        return None
    P = PoseLM
    f_px = (h / 2) / math.tan(math.radians(CONFIG["cam_vfov_deg"] / 2))
    cx = (lm[P.LEFT_SHOULDER].x + lm[P.RIGHT_SHOULDER].x) / 2 * w
    bearing = -math.atan2(cx - w / 2, f_px)           # left of centre = +ve
    with map_lock:
        x, y, th = ODOM.x, ODOM.y, ODOM.th
    return (x + dist * math.cos(th + bearing), y + dist * math.sin(th + bearing))


def map_mark(kind, at_person=True):
    """kind: seen | lock | found | lost | fall | up | unlock"""
    with map_lock:
        x, y = ODOM.x, ODOM.y
        lp = LAST_PERSON[0]
        if at_person and lp and time.time() - lp[0] < 3.0 and kind not in ("lost", "unlock"):
            x, y = lp[1], lp[2]
        if kind == "obstacle":                       # just in front of the robot
            x, y = x + 0.15 * math.cos(ODOM.th), y + 0.15 * math.sin(ODOM.th)
        ODOM.marks.append({"t": time.strftime("%H:%M:%S"), "k": kind,
                           "x": round(x, 2), "y": round(y, 2)})


# ================================================================== SERIAL
class MotorLink:
    """Serial link to the ESP32: sends drive commands, reads telemetry."""

    def __init__(self):
        self.ser = None
        self.proto = CONFIG["protocol"]
        self.wlock = threading.Lock()
        self.last_dir = None
        self.last_dir_t = 0.0
        self.pulse_until = None
        self.rest_until = 0.0
        self.last_telem = 0.0
        self.last_light = None
        self.last_light_t = 0.0
        self.brownout_t = 0.0         # last time the ESP32 restarted from a power dip
        self.batt_t = 0.0
        self.cur_lr = (0, 0)          # last wheel command sent
        port = CONFIG["serial_port"]
        if not HAVE_SERIAL:
            print("[serial] pyserial missing - drive commands will be logged only")
            return
        if port == "auto":
            port = self._autodetect()
        self.port = port
        if not port:
            self._status("no serial port found")
            return
        try:
            self.ser = serial.Serial(port, CONFIG["serial_baud"], timeout=0.1)
        except Exception as e:
            print(f"[serial] could not open {port}: {e}")
            hint = " (add user to dialout group and re-login)" if "ermission" in str(e) else ""
            self._status(f"cannot open {port}: {e}{hint}")
            return
        if self.proto == "auto":
            self.proto = "orby" if self._probe() else "cmd"
        if self.proto == "orby":
            self.apply_inversion()
        with state_lock:
            state["protocol"] = self.proto
        print(f"[serial] connected on {port}  (protocol: {self.proto})")
        if self.proto == "cmd":
            self.recheck()
        self._status(f"{port} open ({self.proto} firmware), waiting for ESP32 data")
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._ticker, daemon=True).start()

    def apply_inversion(self):
        """Tell the ORBY firmware which motors to reverse (keeps odometry correct)."""
        if self.proto == "orby":
            self._write("I,%d,%d" % (int(SETTINGS["invert_left"]), int(SETTINGS["invert_right"])))

    def _probe(self):
        """True if the ORBY firmware answers 'P' with 'OK ORBY'."""
        try:
            time.sleep(0.3)
            self.ser.reset_input_buffer()
            for _ in range(5):
                self.ser.write(b"P\n")
                t0 = time.time()
                while time.time() - t0 < 0.6:
                    line = self.ser.readline().decode("utf-8", errors="ignore")
                    if "OK ORBY" in line:
                        self._fw_info(line)
                        return True
        except Exception as e:
            print("[serial] probe failed:", e)
        return False

    def _fw_info(self, line):
        """Remember what the ESP32 says about itself (firmware version, light strip)."""
        line = line.strip()
        info = "old ORBY firmware (no light support) - upload the new orby_firmware.ino"
        if " v3" in line:
            kv = dict(p.split("=", 1) for p in line.split() if "=" in p)
            if kv.get("strip") == "nolib":
                info = ("firmware v3, but uploaded WITHOUT the Adafruit NeoPixel library - "
                        "install it and upload again")
            else:
                info = f"firmware v3 · strip on GPIO {kv.get('pin', '?')} · {kv.get('n', '?')} LEDs"
                if kv.get("sonar") == "yes":
                    info += " · ultrasonic sensor on"
                if kv.get("tof") == "yes":
                    info += " · laser distance sensor on"
                if kv.get("oled") == "yes":
                    info += " · OLED on"
                elif kv.get("oled") == "no":
                    info += " · OLED not found (check SDA 21 / SCL 47)"
        with state_lock:
            state["fw_info"] = info

    def _status(self, s):
        with state_lock:
            state["serial_status"] = s

    def _autodetect(self):
        try:
            for p in list_ports.comports():
                if any(k in p.device for k in ("ttyUSB", "ttyACM")):
                    return p.device
        except Exception:
            pass
        for cand in ("/dev/ttyUSB0", "/dev/ttyACM0", "/dev/serial0"):
            if os.path.exists(cand):
                return cand
        print("[serial] no ESP32 port found")
        return None

    # ---- low level
    def _write(self, text):
        if self.ser:
            try:
                with self.wlock:
                    self.ser.write((text + "\n").encode())
            except Exception as e:
                print("[serial] write failed:", e)

    def _blocked(self):
        with state_lock:
            return state["obstacle"]

    def _dir(self, d):
        """'cmd' firmware: send one direction letter (re-sent every 0.25 s)."""
        if d == "F" and self._blocked():
            d = "S"
        now = time.time()
        if d != self.last_dir or now - self.last_dir_t > 0.25:
            self._write(f"CMD:{d}")
            self.last_dir, self.last_dir_t = d, now

    def _pulse(self, d):
        now = time.time()
        if self.pulse_until is None and now >= self.rest_until:
            self._dir(d)
            self.pulse_until = now + CONFIG["cmd_pulse_s"]
            self.rest_until = self.pulse_until + CONFIG["cmd_rest_s"]

    def recheck(self):
        """Ask again in a moment; the reader switches protocol if the ORBY firmware answers."""
        def later():
            for _ in range(3):
                time.sleep(1.0)
                if self.proto == "orby":
                    return
                self._write("P")
        threading.Thread(target=later, daemon=True).start()

    def _ticker(self):
        while True:
            if self.pulse_until is not None and time.time() >= self.pulse_until:
                self.pulse_until = None
                self._dir("S")
            time.sleep(0.02)

    # ---- public
    @staticmethod
    def _to_lr(cmd):
        """F/B/L/R,<spd> | D,<l>,<r> | S  ->  (left, right) PWM."""
        p = cmd.split(",")
        k = p[0][:1]
        try:
            if k == "D":
                return int(p[1]), int(p[2])
            s = int(p[1]) if len(p) > 1 else CONFIG["base_speed"]
        except (ValueError, IndexError):
            return 0, 0
        return {"F": (s, s), "B": (-s, -s), "L": (-s, s), "R": (s, -s)}.get(k, (0, 0))

    def send(self, cmd: str):
        with state_lock:
            state["last_drive"] = cmd
        l, r = self._to_lr(cmd)
        if SETTINGS["swap_sides"]:
            l, r = r, l
        if self._blocked() and l + r > 0:      # no forward motion into an obstacle
            l = r = 0
        self.cur_lr = (l, r)
        if self.proto == "orby":
            self._write("S" if l == 0 and r == 0 else f"D,{l},{r}")
            return
        # ---- old "cmd" firmware: letters only, no speed
        turn, fwd = l - r, (l + r) / 2
        if cmd[:1] in "FBLRS" and cmd[:1]:
            self.pulse_until = None
            letter = "S"
            if abs(turn) >= CONFIG["cmd_turn_th"]:
                letter = "R" if turn > 0 else "L"
            elif fwd > 0:
                letter = "F"
            elif fwd < 0:
                letter = "B"
            self._dir(letter)
        elif abs(turn) >= CONFIG["cmd_turn_th"]:
            self._pulse("R" if turn > 0 else "L")
        elif self.pulse_until is None:
            self._dir("F" if fwd >= CONFIG["cmd_fwd_th"] else "S")

    def stop(self):
        self.send("S")

    def face(self, face, gaze, txt):
        """OLED on the ESP32: animated eyes + one status line (sent on change / every 2 s)."""
        if self.proto != "orby":
            return
        txt = "".join(ch for ch in txt if 32 <= ord(ch) < 127)[:21]
        msg = f"E,{face},{int(gaze)},{txt}"
        now = time.time()
        if msg != getattr(self, "last_face", None) or now - getattr(self, "last_face_t", 0) > 2.0:
            self._write(msg)
            self.last_face, self.last_face_t = msg, now

    def light(self, code, low, bright=50):
        """Status light on the ESP32 NeoPixel strip (resent every second)."""
        if self.proto != "orby":
            return
        msg = f"C,{code},{int(bool(low))},{int(bright)}"
        now = time.time()
        if msg != self.last_light or now - self.last_light_t > 1.0:
            self._write(msg)
            self.last_light, self.last_light_t = msg, now

    # ---- telemetry:  "x,y,yaw_deg,distance_m"
    def _reader(self):
        while True:
            try:
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            except Exception:
                time.sleep(0.2)
                continue
            if not line or line.startswith("CMD:"):
                continue
            if "OK ORBY" in line and self.proto != "orby":    # ORBY firmware after all
                self.proto = "orby"
                with state_lock:
                    state["protocol"] = "orby"
                self.apply_inversion()
                print("[serial] ORBY firmware detected - switched protocol to orby")
            if line.startswith("BAT,"):                       # battery volts (optional divider)
                try:
                    v = float(line[4:])
                    self.batt_t = time.time()
                    with state_lock:
                        state["batt_v"] = round(v, 2)
                except ValueError:
                    pass
                continue
            if "OK ORBY ready" in line:                       # the ESP32 has (re)started
                self.apply_inversion()                        # it forgets motor directions
                self.last_light = None                        # resend the light state
                reason = line.split("reset=")[-1].strip() if "reset=" in line else "?"
                if reason == "BROWNOUT":
                    self.brownout_t = time.time()
                    log_event("warn", "Motor controller restarted because the battery voltage "
                                      "dipped (brown-out). Charge the battery, or check the "
                                      "battery wiring to the motor driver.")
                elif reason not in ("POWERON", "?"):
                    log_event("info", f"Motor controller restarted (reason: {reason})")
                continue
            if line.startswith("OK") or line.startswith("ENC"):   # replies, not telemetry
                if "OK ORBY" in line:
                    self._fw_info(line)
                continue
            with state_lock:
                state["last_raw"] = line[:80]
                state["lines_rx"] += 1
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
            if len(nums) < 4:
                continue
            try:
                x, y, yaw, d = (float(v) for v in nums[:4])
            except ValueError:
                continue
            if SETTINGS["swap_sides"]:          # firmware's left is really the right
                y, yaw = -y, -yaw
            self.last_telem = time.time()
            has_dist = d > 0.02                  # firmware sends -1 when there is no sensor
            near = has_dist and d < CONFIG["obstacle_stop_m"]
            with state_lock:
                state.update(x=round(x, 2), y=round(y, 2), yaw=round(yaw, 1),
                             dist=round(d, 2) if has_dist else None, obstacle=near,
                             has_dist=has_dist)
            update_map(x, y, yaw, d if has_dist else None)
            if near and (self.last_dir == "F" or self.proto == "orby"):
                if self.proto == "cmd":
                    self._dir("S")
                else:
                    with state_lock:
                        moving_fwd = state["last_drive"][:1] in ("F", "D")
                    if moving_fwd:
                        self._write("S")


motors = MotorLink()


# ================================================================== CAMERA
class Camera:
    """Tries, in order: picamera2 -> rpicam-vid pipe -> USB (OpenCV)."""

    def __init__(self):
        self.kind = None
        self.cap = None
        self.picam = None
        self.proc = None
        self._latest = None
        self._lock = threading.Lock()
        src = CONFIG["cam_source"]
        w, h = CONFIG["capture_w"], CONFIG["capture_h"]
        if src in ("auto", "picam"):
            try:
                from picamera2 import Picamera2
                self.picam = Picamera2()
                cfg = self.picam.create_preview_configuration(
                    main={"size": (w, h), "format": "RGB888"})
                self.picam.configure(cfg)
                self.picam.start()
                time.sleep(1.0)
                self.kind = "picam"
                print("[camera] Pi Camera started (picamera2)")
                return
            except Exception as e:
                print("[camera] picamera2 unavailable:", e)
        if src in ("auto", "picam", "rpicam"):
            if self._start_rpicam(w, h):
                return
        idx = int(src) if str(src).isdigit() else 0
        self.cap = cv2.VideoCapture(idx)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.kind = "usb"
        print(f"[camera] USB camera index {idx} (opened={self.cap.isOpened()})")

    def _start_rpicam(self, w, h):
        """Pi Camera through the rpicam-vid command (works from any Python)."""
        import shutil
        import subprocess
        exe = shutil.which("rpicam-vid") or shutil.which("libcamera-vid")
        if not exe:
            return False
        try:
            args = [exe, "-t", "0", "-n", "--codec", "mjpeg", "--width", str(w),
                    "--height", str(h), "--framerate", str(CONFIG["capture_fps"]), "-o", "-"]
            if CONFIG.get("noir_tuning"):
                for tf in ("/usr/share/libcamera/ipa/rpi/vc4/imx219_noir.json",
                           "/usr/share/libcamera/ipa/rpi/pisp/imx219_noir.json"):
                    if os.path.exists(tf):
                        args += ["--tuning-file", tf]
                        print("[camera] using NoIR tuning", tf)
                        break
            self.proc = subprocess.Popen(args,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        except Exception as e:
            print("[camera] rpicam-vid failed:", e)
            return False
        threading.Thread(target=self._pump, daemon=True).start()
        t0 = time.time()
        while time.time() - t0 < 6:
            with self._lock:
                if self._latest is not None:
                    self.kind = "rpicam"
                    print(f"[camera] Pi Camera started ({os.path.basename(exe)} pipe)")
                    return True
            time.sleep(0.1)
        print("[camera] rpicam-vid produced no frames")
        try:
            self.proc.kill()
        except Exception:
            pass
        return False

    def _pump(self):
        buf = b""
        while True:
            chunk = self.proc.stdout.read(65536)
            if not chunk:
                break
            buf += chunk
            while True:
                a = buf.find(b"\xff\xd8")
                b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                if a < 0 or b < 0:
                    break
                jpg = buf[a:b + 2]
                buf = buf[b + 2:]
                with self._lock:
                    self._latest = jpg
            if len(buf) > 4_000_000:
                buf = b""

    def read(self):
        if self.kind == "picam":
            frame = self.picam.capture_array()
            return True, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if self.kind == "rpicam":
            with self._lock:
                jpg = self._latest
            if jpg is None:
                return False, None
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            time.sleep(0.02)
            return img is not None, img
        return self.cap.read()


# ================================================================== VISION HELPERS
if HAVE_MP:
    mp_pose = mp.solutions.pose
    mp_face = mp.solutions.face_mesh
    mp_draw = mp.solutions.drawing_utils

PoseLM = mp_pose.PoseLandmark if HAVE_MP else None


def torso_angle_deg(lm):
    """Angle of the shoulder->hip axis from vertical (0=upright, 90=lying)."""
    sx = (lm[PoseLM.LEFT_SHOULDER].x + lm[PoseLM.RIGHT_SHOULDER].x) / 2
    sy = (lm[PoseLM.LEFT_SHOULDER].y + lm[PoseLM.RIGHT_SHOULDER].y) / 2
    hx = (lm[PoseLM.LEFT_HIP].x + lm[PoseLM.RIGHT_HIP].x) / 2
    hy = (lm[PoseLM.LEFT_HIP].y + lm[PoseLM.RIGHT_HIP].y) / 2
    dx, dy = hx - sx, hy - sy
    ang = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
    return ang, (hx, hy)


class FallDetector:
    """Fall = a FAST DROP of the body followed by LYING STILL for T seconds.

    1. Drop: the body centre (between shoulders and hips) goes down by more
       than `fall_drop` of the person's own body height within `fall_drop_s`
       seconds.  Measured against body height, so it works at any distance
       and does not depend on two consecutive frames (the camera only gives
       ~6 frames per second).
    2. Down: any of - torso tilted more than 60 deg from vertical, body box
       wider than tall, or head at/below hip level.
    3. Confirmed if the person stays down for `fall_confirm_s`.
    Also: a fast drop and then the person vanishes from the bottom of the
    picture (fell out of view of the low camera) -> fall after the same time
    unless they reappear upright.
    Sitting down (drop, but upright) and lying down slowly (no fast drop) are
    not falls.
    """

    def __init__(self, c):
        self.c = c
        self.hist = collections.deque()      # (t, centre_y, body_height)
        self.down_since = None
        self.drop_t = None
        self.gone_since = None
        self.fallen = False
        self.reason = ""
        self.votes = collections.deque(maxlen=self.c["fall_vote"][1])
        self.heights = collections.deque()   # (t, body height): standing height reference

    def watching(self, now):
        """True while a possible fall is being checked (worth extra effort to see the person)."""
        return (self.drop_t is not None and now - self.drop_t < 4.0) or self.down_since is not None \
            or self.gone_since is not None

    def _metrics(self, lm):
        P = PoseLM
        mv = self.c["min_visibility"]
        ls, rs, lh, rh, nose = (lm[P.LEFT_SHOULDER], lm[P.RIGHT_SHOULDER], lm[P.LEFT_HIP],
                                lm[P.RIGHT_HIP], lm[P.NOSE])
        sh = min(ls.visibility, rs.visibility) > mv
        hp = min(lh.visibility, rh.visibility) > mv
        if not sh and not hp:
            return None
        pts = [p for p in lm if p.visibility > mv]
        xs, ys = [p.x for p in pts], [p.y for p in pts]
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        sy = (ls.y + rs.y) / 2 if sh else None
        hy = (lh.y + rh.y) / 2 if hp else None
        cy = (sy + hy) / 2 if sh and hp else (sy if sh else hy)
        ang = torso_angle_deg(lm)[0] if sh and hp else None
        down = (ang is not None and ang > self.c["torso_angle_th"]) \
            or (bh > 0 and bw / bh > self.c["fall_box_ratio"] and len(pts) >= 8) \
            or (hp and nose.visibility > mv and nose.y >= hy - 0.02)
        return cy, max(bh, 0.05), down, ang

    def _publish(self):
        with state_lock:
            state["fall"] = self.fallen
            state["fall_pending"] = self.down_since is not None and not self.fallen

    def update(self, lm, now):
        c = self.c
        m = self._metrics(lm) if lm is not None else None
        if m is None:                                  # person not visible
            if self.drop_t and now - self.drop_t < 2.0 and self.gone_since is None:
                self.gone_since = now                  # dropped, then left the picture
            if self.gone_since and not self.fallen and \
                    now - self.gone_since >= c["fall_confirm_s"] + 1.0:
                self.fallen, self.reason = True, "dropped out of view and did not get up"
            if self.gone_since:
                self.down_since = self.down_since or self.gone_since
            self._publish()
            return
        cy, bh, down_now, ang = m
        self.votes.append(down_now)
        need = self.c["fall_vote"][0]
        down = sum(self.votes) >= min(need, len(self.votes))            # lying in most recent frames
        up = (len(self.votes) - sum(self.votes)) >= min(need, len(self.votes))
        self.gone_since = None
        self.hist.append((now, cy, bh))
        while self.hist and now - self.hist[0][0] > c["fall_drop_s"]:
            self.hist.popleft()
        self.heights.append((now, bh))
        while self.heights and now - self.heights[0][0] > 5.0:
            self.heights.popleft()
        ref_h = max(q[1] for q in self.heights)          # standing height (shrinks when lying)
        top = min(self.hist, key=lambda q: q[1])          # highest body position recently
        if (cy - top[1]) / max(ref_h, 0.05) > c["fall_drop"]:
            self.drop_t = now
        recent_drop = self.drop_t is not None and now - self.drop_t < c["fall_window_s"]
        if down and (recent_drop or self.down_since is not None):
            if self.down_since is None:
                self.down_since = now
            if now - self.down_since >= c["fall_confirm_s"] and not self.fallen:
                self.fallen, self.reason = True, "fast drop, then lying still"
        elif up:
            self.down_since = None
            self.fallen = False
            if not recent_drop:
                self.drop_t = None
        self._publish()


class EmotionDetector:
    """Emotion from Face Mesh geometry, measured as CHANGE from the person's own
    neutral face (report sec 3.10).  The neutral baseline is the running median
    of their recent face measurements (people look neutral most of the time),
    or is set explicitly with the dashboard's "Calibrate neutral face" button.

    Features (all divided by the distance between the outer eye corners, and
    measured after levelling the eyes, so head size and tilt do not matter):
      mw  mouth width            -> wider when smiling
      cl  lip-corner lift        -> up when smiling, down when sad
      mo  mouth opening          -> open when surprised
      br  eyebrow height         -> up when surprised, down when angry
      bi  inner-eyebrow gap      -> narrower when frowning (angry)
    """
    I = dict(lc=61, rc=291, ul=13, ll=14, le=33, re=263, lb=105, rb=334,
             let=159, ret=386, lbi=55, rbi=285)

    def __init__(self, c):
        self.c = c
        self.hist = collections.deque(maxlen=c["emotion_smooth_frames"])
        self.samples = collections.deque(maxlen=150)
        self.frozen = None             # baseline set by "calibrate"
        self.calib_left = 0
        self.calib_buf = []

    def calibrate(self):
        self.calib_left = self.c["emo_baseline_n"]
        self.calib_buf = []

    def reset(self):
        self.samples.clear()
        self.hist.clear()
        self.frozen = None

    def features(self, lm, w, h):
        P = {k: np.array([lm[i].x * w, lm[i].y * h]) for k, i in self.I.items()}
        eye_v = P["re"] - P["le"]
        iod = float(np.hypot(*eye_v)) + 1e-6
        ang = math.atan2(eye_v[1], eye_v[0])
        cs, sn = math.cos(-ang), math.sin(-ang)
        mid = (P["re"] + P["le"]) / 2
        R = {k: np.array([cs * (v[0] - mid[0]) - sn * (v[1] - mid[1]),
                          sn * (v[0] - mid[0]) + cs * (v[1] - mid[1])]) / iod
             for k, v in P.items()}
        lip_cy = (R["ul"][1] + R["ll"][1]) / 2
        return {
            "mw": float(np.hypot(*(R["rc"] - R["lc"]))),
            "cl": float(lip_cy - (R["lc"][1] + R["rc"][1]) / 2),
            "mo": float(R["ll"][1] - R["ul"][1]),
            "br": float(((R["let"][1] - R["lb"][1]) + (R["ret"][1] - R["rb"][1])) / 2),
            "bi": float(np.hypot(*(R["rbi"] - R["lbi"]))),
        }

    def baseline(self):
        if self.frozen is not None:
            return self.frozen
        if len(self.samples) < self.c["emo_baseline_n"]:
            return None
        return {k: float(np.median([s[k] for s in self.samples])) for k in self.samples[0]}

    def classify(self, lm, w=1.0, h=1.0):
        c = self.c
        f = self.features(lm, w, h)
        if self.calib_left > 0:
            self.calib_buf.append(f)
            self.calib_left -= 1
            if self.calib_left == 0:
                self.frozen = {k: float(np.median([s[k] for s in self.calib_buf]))
                               for k in f}
                self.hist.clear()
                log_event("info", "Neutral face calibrated — emotion detection tuned to this person")
            return "Calibrating…"
        self.samples.append(f)
        base = self.baseline()
        if base is None:
            return "Learning face…"
        mw = f["mw"] / max(base["mw"], 1e-6)
        dcl = f["cl"] - base["cl"]
        dmo = f["mo"] - base["mo"]
        br = f["br"] / max(base["br"], 1e-6)
        bi = f["bi"] / max(base["bi"], 1e-6)
        if dmo > c["emo_surp_mo"] and br > c["emo_surp_br"]:
            e = "Surprised"
        elif mw > c["emo_happy_mw"] or (dcl > c["emo_happy_cl"] and mw > 1.02):
            e = "Happy"
        elif bi < c["emo_angry_bi"] and br < c["emo_angry_br"]:
            e = "Angry"
        elif dcl < c["emo_sad_cl"] and mw < 1.03:
            e = "Sad"
        else:
            e = "Neutral"
        self.hist.append(e)
        return collections.Counter(self.hist).most_common(1)[0][0]


class BlendshapeEmotion:
    """Emotion from MediaPipe Face Landmarker *blendshapes*: 52 scores (0..1),
    one per facial movement (smile, brow lowered, jaw open, nose wrinkled ...).
    These come from a model trained on real faces, so they are far more
    reliable than distances between landmarks.

    Each emotion is a weighted mix of the movements that define it (Ekman's
    facial action units), measured as the RISE above this person's own
    neutral face, smoothed over time, and only accepted when it wins several
    times in a row.
    """
    NAMES = ("Happy", "Surprised", "Angry", "Sad", "Fear", "Disgust")

    def __init__(self, c, model_path):
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.IMAGE, num_faces=1,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5)
        self.det = mp_vision.FaceLandmarker.create_from_options(opts)
        self.c = c
        self.samples = collections.deque(maxlen=200)
        self.frozen = None
        self.calib_left = 0
        self.calib_buf = []
        self.reset()

    def reset(self):
        self.samples.clear()
        self.frozen = None
        self.ema = None
        self.label = "Neutral"
        self.cand, self.cand_n = None, 0
        self.recent = collections.deque(maxlen=self.c["emo_vote"][1])

    def calibrate(self):
        self.calib_left = self.c["emo_baseline_n"]
        self.calib_buf = []

    @staticmethod
    def composites(b):
        g = lambda k: b.get(k, 0.0)
        avg = lambda k: (g(k + "Left") + g(k + "Right")) / 2
        smile, frown = avg("mouthSmile"), avg("mouthFrown")
        brow_down, brow_outer, brow_inner = avg("browDown"), avg("browOuterUp"), g("browInnerUp")
        eye_wide, eye_squint, cheek = avg("eyeWide"), avg("eyeSquint"), avg("cheekSquint")
        jaw, sneer, upper = g("jawOpen"), avg("noseSneer"), avg("mouthUpperUp")
        press, stretch, chin = avg("mouthPress"), avg("mouthStretch"), g("mouthShrugLower")
        return {
            "Happy":     0.75 * smile + 0.25 * cheek,                                   # AU6+12
            "Surprised": 0.35 * max(brow_inner, brow_outer) + 0.35 * jaw + 0.30 * eye_wide,  # AU1+2+5+26
            "Angry":     0.55 * brow_down + 0.25 * eye_squint + 0.20 * max(press, sneer),   # AU4+7+24
            "Sad":       0.55 * frown + 0.25 * max(0.0, brow_inner - brow_outer) + 0.20 * chin,  # AU1+15+17
            "Fear":      0.35 * brow_inner + 0.35 * eye_wide + 0.30 * stretch,          # AU1+5+20
            "Disgust":   0.60 * sneer + 0.40 * upper,                                   # AU9+10
        }

    def process(self, rgb):
        """-> (label, strength %, {emotion: % of its threshold}) or None if no face."""
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.det.detect(img)
        if not res.face_blendshapes:
            return None
        comp = self.composites({cat.category_name: cat.score for cat in res.face_blendshapes[0]})
        c = self.c
        if self.calib_left > 0:
            self.calib_buf.append(comp)
            self.calib_left -= 1
            if self.calib_left == 0:
                self.frozen = {k: float(np.median([x[k] for x in self.calib_buf])) for k in comp}
                self.ema, self.label = None, "Neutral"
                log_event("info", "Neutral face calibrated — emotion detection tuned to this person")
            return "Calibrating…", None, {}
        self.samples.append(comp)
        if self.frozen is not None:
            base = self.frozen
        elif len(self.samples) >= c["emo_baseline_n"]:
            base = {k: float(np.percentile([x[k] for x in self.samples], c["emo_base_pct"]))
                    for k in comp}
        else:
            return "Learning face…", None, {}
        rise = {k: max(0.0, comp[k] - base[k]) for k in comp}
        a = c["emo_ema"]
        self.ema = rise if self.ema is None else {k: a * rise[k] + (1 - a) * self.ema[k] for k in rise}
        th = c["emo_th"]
        ratio = {k: self.ema[k] / th[k] for k in self.NAMES}
        if ratio["Happy"] >= 1.0:      # a real smile also squints the eyes and moves the brows
            for k in ("Angry", "Sad", "Fear", "Disgust"):
                ratio[k] *= 0.5
        best = max(ratio, key=ratio.get)
        new = best if ratio[best] >= 1.0 else "Neutral"
        # vote over the last readings: one odd frame can no longer change the label
        self.recent.append(new)
        need = c["emo_vote"][0]
        winner, count = collections.Counter(self.recent).most_common(1)[0]
        if count >= need and winner != self.label:
            self.label = winner
        top = max(ratio.values())
        if self.label == "Neutral":
            strength = 50 + 50 * (1 - min(1.0, top))
        else:
            strength = 50 + 50 * min(1.0, max(0.0, ratio[self.label] - 1.0))
        scores = {k: int(min(150, round(v * 100))) for k, v in ratio.items()}
        return self.label, int(strength), scores


class EmotionThread(threading.Thread):
    """Runs the face model on a cropped face in the background so the main
    camera loop (pose, fall, following) is not slowed down."""

    def __init__(self, c):
        super().__init__(daemon=True)
        self.c = c
        self.geo = EmotionDetector(c)          # fallback: face geometry
        self.bs = None
        self.face = None
        path = c["emo_model"]
        if HAVE_MP and os.path.exists(path):
            try:
                self.bs = BlendshapeEmotion(c, path)
                print("[emotion] Face Landmarker blendshapes loaded")
            except Exception as e:
                print("[emotion] Face Landmarker failed (%s) - using face geometry" % e)
        elif HAVE_MP:
            print("[emotion] models/face_landmarker.task missing - using face geometry "
                  "(run ./install.sh to download the better model)")
        if self.bs is None and HAVE_MP:
            self.face = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=False,
                                         min_detection_confidence=0.5,
                                         min_tracking_confidence=0.5)
        with state_lock:
            state["emo_engine"] = ("blendshapes (52 facial movements)" if self.bs
                                   else "face geometry (basic)")
        self.cv = threading.Condition()
        self.job = None
        self.calib_req = False
        self.reset_req = False
        self.last_face = 0.0

    def submit(self, crop_rgb, note=None):
        with self.cv:
            self.job = (crop_rgb, note)
            self.cv.notify()

    def calibrate(self):
        self.calib_req = True

    def reset(self):
        self.reset_req = True

    def _no_face(self, note):
        if time.time() - self.last_face > 1.5:            # keep the label over short gaps
            with state_lock:
                state.update(emotion=note or "—", emo_conf=None, emo_scores={})

    def run(self):
        while True:
            with self.cv:
                while self.job is None:
                    self.cv.wait()
                (img, note), self.job = self.job, None
            if self.reset_req:
                self.geo.reset()
                if self.bs:
                    self.bs.reset()
                self.reset_req = False
            if self.calib_req:
                (self.bs or self.geo).calibrate()
                self.calib_req = False
            if img is None:
                self._no_face(note)
                continue
            img = enhance_face(img)
            try:
                if self.bs:
                    r = self.bs.process(img)
                else:
                    res = self.face.process(img)
                    r = None
                    if res.multi_face_landmarks:
                        hh, ww = img.shape[:2]
                        r = (self.geo.classify(res.multi_face_landmarks[0].landmark, ww, hh), None, {})
            except Exception as e:
                print("[emotion] error:", e)
                continue
            if r is None:
                self._no_face(None)
                continue
            self.last_face = time.time()
            with state_lock:
                state.update(emotion=r[0], emo_conf=r[1], emo_scores=r[2])


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def enhance_face(rgb):
    """Even out lighting on the face (the NoIR camera gives flat, washed-out faces):
    contrast is boosted on brightness only, colours are kept."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def face_crop(full, lm):
    """Crop the face from the full-resolution BGR frame using the pose landmarks.
    Returns (rgb_crop, None) or (None, reason) when the face is not usable."""
    H, W = full.shape[:2]
    if lm is None:      # no body found: the face may fill the frame (person very close)
        small = cv2.resize(full, (480, int(480 * H / W)))
        return cv2.cvtColor(small, cv2.COLOR_BGR2RGB), None
    P = PoseLM
    nose, le, re_ = lm[P.NOSE], lm[P.LEFT_EYE], lm[P.RIGHT_EYE]
    lear, rear = lm[P.LEFT_EAR], lm[P.RIGHT_EAR]
    if min(nose.visibility, le.visibility, re_.visibility) < 0.5:
        return None, "Face not visible"
    if min(lear.visibility, rear.visibility) > 0.5:
        lo, hi = sorted((lear.x, rear.x))
        span = hi - lo
        if span > 0 and not (lo + 0.12 * span < nose.x < hi - 0.12 * span):
            return None, "Face turned away"
        face_w = span * W
    else:
        face_w = abs(le.x - re_.x) * W * 2.3
    face_w = max(face_w, abs(le.x - re_.x) * W * 2.0)
    if face_w < CONFIG["emo_min_face_px"]:
        return None, "Too far for emotion"
    cx = (le.x + re_.x) / 2 * W
    cy = (le.y + re_.y) / 2 * H + 0.25 * face_w
    half = face_w * 0.95
    x1, y1 = int(max(0, cx - half)), int(max(0, cy - half))
    x2, y2 = int(min(W, cx + half)), int(min(H, cy + half))
    if x2 - x1 < 24 or y2 - y1 < 24:
        return None, "Face not visible"
    crop = full[y1:y2, x1:x2]
    if crop.shape[1] < 192:
        crop = cv2.resize(crop, (192, int(192 * crop.shape[0] / crop.shape[1])),
                          interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), None


# ================================================================== PERSON
def person_box(lm, w, h):
    xs = [p.x for p in lm if p.visibility > 0.3]
    ys = [p.y for p in lm if p.visibility > 0.3]
    if len(xs) < 4:
        return None
    return (max(0, min(xs) * w), max(0, min(ys) * h), min(w, max(xs) * w), min(h, max(ys) * h))


def person_distance(lm, w, h):
    """Distance to the person (m) from shoulder width AND torso length.
    The smaller estimate is used: turning sideways shrinks the shoulders
    but not the torso, bending shrinks the torso but not the shoulders."""
    P = PoseLM
    mv = CONFIG["person_min_vis"]
    f = (h / 2) / math.tan(math.radians(CONFIG["cam_vfov_deg"] / 2))
    ls, rs, lh, rh = lm[P.LEFT_SHOULDER], lm[P.RIGHT_SHOULDER], lm[P.LEFT_HIP], lm[P.RIGHT_HIP]
    est = []
    if min(ls.visibility, rs.visibility) > mv:
        sw = math.hypot((ls.x - rs.x) * w, (ls.y - rs.y) * h)
        if sw > 8:
            est.append(CONFIG["shoulder_w_m"] * f / sw)
        if min(lh.visibility, rh.visibility) > mv:
            tl = math.hypot((ls.x + rs.x - lh.x - rh.x) / 2 * w, (ls.y + rs.y - lh.y - rh.y) / 2 * h)
            if tl > 8:
                est.append(CONFIG["torso_len_m"] * f / tl)
    if not est:
        return None
    d = min(est)
    return d if 0.2 < d < 10 else None


class PersonTracker:
    """Turns raw per-frame pose results into a stable "person in view":
      - rejects weak or tiny detections (MediaPipe sometimes "finds" a person
        in furniture, or keeps tracking after the person has left)
      - a person must be seen a few frames in a row to appear, and missed a
        few frames in a row to disappear (no flicker)
      - smooths the position, sideways speed and distance used for following
    """

    def __init__(self, c):
        self.c = c
        self.reset()

    def reset(self):
        self.hits, self.miss = 0, 99
        self.present = False
        self.fresh = False
        self.box = None
        self.cx = None
        self.vx = 0.0
        self.dist = None
        self.t = None
        self.jumped = False

    def hold(self):
        """Unreliable frame (robot turning / blurred): change nothing."""
        self.fresh = False
        self.jumped = False

    def upright(self, lm, w, h):
        """A NEW person must look like a standing/sitting human: head above the
        shoulders, hips below them, sensible shoulder/torso proportions.
        (Rejects shapes the model "sees" in cushions and curtains.)"""
        P = PoseLM
        mv = self.c["person_min_vis"]
        ls, rs, lh, rh, nose = (lm[P.LEFT_SHOULDER], lm[P.RIGHT_SHOULDER], lm[P.LEFT_HIP],
                                lm[P.RIGHT_HIP], lm[P.NOSE])
        sh_y = (ls.y + rs.y) / 2 * h
        if nose.visibility > mv and nose.y * h > sh_y:
            return False
        if min(lh.visibility, rh.visibility) > mv:
            torso = (lh.y + rh.y) / 2 * h - sh_y
            sw = math.hypot((ls.x - rs.x) * w, (ls.y - rs.y) * h)
            if torso <= 4 or not 0.25 < sw / torso < 1.6:
                return False
        return True

    def valid_box(self, lm, w, h):
        if lm is None:
            return None
        P = PoseLM
        mv = self.c["person_min_vis"]
        core = (P.NOSE, P.LEFT_SHOULDER, P.RIGHT_SHOULDER, P.LEFT_HIP, P.RIGHT_HIP)
        seen = sum(lm[i].visibility > mv for i in core)
        shoulders = min(lm[P.LEFT_SHOULDER].visibility, lm[P.RIGHT_SHOULDER].visibility) > mv
        if shoulders and seen >= 3:
            if not self.present and not self.upright(lm, w, h):
                return None
            box = person_box(lm, w, h)
            if box is None:
                return None
            if (box[3] - box[1]) / h * 100 < self.c["person_min_h_pct"] or box[2] - box[0] < 0.03 * w:
                return None
            return box
        # very close: only the face is in the picture
        nose, le, re_ = lm[P.NOSE], lm[P.LEFT_EYE], lm[P.RIGHT_EYE]
        if min(nose.visibility, le.visibility, re_.visibility) > 0.8 and abs(le.x - re_.x) > 0.06:
            s = abs(le.x - re_.x) * w * 2.5
            cx, cy = nose.x * w, nose.y * h
            return (max(0, cx - s), max(0, cy - s), min(w, cx + s), min(h, cy + 1.6 * s))
        return None

    def update(self, lm, w, h, now):
        box = self.valid_box(lm, w, h)
        self.fresh = box is not None
        self.jumped = False
        if box is not None:
            self.hits += 1
            self.miss = 0
        else:
            self.miss += 1
            self.hits = 0
        if not self.present and self.hits >= self.c["person_confirm_frames"]:
            self.present = True
        if self.present and self.miss >= self.c["person_drop_frames"]:
            self.reset()
            return False
        if box is not None:
            cx = (box[0] + box[2]) / 2
            d = person_distance(lm, w, h)
            if self.cx is None or self.t is None or abs(cx - self.cx) > 0.3 * w:
                self.jumped = self.cx is not None              # maybe a different person
                self.cx, self.vx, self.dist = cx, 0.0, d      # new person / jump: no smoothing
            else:
                dt = max(now - self.t, 1e-3)
                self.vx = 0.6 * self.vx + 0.4 * (cx - self.cx) / dt
                self.cx = 0.5 * cx + 0.5 * self.cx
                self.dist = None if d is None else (d if self.dist is None else 0.6 * self.dist + 0.4 * d)
            self.box = box
            self.t = now
        return self.present


def _hist(hsv):
    hs = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    return hs / (hs.sum() + 1e-6), v / (v.sum() + 1e-6)


def appearance(frame, lm):
    """Clothing signature of a person: colours of the chest (hue + saturation,
    and brightness separately, which still works when the NoIR camera washes
    colours out) and, when visible, of the legs.  None if the shoulders are
    not visible."""
    if frame is None or lm is None:
        return None
    h, w = frame.shape[:2]
    P = PoseLM
    ls, rs = lm[P.LEFT_SHOULDER], lm[P.RIGHT_SHOULDER]
    if min(ls.visibility, rs.visibility) < 0.5:
        return None
    x1, x2 = sorted((ls.x * w, rs.x * w))
    sw = x2 - x1
    if sw < 14:
        return None
    top = max(ls.y, rs.y) * h + sw * 0.15
    bottom = top + sw * 0.9
    lh, rh = lm[P.LEFT_HIP], lm[P.RIGHT_HIP]
    hips = min(lh.visibility, rh.visibility) > 0.5
    if hips:
        bottom = min(bottom, min(lh.y, rh.y) * h)
    x1, x2 = int(max(0, x1 + sw * 0.1)), int(min(w, x2 - sw * 0.1))
    y1, y2 = int(max(0, top)), int(min(h, bottom))
    if x2 - x1 < 10 or y2 - y1 < 10:
        return None
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame[y1:y2, x1:x2], (5, 5), 0), cv2.COLOR_BGR2HSV)
    t, v = _hist(hsv)
    legs = None
    lk, rk = lm[P.LEFT_KNEE], lm[P.RIGHT_KNEE]
    if hips and min(lk.visibility, rk.visibility) > 0.5:
        hy, ky = max(lh.y, rh.y) * h, min(lk.y, rk.y) * h
        lx1, lx2 = sorted((lh.x * w, rh.x * w))
        pad = (lx2 - lx1) * 0.1
        a1, a2 = int(max(0, lx1 - pad)), int(min(w, lx2 + pad))
        b1, b2 = int(max(0, hy + (ky - hy) * 0.15)), int(min(h, ky))
        if a2 - a1 >= 10 and b2 - b1 >= 10:
            legs = _hist(cv2.cvtColor(cv2.GaussianBlur(frame[b1:b2, a1:a2], (5, 5), 0),
                                      cv2.COLOR_BGR2HSV))[0]
    return {"t": t, "v": v, "l": legs}


def similarity(a, b):
    """0..1 (1 = same clothes), Bhattacharyya coefficient of the colour histograms."""
    if a is None or b is None:
        return 0.0
    bc = lambda p, q: float(np.sum(np.sqrt(p * q)))
    s, wsum = 0.5 * bc(a["t"], b["t"]) + 0.2 * bc(a["v"], b["v"]), 0.7
    if a["l"] is not None and b["l"] is not None:
        s += 0.3 * bc(a["l"], b["l"])
        wsum += 0.3
    return s / wsum


def sig_copy(s):
    return None if s is None else {k: (None if v is None else v.copy()) for k, v in s.items()}


def sig_blend(target, new, k=0.05):
    """Slowly adapt the stored signature to lighting changes."""
    out = {}
    for key, a in target.items():
        b = new.get(key)
        if a is None:
            out[key] = None if b is None else b.copy()
        elif b is None:
            out[key] = a
        else:
            out[key] = (1 - k) * a + k * b
    return out


def hand_raised(lm):
    if lm is None:
        return False
    P = PoseLM
    nose = lm[P.NOSE]
    for wr, el, sh in ((lm[P.LEFT_WRIST], lm[P.LEFT_ELBOW], lm[P.LEFT_SHOULDER]),
                       (lm[P.RIGHT_WRIST], lm[P.RIGHT_ELBOW], lm[P.RIGHT_SHOULDER])):
        if min(wr.visibility, el.visibility, nose.visibility) > 0.5 \
                and wr.y < nose.y - 0.05 and el.y < sh.y:
            return True
    return False


class StuckDetector:
    """Driving forward but not moving = the robot ran into something.
    Two independent signs (no distance sensor needed): the wheel encoders
    show no progress, or the camera picture stops changing."""

    def __init__(self, c):
        self.c = c
        self.reset()

    def reset(self):
        self.since = None
        self.hist = collections.deque()

    def update(self, now, driving):
        if not driving:
            self.reset()
            return False
        if self.since is None:
            self.since = now
        with map_lock:
            d = ODOM.dist
        self.hist.append((now, d, MOTION[0]))
        while len(self.hist) > 2 and now - self.hist[1][0] >= self.c["stuck_s"]:
            self.hist.popleft()
        if now - self.since < self.c["stuck_s"] + 0.3:         # still speeding up
            return False
        moved = d - self.hist[0][1]
        enc_stuck = ENC_OK[0] and moved < self.c["stuck_min_m"]
        cam_stuck = max(m for _, _, m in self.hist) < self.c["still_motion"]
        return enc_stuck or (cam_stuck and (not ENC_OK[0] or moved < 0.10))


def sonar_close():
    with state_lock:
        return state["has_dist"] and state["dist"] is not None and \
            state["dist"] < CONFIG["sonar_avoid_m"]


def draw_pose(img, lm):
    """Skeleton on the video (works for landmarks from a crop too)."""
    h, w = img.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) if p.visibility > 0.5 else None for p in lm]
    for a, b in mp_pose.POSE_CONNECTIONS:
        if pts[a] and pts[b]:
            cv2.line(img, pts[a], pts[b], (255, 255, 255), 2)
    for q in pts:
        if q:
            cv2.circle(img, q, 3, (0, 0, 255), -1)


class LM:
    __slots__ = ("x", "y", "visibility")

    def __init__(self, x, y, v):
        self.x, self.y, self.visibility = x, y, v


def pose_rotated(model, frame, pw):
    """Pose models are trained mostly on upright people. A person lying on the floor
    looks upright in a picture turned by 90 degrees - try both directions and map
    the landmarks back to the normal picture."""
    best, best_v = None, 0.0
    for rot, back in ((cv2.ROTATE_90_CLOCKWISE, lambda p: (p.y, 1.0 - p.x)),
                      (cv2.ROTATE_90_COUNTERCLOCKWISE, lambda p: (1.0 - p.y, p.x))):
        r = cv2.rotate(frame, rot)
        rh, rw = r.shape[:2]
        small = cv2.cvtColor(cv2.resize(r, (pw, int(pw * rh / rw))), cv2.COLOR_BGR2RGB)
        res = model.process(small)
        if not res.pose_landmarks:
            continue
        pts = res.pose_landmarks.landmark
        v = sum(p.visibility for p in pts)
        if v > best_v:
            best_v = v
            best = [LM(*back(p), p.visibility) for p in pts]
    return best


# ================================================================== AUTONOMY
class Autonomy:
    """SCANNING -> ASKING -> LOCKED <-> SEARCHING, LOCKED -> FALL."""

    def __init__(self, c):
        self.c = c
        self.lock = threading.Lock()
        self.answer = None            # "yes" / "no" from the dashboard
        self.unlock_req = False
        self.reset(full=True)

    # ---------- control from the web routes
    def say(self, ans):
        with self.lock:
            self.answer = ans

    def unlock(self):
        with self.lock:
            self.unlock_req = True

    # ---------- internals
    def reset(self, full=False):
        self.st = "SCANNING"
        self.t_st = time.time()
        self.phase_start = time.time()
        self.turning = False
        self.missing_since = None
        self.mismatch_since = None
        self.hand_since = None
        self.upright_since = None
        self.cand_since = None
        self.cand_lost = None
        self.centred_since = None
        self.found_since = None
        self.last_side = 1
        self.cand_sig = None
        self.prev_cmd = (0, 0)
        self.stuck = StuckDetector(self.c)
        self.block_until = 0.0
        self.probe = {}
        self.verify_until = 0.0
        self._ph("scan", time.time(), self.c["patrol_scan_steps"])
        if full:
            self._clear_missing(log=False)
            self.target = None
            self.pending = False      # locked, clothing colours not captured yet
            self.declined = []        # [(signature, until_time)]
            self.sim_ref = None       # usual similarity of the locked person
        self._publish()

    def _go(self, st, now):
        self.st = st
        self.t_st = now
        self.phase_start = now
        self.missing_since = None
        self.mismatch_since = None
        self.hand_since = None
        self.upright_since = None
        self.cand_since = None
        self.cand_lost = None
        self.centred_since = None
        self.found_since = None
        self._publish()

    def _publish(self):
        with state_lock:
            state["auto"] = self.st
            state["locked"] = (getattr(self, "target", None) is not None
                               or getattr(self, "pending", False))
            if self.st != "ASKING":
                state["ask_img"] = None

    # ---------- patrol: look around, drive somewhere else, avoid bumps
    def _ph(self, name, now, steps=None):
        self.ph, self.ph_t = name, now
        self.phase_start = now
        if steps:
            self.scan_steps = steps
            self.scan_dir = random.choice((-1, 1))
        txt = {"scan": "looking around", "move": "driving to a new spot",
               "back": "backing away from an obstacle", "turn": "turning away from an obstacle",
               "probeL": "obstacle - checking left", "probeR": "obstacle - checking right",
               "faceL": "obstacle - turning to the clear side"}
        with state_lock:
            state["patrol"] = txt.get(name, name)

    def _patrol(self, now):
        c = self.c
        if not SETTINGS["patrol"]:
            with state_lock:
                state["patrol"] = "turning on the spot (patrol off)"
            self._rotate(now, 1)
            return
        self.prev_cmd = (0, 0)
        if self.ph == "scan":
            self._rotate(now, self.scan_dir)
            cycle = c["scan_turn_s"] + c["scan_pause_s"]
            if now - self.phase_start >= self.scan_steps * cycle - 0.05 and not self.turning:
                self.stuck.reset()
                self._ph("move", now)
        elif self.ph == "move":
            close, stuck = sonar_close(), self.stuck.update(now, True)
            if close or stuck:
                map_mark("obstacle", at_person=False)
                self.stuck.reset()
                motors.send("D,0,0")
                with state_lock:
                    has = state["has_dist"]
                if has and not stuck:
                    log_event("info", "Patrol: obstacle ahead — checking left and right for a clear way")
                    self.probe = {}
                    self._ph("probeL", now)
                else:
                    log_event("warn", "Patrol: bumped into something — backing up and turning")
                    self._ph("back", now)
                return
            if now - self.ph_t >= c["patrol_drive_s"]:
                self.stuck.reset()
                self._ph("scan", now, random.randint(3, 6))
                return
            v = c["patrol_pwm"]
            motors.send(f"D,{v},{v}")
        elif self.ph in ("probeL", "probeR", "faceL"):
            # with a distance sensor: look left, then right, and go the clearer way
            t = c["probe_turn_s"]
            span = t if self.ph == "probeL" else 2 * t
            s_ = c["scan_pwm"] * (-1 if self.ph in ("probeL", "faceL") else 1)
            if now - self.ph_t < span:
                motors.send(f"D,{s_},{-s_}")
                return
            motors.send("D,0,0")
            if now - self.ph_t < span + 0.4:                # let it stop and take a fresh reading
                return
            with state_lock:
                d = state["dist"] if state["dist"] is not None else 0.0
            clear = c["sonar_avoid_m"] + 0.15
            if self.ph == "probeL":
                self.probe["L"] = d
                self._ph("probeR", now)
            elif self.ph == "probeR":
                self.probe["R"] = d
                if d >= clear and d >= self.probe["L"]:
                    self._ph("move", now)                   # already facing the clear right side
                elif self.probe["L"] >= clear:
                    self._ph("faceL", now)                  # turn back to the clear left side
                else:
                    log_event("info", "Patrol: blocked on both sides — backing out")
                    self._ph("back", now)
            else:                                           # faced left again
                self._ph("move", now)
        elif self.ph == "back":
            v = c["patrol_pwm"]
            motors.send(f"D,{-v},{-v}")
            if now - self.ph_t >= c["backup_s"]:
                self.esc_dir = random.choice((-1, 1))
                self.esc_len = random.uniform(*c["escape_turn_s"])
                self._ph("turn", now)
        else:                                          # "turn"
            s = c["scan_pwm"] * self.esc_dir
            motors.send(f"D,{s},{-s}")
            if now - self.ph_t >= self.esc_len:
                motors.send("D,0,0")
                self._ph("scan", now, 3)

    # ---------- locked person out of sight -> escalating alarms
    def _clear_missing(self, log=True):
        lvl = getattr(self, "missing_level", 0)
        if log and lvl:
            log_event("ok", "Locked person is in view again — missing-person alarm cleared")
            push_notify("ORBY: person found", "The locked person is in view again.", tag="missing")
        self.missing_level = 0
        self.last_seen = time.time()
        with state_lock:
            state.update(missing_level=0, missing_s=0)

    def _seen(self, now):
        if self.missing_level:
            self._clear_missing()
        self.last_seen = now

    def _missing(self, now):
        """Called every frame while someone is locked."""
        if self.target is None and not self.pending:
            return
        gone = now - self.last_seen
        t1, t2, t3 = self.c["missing_alarm_s"]
        lvl = 3 if gone >= t3 else 2 if gone >= t2 else 1 if gone >= t1 else 0
        with state_lock:
            state.update(missing_s=int(gone) if gone >= 5 else 0, missing_level=lvl)
        if lvl <= self.missing_level:
            return
        self.missing_level = lvl
        when = time.strftime("%H:%M")
        if lvl == 1:
            log_event("warn", f"ALERT 1: locked person not seen for {t1} s — possible fall, searching")
            push_notify("ORBY alert 1: person not seen",
                        f"The locked person has not been seen for {t1} seconds ({when}). "
                        "Possible fall — ORBY is searching.", tag="missing")
        elif lvl == 2:
            log_event("alert", f"ALERT 2: locked person not seen for {t2} s — possible fall, please check")
            push_notify("⚠ ORBY alert 2: person still not seen",
                        f"Not seen for {t2} seconds ({when}). Please check on them.",
                        tag="missing", urgent=True)
        else:
            with state_lock:
                state["fall_count"] += 1
                state["fall_time"] = time.strftime("%H:%M:%S")
            log_event("alert", f"FALL DETECTED — locked person not seen for {t3 // 60} minutes. "
                               "Please check on them now.")
            push_notify("⚠ FALL DETECTED", f"The locked person has not been seen for "
                        f"{t3 // 60} minutes ({when}). Please check on them now.",
                        tag="fall", urgent=True)
            map_mark("fall", at_person=False)

    def _th(self):
        """Similarity needed to be "the locked person" (adapts to this person)."""
        c = self.c
        if self.sim_ref is None:
            return c["sig_min_th"]
        return max(c["sig_min_th"], min(c["sig_max_th"], self.sim_ref - c["sig_margin"]))

    def _stop(self):
        self.prev_cmd = (0, 0)
        motors.send("D,0,0")

    def _drive(self, left, right):
        """Wheel command with a smooth start (no jerks) and instant slowing down."""
        c = self.c

        def lim(new, old):
            if abs(new) < c["follow_min_cmd"]:
                return 0
            if old != 0 and (new > 0) != (old > 0):
                return 0                              # change of direction: stop first
            if abs(new) <= abs(old):
                return new
            return int(math.copysign(min(abs(new), abs(old) + c["follow_slew"]), new))

        l2, r2 = lim(int(left), self.prev_cmd[0]), lim(int(right), self.prev_cmd[1])
        self.prev_cmd = (l2, r2)
        motors.send(f"D,{l2},{r2}")

    def _rotate(self, now, direction):
        c = self.c
        cycle = c["scan_turn_s"] + c["scan_pause_s"]
        k = (now - self.phase_start) % cycle
        self.prev_cmd = (0, 0)
        if k < c["scan_turn_s"]:
            s = c["scan_pwm"] * direction
            motors.send(f"D,{s},{-s}")
            self.turning = True
        else:
            motors.send("D,0,0")
            self.turning = False

    def _follow(self, trk, w, h):
        """Turn towards the person and keep SETTINGS["follow_dist"] metres away."""
        c = self.c
        # aim where the person will be when this command takes effect
        cx = trk.cx + trk.vx * c["follow_lead_s"]
        ex = max(-1.0, min(1.0, (cx - w / 2) / (w / 2)))   # -1 (left edge) .. +1 (right edge)
        db = c["follow_turn_db"]
        exc = 0.0 if abs(ex) < db else ex - math.copysign(db, ex)
        turn = c["follow_turn_kp"] * exc + c["follow_turn_kd"] * (trk.vx / (w / 2))
        tmax = c["max_pwm"] * 0.6
        turn = max(-tmax, min(tmax, turn))
        v = 0.0
        now = time.time()
        fwd = self.prev_cmd[0] > 40 and self.prev_cmd[1] > 40
        if self.stuck.update(now, fwd) or (fwd and sonar_close()):
            if now >= self.block_until:
                log_event("warn", "Something is in the way — not driving forward, only turning")
                map_mark("obstacle", at_person=False)
            self.block_until = now + 3.0
            self.stuck.reset()
        if trk.dist is not None and now >= self.block_until:   # unknown distance: only turn
            err = trk.dist - SETTINGS["follow_dist"]
            if err > c["follow_band_m"]:
                v = min(c["max_pwm"], c["follow_v_gain"] * (err - c["follow_band_m"]))
            tf = c["follow_turn_first"]
            if abs(ex) > tf:                              # far off-centre: turn first
                v *= max(0.0, 1 - (abs(ex) - tf) / tf)
        m = c["max_pwm"]
        self._drive(max(-m, min(m, v + turn)), max(-m, min(m, v - turn)))

    # ---------- main step, called once per camera frame
    def step(self, trk, lm, frame, now):
        c = self.c
        h, w = frame.shape[:2]
        box = trk.box if trk.present else None
        fresh = box is not None and trk.fresh
        sig = appearance(frame, lm) if fresh else None
        if box is not None:
            self.last_ex = (trk.cx - w / 2) / (w / 2)
            self.last_side = 1 if trk.cx >= w / 2 else -1
            if abs(trk.vx) > 0.15 * w:                    # walking out of view: follow the motion
                self.last_side = 1 if trk.vx > 0 else -1
        with self.lock:
            ans, self.answer = self.answer, None
            unlock, self.unlock_req = self.unlock_req, False
        with state_lock:
            fallen, fall_pending = state["fall"], state["fall_pending"]
        if self.st in ("LOCKED", "SEARCHING") and (self.target is not None or self.pending):
            if fallen:
                self._stop()
                self._go("FALL", now)
                return box
            if fall_pending:                  # possible fall: stay still and keep watching
                self._stop()
                return box
        if unlock:
            if self.target is not None or self.pending:
                log_event("info", "Person unlocked by user — scanning the room")
                map_mark("unlock")
            self.target = None
            self.pending = False
            self.sim_ref = None
            self._clear_missing(log=False)
            with state_lock:
                state.update(lock_img=None, lock_since="")
            self._go("SCANNING", now)

        self._missing(now)
        th = self._th()
        sim = similarity(sig, self.target) if (self.target is not None and sig is not None) else None
        with state_lock:
            state["match"] = None if sim is None else round(sim, 2)

        # ---------------- SCANNING
        if self.st == "SCANNING":
            self.declined = [(s, u) for s, u in self.declined if u > now]
            if box is None:
                if self.cand_since is not None:           # candidate just vanished: wait a moment
                    if self.cand_lost is None:
                        self.cand_lost = now
                    if now - self.cand_lost < 1.0:
                        self._stop()
                        return None
                self.cand_since = self.cand_lost = self.centred_since = None
                self._patrol(now)
                return None
            self.cand_lost = None
            if self.cand_since is None:
                self.cand_since = now
            if self.target is not None or self.pending:   # someone is locked: only look for them
                if self.pending or (sim is not None and sim >= th):
                    self._stop()
                    log_event("ok", "Locked person recognised again — following",
                              snapshot(frame, box))
                    map_mark("found")
                    self._go("LOCKED", now)
                    return box
                if sim is None and now - self.cand_since < 2.0:   # cannot tell yet: look a bit
                    self._stop()
                    return box
                self._patrol(now)
                return box
            declined = sig is not None and any(
                similarity(sig, s) >= c["sig_min_th"] + 0.1 for s, _ in self.declined)
            if declined:
                self._patrol(now)
                return box
            # new person: stop, turn to face them, then ask
            ex = (trk.cx - w / 2) / (w / 2)
            if abs(ex) > c["center_ok"] and fresh:
                s = int(c["center_pwm"] * (1 if ex > 0 else -1))
                self.prev_cmd = (0, 0)
                motors.send(f"D,{s},{-s}")
                self.centred_since = None
                return box
            self._stop()
            if self.centred_since is None:
                self.centred_since = now
            if fresh and now - self.centred_since >= c["confirm_seen_s"]:
                self.cand_sig = sig_copy(sig)
                self._ph("scan", now, 3)
                sid = snapshot(frame, box)
                log_event("info", "Person found — asking: should I lock this person?", sid)
                push_notify("Person found", "Should ORBY lock this person? Tap to answer.",
                            tag="ask")
                map_mark("seen")
                self._go("ASKING", now)
                with state_lock:
                    state["ask_img"] = sid
            return box

        # ---------------- ASKING
        if self.st == "ASKING":
            self._stop()
            if box is None:
                if self.missing_since is None:
                    self.missing_since = now
                if now - self.missing_since >= c["ask_leave_s"]:
                    log_event("info", "Person left before answering — scanning again")
                    self._go("SCANNING", now)
                return None
            self.missing_since = None
            if sig is not None:                       # keep the freshest look
                self.cand_sig = sig_copy(sig)
            if SETTINGS["gesture_yes"] and fresh and hand_raised(lm):
                if self.hand_since is None:
                    self.hand_since = now
                if now - self.hand_since >= c["gesture_hold_s"]:
                    ans = "yes-gesture"
            else:
                self.hand_since = None
            if ans and ans.startswith("yes"):
                self.target = sig_copy(self.cand_sig)
                self.pending = self.target is None
                self._clear_missing(log=False)
                self.sim_ref = None
                if emotion_thread:
                    emotion_thread.reset()      # learn this person's neutral face
                sid = snapshot(frame, box)
                with state_lock:
                    state.update(lock_img=sid, lock_since=time.strftime("%H:%M:%S"))
                how = "raised hand" if ans == "yes-gesture" else "user pressed Yes"
                log_event("ok", f"Person LOCKED ({how}) — following and monitoring", sid)
                map_mark("lock")
                self._go("LOCKED", now)
            elif ans == "no":
                if self.cand_sig is not None:
                    self.declined.append((self.cand_sig, now + c["decline_cooldown_s"]))
                log_event("info", "User said No — ignoring this person, scanning on")
                self._go("SCANNING", now)
            return box

        # ---------------- FALL
        if self.st == "FALL":
            self._stop()
            if box is not None:
                self._seen(now)
            if not fallen and box is not None:
                if self.upright_since is None:
                    self.upright_since = now
                if now - self.upright_since >= c["getup_s"]:
                    log_event("ok", "Person is up again — following resumed", snapshot(frame, box))
                    map_mark("up")
                    self._go("LOCKED", now)
            else:
                self.upright_since = None
            return box

        # ---------------- LOCKED
        if self.st == "LOCKED":
            if self.pending and sig is not None:      # first clear view of the clothing
                self.target = sig_copy(sig)
                self.pending = False
                sim = 1.0
            if fallen:
                self._stop()
                self._go("FALL", now)
                return box
            is_target = box is not None
            doubt = False
            if box is not None and sim is not None and sim < th:
                if self.mismatch_since is None:
                    self.mismatch_since = now
                doubt = True                          # different clothes: do not follow
                if now - self.mismatch_since >= c["mismatch_s"]:
                    is_target = False                 # a different person is in view
            elif sim is not None:
                self.mismatch_since = None
            if trk.jumped:
                self.verify_until = now + 2.0         # sudden jump: maybe someone else
            if sim is not None and sim >= th:
                self.verify_until = 0.0
            if sim is None and now < self.verify_until:
                doubt = True                          # wait until the clothes are seen
            if is_target and doubt:
                self._stop()
                return box
            if is_target:
                self._seen(now)
            if is_target:
                self.missing_since = None
                if sim is not None and sim >= th:
                    self.target = sig_blend(self.target, sig)          # adapt to lighting
                    self.sim_ref = sim if self.sim_ref is None else 0.9 * self.sim_ref + 0.1 * sim
                if fresh:
                    self._follow(trk, w, h)
                else:                                 # one missed frame: ease off
                    self._drive(self.prev_cmd[0] * 0.5, self.prev_cmd[1] * 0.5)
                return box
            if self.missing_since is None:
                self.missing_since = now
            # left the picture at the edge (e.g. a sharp turn): turn after them straight away
            if abs(getattr(self, "last_ex", 0.0)) >= c["edge_exit"] and \
                    now - self.missing_since < c["edge_turn_s"]:
                s_ = int(c["turn_gate"] * 0.9) * self.last_side   # slow enough to keep seeing
                self.prev_cmd = (0, 0)
                motors.send(f"D,{s_},{-s_}")
            else:
                self._stop()
            if now - self.missing_since >= c["lost_s"]:
                log_event("warn", "Lost sight of the locked person — searching")
                map_mark("lost")
                self._go("SEARCHING", now)
            return None

        # ---------------- SEARCHING
        if self.st == "SEARCHING":
            if now - self.t_st >= c["search_s"]:
                log_event("warn", "Could not find the locked person — scanning the room "
                                  "(will re-lock automatically when seen)")
                push_notify("Person out of sight", "ORBY lost the locked person and is "
                            "scanning the room for them.", tag="lost")
                self._go("SCANNING", now)
                return None
            if box is not None:
                match = (sim is not None and sim >= th) or self.pending
                if match and fresh:
                    self._stop()
                    if self.found_since is None:
                        self.found_since = now
                    if now - self.found_since >= 0.4:
                        log_event("ok", "Found the locked person again — following",
                                  snapshot(frame, box))
                        map_mark("found")
                        self._go("LOCKED", now)
                    return box
                if sim is None:                       # cannot see the clothes yet: hold still
                    self._stop()
                    return box
            self.found_since = None
            self._rotate(now, self.last_side)
            return None
        return box


autonomy = None         # created in worker()
emotion_thread = None   # created in worker()


# ================================================================== STATUS LIGHT + POWER
LIGHTS = {   # code: (name shown on the dashboard, colour)
    "N": ("Neutral", "#3fb8d0"),
    "S": ("Scanning", "#3060ff"),
    "P": ("Person detected", "#ffb000"),
    "A": ("Asking to lock", "#ffb000"),
    "F": ("Following person", "#2fdf5a"),
    "E": ("Emotion detected", "#a64dff"),
    "L": ("Low battery", "#ff6a1a"),
    "W": ("Locked person missing", "#ff5050"),
    "X": ("Fall detected", "#ff2020"),
}


def light_code(mode, st, person, fall_now, emo_flash, missing=0):
    if fall_now or missing >= 3 or (mode == "AUTONOMOUS" and st == "FALL"):
        return "X"
    if missing:
        return "W"
    if emo_flash:
        return "E"
    if mode == "AUTONOMOUS":
        if st == "LOCKED":
            return "F"
        if st == "ASKING":
            return "A"
        return "P" if person else "S"
    return "P" if person else "N"


def power_monitor():
    """Low-power signs: the Pi's under-voltage flag, the ESP32 battery reading
    (if the divider is fitted) and ESP32 brown-out restarts."""
    import shutil
    import subprocess
    vc = shutil.which("vcgencmd")
    last_uv, was_low, last_log = 0.0, False, 0.0
    hot_logged = False
    while True:
        now = time.time()
        try:
            with open("/sys/class/thermal/thermal_zone0/temp") as tf:
                t_c = int(tf.read().strip()) / 1000.0
            with state_lock:
                state["cpu_temp"] = round(t_c, 1)
            if t_c >= CONFIG["hot_c"] and not hot_logged:
                log_event("warn", f"Raspberry Pi is hot ({t_c:.0f} °C) — vision slowed down to cool it. "
                                  "A heatsink + small fan fixes this.")
                hot_logged = True
            elif t_c < CONFIG["hot_c"] - 5:
                hot_logged = False
        except Exception:
            pass
        if vc:
            try:
                out = subprocess.run([vc, "get_throttled"], capture_output=True,
                                     text=True, timeout=3).stdout
                if int(out.strip().split("=")[-1], 16) & 0x1:
                    last_uv = now
            except Exception:
                pass
        with state_lock:
            v = state["batt_v"]
        notes = []
        with state_lock:
            fw_known = bool(state["fw_info"])
        if not fw_known and motors.ser is not None:
            motors._write("P")                       # ask the ESP32 which firmware it runs
        if v is not None and now - motors.batt_t < 10:
            if v < CONFIG["batt_low_v"] + (0.2 if was_low else 0.0):
                notes.append(f"battery {v:.1f} V")
        if now - last_uv < 60:
            notes.append("Pi supply voltage too low")
        if motors.brownout_t and now - motors.brownout_t < 300:
            notes.append("motor controller power dip")
        low = bool(notes)
        with state_lock:
            state.update(low_batt=low, power_note=", ".join(notes))
        if low and not was_low and now - last_log > 300:
            log_event("warn", "Low battery / power: " + ", ".join(notes) + " — please charge ORBY")
            push_notify("ORBY battery low", "Please charge ORBY (" + ", ".join(notes) + ").",
                        tag="battery")
            last_log = now
        was_low = low
        time.sleep(5)


EMO_FACE = {"Happy": "H", "Sad": "S", "Surprised": "U", "Angry": "A", "Fear": "F", "Disgust": "D"}


def oled_face(mode, st, emotion, person, dist, cx_norm, fall_now, missing, low, patrol, idle_s):
    """What the OLED shows: (face, gaze -8..8, text up to 21 characters)."""
    gaze = 0 if cx_norm is None else -round(cx_norm * 8)      # eyes look towards the person
    emo = EMO_FACE.get(emotion)
    if fall_now or missing >= 3 or (mode == "AUTONOMOUS" and st == "FALL"):
        return "X", 0, "FALL! Help is coming"
    if mode == "AUTONOMOUS" and missing:
        return "W", 0, "Where are you?"
    if low:
        return "B", gaze, "Please charge me"
    if mode == "AUTONOMOUS":
        if st == "ASKING":
            return "Q", gaze, "Lock you? Raise hand"
        if st == "LOCKED":
            if emo and emotion:
                return emo, gaze, f"You look {emotion.lower()}"
            return "N", gaze, f"Following {dist:.1f} m" if dist else "Following you"
        if st == "SEARCHING":
            return "L", 0, "Searching for you"
        if person:
            return "N", gaze, "Hello!"
        if "obstacle" in (patrol or ""):
            return "U", 0, "Oops, obstacle!"
        return "L", 0, "Looking for you"
    if person:
        return (emo or "N"), gaze, (f"You look {emotion.lower()}" if emo else "Hello!")
    if idle_s > 60:
        return "Z", 0, "Manual - idle"
    return "N", 0, "Manual mode"


# ================================================================== WORKER
EMOTIONS = ("Happy", "Sad", "Surprised", "Angry", "Fear", "Disgust", "Neutral")


def worker():
    global autonomy
    cam = Camera()
    global emotion_thread
    pose = None
    if HAVE_MP:
        kw = dict(min_detection_confidence=CONFIG["pose_det_conf"],
                  min_tracking_confidence=CONFIG["pose_track_conf"])
        try:
            pose = mp_pose.Pose(model_complexity=0, **kw)
        except Exception as e:
            print("[vision] lite pose model unavailable (%s) - using bundled model"
                  % type(e).__name__)
            pose = mp_pose.Pose(model_complexity=1, **kw)
        try:      # second model that only looks at the locked person (crop)
            roi_pose = mp_pose.Pose(model_complexity=0, **kw)
        except Exception:
            roi_pose = mp_pose.Pose(model_complexity=1, **kw)
        try:      # single-image model for rotated frames (a lying person)
            rot_pose = mp_pose.Pose(static_image_mode=True, model_complexity=0, min_detection_confidence=0.5)
        except Exception:
            rot_pose = mp_pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.5)
        emotion_thread = EmotionThread(CONFIG)
        emotion_thread.start()
    roi_pose = locals().get("roi_pose")
    rot_pose = locals().get("rot_pose")
    fall = FallDetector(CONFIG)
    trk = PersonTracker(CONFIG)
    sharp_hist = collections.deque(maxlen=60)
    last_person_t = time.time()
    last_emo_t = 0.0
    next_vis_t = 0.0                  # MANUAL: AI runs at the cool rate, video stays smooth
    prev_small_gray = None
    last_turn_t = 0.0
    autonomy = Autonomy(CONFIG)
    threading.Thread(target=power_monitor, daemon=True).start()
    n = 0
    t_prev = time.time()
    fps_ema = 0.0
    prev_mode = None
    emo_cand, emo_since, emo_logged = None, 0.0, None
    emo_flash_until, emo_flashed = 0.0, None
    last_seen_mark = 0.0

    while True:
        with state_lock:
            mode = state["mode"]
        if mode != prev_mode:
            fall = FallDetector(CONFIG)
            trk.reset()
            with state_lock:
                state.update(fall=False, fall_pending=False, emotion="—", person=False)
            if mode == "AUTONOMOUS":
                autonomy.reset(full=True)
                with state_lock:
                    state.update(lock_img=None, lock_since="")
                log_event("info", "AUTONOMOUS mode started — scanning the room")
            else:
                with state_lock:
                    state["auto"] = "IDLE"
                    state["locked"] = False
                    state["ask_img"] = None
                if prev_mode is not None:
                    log_event("info", "MANUAL mode — you are driving")
            emo_logged = None
            prev_mode = mode

        ok, full = cam.read()
        if not ok or full is None:
            time.sleep(0.05)
            continue
        frame = cv2.resize(full, (CONFIG["frame_w"], CONFIG["frame_h"]),
                           interpolation=cv2.INTER_AREA)
        raw = frame.copy()
        h, w = frame.shape[:2]
        now = time.time()
        n += 1

        # ---- is this frame reliable? (robot turning fast / motion blur)
        g = cv2.cvtColor(cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(g, cv2.CV_64F).var()
        gs = cv2.GaussianBlur(cv2.resize(g, (80, 60)), (5, 5), 0).astype(np.int16)
        MOTION[0] = 99.0 if prev_small_gray is None else float(np.mean(np.abs(gs - prev_small_gray)))
        prev_small_gray = gs
        cl, cr = motors.cur_lr
        if abs(cl - cr) / 2 >= CONFIG["turn_gate"]:
            last_turn_t = now
        turning = now - last_turn_t < CONFIG["after_turn_s"]
        if not turning:
            sharp_hist.append(sharp)
        blurry = len(sharp_hist) >= 10 and sharp < CONFIG["blur_rel"] * float(np.median(sharp_hist))
        reliable = not turning and not blurry

        vision = HAVE_MP and (mode == "AUTONOMOUS" or SETTINGS["vision_in_manual"])
        lm = None
        lm_raw = None
        run_vis = mode != "MANUAL" or now >= next_vis_t
        if run_vis:
            next_vis_t = now + 1.0 / max(1.0, state.get("proc_fps") or CONFIG["fps_idle"])
        if vision and (not reliable or not run_vis):
            trk.hold()                                  # keep what we knew, learn nothing
        elif vision:
            pw = CONFIG["pose_input_w"]
            # locked: look only around the locked person, so the model cannot
            # jump to somebody else standing nearby
            if (roi_pose is not None and mode == "AUTONOMOUS" and autonomy.st in ("LOCKED", "FALL")
                    and trk.present and trk.box is not None):
                x1, y1, x2, y2 = trk.box
                ex, ey = CONFIG["roi_expand"]
                bw, bh = max(x2 - x1, 0.4 * w) * ex, (y2 - y1) * ey
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                rx1, ry1 = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
                rx2, ry2 = int(min(w, cx + bw / 2)), int(min(h, cy + bh / 2))
                if rx2 - rx1 > 40 and ry2 - ry1 > 40:
                    crop = frame[ry1:ry2, rx1:rx2]
                    cw = pw
                    ch = max(32, int(cw * crop.shape[0] / crop.shape[1]))
                    rres = roi_pose.process(cv2.cvtColor(cv2.resize(crop, (cw, ch)),
                                                         cv2.COLOR_BGR2RGB))
                    if rres.pose_landmarks:
                        sx, sy = (rx2 - rx1) / w, (ry2 - ry1) / h
                        lm_raw = [LM(rx1 / w + p.x * sx, ry1 / h + p.y * sy, p.visibility)
                                  for p in rres.pose_landmarks.landmark]
            if lm_raw is None:
                small = cv2.cvtColor(cv2.resize(frame, (pw, int(pw * h / w)),
                                                interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                res = pose.process(small)
                lm_raw = res.pose_landmarks.landmark if res.pose_landmarks else None
            if lm_raw is None and rot_pose is not None and fall.watching(now):
                lm_raw = pose_rotated(rot_pose, frame, pw)  # the model sees lying people better rotated
            trk.update(lm_raw, w, h, now)
            lm = lm_raw if trk.fresh else None          # only trust validated detections
            if lm is not None:
                draw_pose(frame, lm)
        if vision:
            with state_lock:
                state["person"] = trk.present
                state["person_dist"] = round(trk.dist, 2) if trk.present and trk.dist else None
            if lm is not None:
                pos = person_world(lm, w, h)
                if pos:
                    LAST_PERSON[0] = (now, pos[0], pos[1])
                    if now - last_seen_mark > 3.0:          # trail of sightings
                        map_mark("seen")
                        last_seen_mark = now

            was = fall.fallen
            if reliable and run_vis:           # (frames while the robot turns are skipped)
                fall.update(lm, now)
            if fall.fallen and not was:
                with state_lock:
                    state["fall_count"] += 1
                    state["fall_time"] = time.strftime("%H:%M:%S")
                log_event("alert", f"FALL DETECTED ({fall.reason}) — please check on the person now",
                          snapshot(raw))
                push_notify("⚠ FALL DETECTED", "ORBY detected a fall at "
                            + time.strftime("%H:%M") + ". Please check on the person now.",
                            tag="fall", urgent=True)
                map_mark("fall")

            with state_lock:
                temp = state["cpu_temp"]
            too_hot = temp is not None and temp >= CONFIG["very_hot_c"]
            if reliable and run_vis and not too_hot and now - last_emo_t >= 1.0 / CONFIG["emo_hz"]:
                last_emo_t = now
                crop, note = face_crop(full, lm if lm is not None else (lm_raw if trk.present else None))
                emotion_thread.submit(crop, note)           # runs in the background
            elif too_hot:
                with state_lock:
                    state["emotion"] = "Paused (Pi too hot)"
            with state_lock:
                label = state["emotion"]
            if label != emo_cand:
                emo_cand, emo_since = label, now
            # purple light when a new emotion has held for 1.5 s
            if emo_cand in EMOTIONS[:-1] and now - emo_since >= 1.5 and emo_cand != emo_flashed:
                emo_flash_until, emo_flashed = now + CONFIG["emotion_light_s"], emo_cand
            elif emo_cand == "Neutral":
                emo_flashed = None
        else:
            trk.reset()
            with state_lock:
                state.update(person=False, emotion="—", fall=False, fall_pending=False,
                             person_dist=None, emo_conf=None, emo_scores={})

        box = None
        with state_lock:
            st = state["auto"]
        if mode == "AUTONOMOUS":
            box = autonomy.step(trk, lm, raw, now)
            with state_lock:
                st = state["auto"]
        # log emotion changes once they are stable
        log_ok = st in ("LOCKED", "FALL") if mode == "AUTONOMOUS" else (vision and trk.present)
        if log_ok and emo_cand in EMOTIONS and emo_cand != emo_logged \
                and now - emo_since >= CONFIG["emotion_stable_s"]:
            log_event("emotion", f"Emotion: {emo_cand}")
            emo_logged = emo_cand
        if mode == "AUTONOMOUS" and box is not None:
            col = {"LOCKED": (0, 220, 0), "FALL": (0, 0, 255),
                   "ASKING": (0, 200, 255)}.get(st, (200, 200, 200))
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            tag = {"LOCKED": "LOCKED", "FALL": "FALL!", "ASKING": "Lock this person?"}.get(st, "")
            if trk.dist:
                tag = (tag + f"  {trk.dist:.1f} m").strip()
            if tag:
                cv2.putText(frame, tag, (x1, max(18, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

        # status light on the robot
        with state_lock:
            fall_now, low = state["fall"], state["low_batt"]
        with state_lock:
            missing = state["missing_level"] if mode == "AUTONOMOUS" else 0
        code = light_code(mode, st, trk.present, fall_now, now < emo_flash_until, missing)
        lm_set = SETTINGS.get("light_mode", "auto")
        if lm_set != "auto" and code != "X":           # manual colour (a fall still shows red)
            code, low = lm_set, False
        with state_lock:
            state["light"] = "L" if (low and code in ("N", "S")) else code
            state["light_mode"] = lm_set
        motors.light(code, low, SETTINGS.get("light_bright", 50))

        # OLED face on the robot
        if trk.present:
            last_person_t = now
        with state_lock:
            emo_s, real_low, patrol_s = state["emotion"], state["low_batt"], state.get("patrol", "")
        cxn = (trk.cx / w - 0.5) * 2 if trk.present and trk.cx is not None else None
        motors.face(*oled_face(mode, st, emo_s, trk.present, trk.dist if trk.present else None, cxn,
                               fall_now, missing, real_low, patrol_s, now - last_person_t))

        dt = now - t_prev
        t_prev = now
        inst = 1.0 / dt if dt > 0 else 0
        fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
        with state_lock:
            state["fps"] = round(fps_ema, 1)
            emo_now = state["emotion"]
        label = mode if mode == "MANUAL" else f"AUTO: {st}"
        cv2.putText(frame, f"{label}  {fps_ema:4.1f} FPS", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
        if vision and emo_now != "—":
            cv2.putText(frame, f"Emotion: {emo_now}", (10, h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        if fall_now:
            cv2.putText(frame, "FALL DETECTED", (10, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

        if VIEWERS[0] > 0 or latest_jpeg[0] is None:      # nobody watching: skip the encoding
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 65])
            if ok:
                with jpeg_lock:
                    latest_jpeg[0] = buf.tobytes()

        # ---- keep the Pi cool: only work as fast as the situation needs
        cl, cr = motors.cur_lr
        busy = trk.present or cl or cr or (mode == "AUTONOMOUS" and st in ("LOCKED", "ASKING", "FALL",
                                                                           "SEARCHING"))
        target = CONFIG["fps_active"] if busy else (CONFIG["fps_scan"] if mode == "AUTONOMOUS"
                                                    else CONFIG["fps_idle"])
        with state_lock:
            temp = state["cpu_temp"]
        if fall.watching(now):
            target = CONFIG["fps_active"]                 # never slow down while checking a fall
        elif temp is not None and temp >= CONFIG["very_hot_c"]:
            target = min(target, 2.5)
        elif temp is not None and temp >= CONFIG["hot_c"]:
            target = min(target, 4)
        with state_lock:
            state["proc_fps"] = target
        loop_target = target
        if mode == "MANUAL" and VIEWERS[0] > 0:
            loop_target = max(target, 10)                 # smooth video for driving
        spare = 1.0 / loop_target - (time.time() - now)
        if spare > 0:
            time.sleep(spare)



# ================================================================== PHONE APP (PWA) + PUSH
# The dashboard installs as an app on iPhone and Android ("Add to Home Screen").
# Push notifications (fall / "should I lock?" / person lost) need the https://
# address from `tailscale serve` (see enable_https.sh) and the pywebpush library.
APP_DIR = os.path.dirname(os.path.abspath(__file__))
VAPID_FILE = os.path.join(APP_DIR, "vapid_private.pem")
SUBS_FILE = os.path.join(APP_DIR, "push_subscriptions.json")
try:
    from pywebpush import webpush, WebPushException
    from py_vapid import Vapid
    from cryptography.hazmat.primitives import serialization as _ser
    import base64 as _b64
    HAVE_PUSH = True
except Exception:
    HAVE_PUSH = False

PUSH_KEY = None
_subs_lock = threading.Lock()


def _load_subs():
    try:
        with open(SUBS_FILE) as f:
            return json.load(f)
    except Exception:
        return []


def _save_subs(subs):
    try:
        with open(SUBS_FILE, "w") as f:
            json.dump(subs, f)
    except Exception as e:
        print("[push] cannot save subscriptions:", e)


def push_setup():
    """Create (once) the key pair that identifies this robot to the push services."""
    global PUSH_KEY
    if not HAVE_PUSH:
        print("[push] pywebpush not installed - phone notifications off "
              "(run install.sh again to add it)")
        return
    try:
        if os.path.exists(VAPID_FILE):
            v = Vapid.from_file(VAPID_FILE)
        else:
            v = Vapid()
            v.generate_keys()
            v.save_key(VAPID_FILE)
        raw = v.public_key.public_bytes(_ser.Encoding.X962, _ser.PublicFormat.UncompressedPoint)
        PUSH_KEY = _b64.urlsafe_b64encode(raw).decode().rstrip("=")
        print(f"[push] ready, {len(_load_subs())} phone(s) subscribed")
    except Exception as e:
        print("[push] setup failed:", e)


def push_notify(title, body, tag="orby", urgent=False):
    """Send a notification to every subscribed phone (in the background)."""
    if not (HAVE_PUSH and PUSH_KEY):
        return

    def send():
        with _subs_lock:
            subs = _load_subs()
        if not subs:
            return
        payload = json.dumps({"title": title, "body": body, "tag": tag, "urgent": urgent})
        dead = []
        for s in subs:
            try:
                webpush(subscription_info=s, data=payload, vapid_private_key=VAPID_FILE,
                        vapid_claims={"sub": "mailto:orby-robot@example.com"},
                        ttl=600, timeout=10,
                        headers={"Urgency": "high" if urgent else "normal"})
            except WebPushException as e:
                code = getattr(getattr(e, "response", None), "status_code", None)
                if code in (403, 404, 410):          # phone unsubscribed / expired
                    dead.append(s.get("endpoint"))
                print("[push] failed:", code, str(e)[:120])
            except Exception as e:
                print("[push] failed:", str(e)[:120])
        if dead:
            with _subs_lock:
                _save_subs([s for s in _load_subs() if s.get("endpoint") not in dead])

    threading.Thread(target=send, daemon=True).start()


def _make_icon(size):
    """App icon: a friendly robot face (drawn here, no image files needed)."""
    s = size
    img = np.zeros((s, s, 3), np.uint8)
    img[:] = (46, 20, 14)                                   # dark navy (BGR)
    c = s // 2
    cv2.circle(img, (c, int(s * 0.54)), int(s * 0.33), (255, 140, 79), -1, cv2.LINE_AA)   # head
    cv2.line(img, (c, int(s * 0.21)), (c, int(s * 0.12)), (255, 140, 79), max(2, s // 40), cv2.LINE_AA)
    cv2.circle(img, (c, int(s * 0.11)), max(3, s // 28), (113, 191, 47), -1, cv2.LINE_AA)  # antenna
    for dx in (-1, 1):
        cv2.circle(img, (c + dx * int(s * 0.13), int(s * 0.50)), int(s * 0.065), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (c + dx * int(s * 0.13), int(s * 0.51)), int(s * 0.03), (46, 20, 14), -1, cv2.LINE_AA)
    cv2.ellipse(img, (c, int(s * 0.64)), (int(s * 0.12), int(s * 0.06)), 0, 10, 170,
                (255, 255, 255), max(2, s // 45), cv2.LINE_AA)                             # smile
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


ICONS = {}


def icon_bytes(size):
    if size not in ICONS:
        ICONS[size] = _make_icon(size)
    return ICONS[size]


MANIFEST = {
    "name": "ORBY Eldercare Robot",
    "short_name": "ORBY",
    "description": "Control and monitor the ORBY companion robot",
    "start_url": "/",
    "scope": "/",
    "display": "standalone",
    "orientation": "portrait",
    "background_color": "#0b1020",
    "theme_color": "#0e1427",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
    ],
}

SW_JS = """// ORBY service worker: app install, offline screen, push notifications
const OFFLINE = '<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">' +
 '<body style="background:#0b1020;color:#e8ecf6;font-family:system-ui;display:flex;align-items:center;' +
 'justify-content:center;height:100vh;margin:0;text-align:center;padding:20px">' +
 '<div><div style="font-size:54px">🤖</div><h2>Can\\'t reach ORBY</h2>' +
 '<p style="color:#8d98b5">Check that the robot is switched on and that Tailscale is connected on this phone.</p>' +
 '<button onclick="location.reload()" style="padding:12px 22px;border:0;border-radius:10px;background:#4f8cff;' +
 'color:#fff;font-size:16px">Try again</button></div>';
self.addEventListener('install', e => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  if (e.request.mode !== 'navigate') return;            // API + video go straight through
  e.respondWith(fetch(e.request).catch(() =>
    new Response(OFFLINE, {headers: {'Content-Type': 'text/html; charset=utf-8'}})));
});
self.addEventListener('push', e => {
  let d = {title: 'ORBY', body: ''};
  try { d = e.data.json(); } catch (_) {}
  e.waitUntil(self.registration.showNotification(d.title, {
    body: d.body, tag: d.tag || 'orby', renotify: true, icon: '/icon-192.png', badge: '/icon-192.png',
    requireInteraction: !!d.urgent, vibrate: d.urgent ? [400, 150, 400, 150, 400] : [200]
  }));
});
self.addEventListener('notificationclick', e => {
  e.notification.close();
  e.waitUntil(self.clients.matchAll({type: 'window', includeUncontrolled: true}).then(list => {
    for (const c of list) { if ('focus' in c) return c.focus(); }
    return self.clients.openWindow('/');
  }));
});
"""

# ================================================================== FLASK
app = Flask(__name__)

DASH = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0e1427">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="ORBY">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="icon" href="/icon-192.png">
<title>ORBY</title><style>
:root{--bg:#0b1020;--card:#151b2e;--line:#232b45;--fg:#e8ecf6;--mute:#8d98b5;--accent:#4f8cff;
 --ok:#2fbf71;--okbg:rgba(47,191,113,.15);--bad:#ff4d5e;--badbg:rgba(255,77,94,.16);--warn:#f5b13d;--warnbg:rgba(245,177,61,.16)}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif}
header{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;
 padding:12px 18px;background:#0e1427;border-bottom:1px solid var(--line)}
.brand{font-weight:700;font-size:19px;letter-spacing:.4px}.brand small{color:var(--mute);font-weight:500;margin-left:6px;font-size:13px}
.seg{display:flex;background:#0b1020;border:1px solid var(--line);border-radius:12px;padding:4px}
.seg button{border:0;background:none;color:var(--mute);font:600 14px inherit;padding:9px 18px;border-radius:9px;cursor:pointer}
.seg button.on{background:var(--accent);color:#fff}
.estop{border:0;background:var(--bad);color:#fff;font:700 14px inherit;padding:10px 18px;border-radius:10px;cursor:pointer}
main{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(300px,1fr);gap:16px;padding:16px;max-width:1280px;margin:auto}
@media(max-width:900px){main{grid-template-columns:1fr}#mapgrid{grid-template-columns:1fr!important}}
button,a{-webkit-tap-highlight-color:transparent;touch-action:manipulation}
.pad,.pad button{-webkit-user-select:none;user-select:none;-webkit-touch-callout:none}
#tabs{display:none}
@media(max-width:700px){
 header{padding:calc(8px + env(safe-area-inset-top)) 12px 8px;gap:8px}
 .brand small{display:none}
 .seg{flex:1}.seg button{flex:1;padding:10px 6px}
 .estop{padding:10px 14px}
 main{padding:10px 10px calc(84px + env(safe-area-inset-bottom));gap:10px}
 .card{padding:12px;border-radius:14px}
 main>[data-tab]{display:none}
 body[data-tab=control] main>[data-tab=control],body[data-tab=activity] main>[data-tab=activity],
 body[data-tab=map] main>[data-tab=map],body[data-tab=setup] main>[data-tab=setup]{display:block}
 body[data-tab=control] main>#autoCard[data-hide]{display:none}
 body[data-tab=control] main>#manualCard[data-hide]{display:none}
 .pad{grid-template-columns:repeat(3,1fr);max-width:300px}
 .pad button{height:76px;font-size:24px}
 .log{max-height:none}
 #map{height:340px!important}
 #banner{top:0;font-size:16px;flex-wrap:wrap}
 #tabs{display:flex;position:fixed;left:0;right:0;bottom:0;z-index:10;background:#0e1427;
  border-top:1px solid var(--line);padding:6px 6px calc(6px + env(safe-area-inset-bottom))}
 #tabs button{flex:1;background:none;border:0;color:var(--mute);font:600 12px inherit;padding:6px 0;
  display:flex;flex-direction:column;align-items:center;gap:2px;border-radius:10px}
 #tabs button span{font-size:20px}
 #tabs button.on{color:#fff;background:#18213d}
 #tabs .badge{position:absolute;margin-left:22px;margin-top:-4px;background:var(--bad);color:#fff;border-radius:9px;
  font-size:10px;padding:1px 5px;display:none}
}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px}
.card h3{margin:0 0 12px;font-size:14px;text-transform:uppercase;letter-spacing:1px;color:var(--mute)}
.video img{width:100%;display:block;border-radius:12px;background:#000;aspect-ratio:4/3;object-fit:cover}
.row{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:9px 0;border-bottom:1px solid var(--line)}
.row:last-child{border-bottom:0}.row span:first-child{color:var(--mute)}
.pill{padding:3px 11px;border-radius:999px;font-size:13px;font-weight:600;white-space:nowrap}
.g{background:var(--okbg);color:var(--ok)}.r{background:var(--badbg);color:var(--bad)}.y{background:var(--warnbg);color:var(--warn)}
.n{background:#232b45;color:var(--mute)}
.statebig{display:flex;align-items:center;gap:12px;padding:12px;border-radius:12px;background:#0f1528;margin-bottom:12px}
.dot{width:14px;height:14px;border-radius:50%;flex:none}
.statebig b{font-size:17px;display:block}.statebig small{color:var(--mute)}
.locked{display:flex;gap:12px;align-items:center}
.locked img{width:64px;height:84px;object-fit:cover;border-radius:10px;border:2px solid var(--ok)}
.pad{display:grid;grid-template-columns:repeat(3,72px);gap:9px;justify-content:center;margin-top:14px}
.pad button{height:62px;border:0;border-radius:12px;background:#22305a;color:#fff;font-size:20px;cursor:pointer;user-select:none;touch-action:none}
.pad button:active{background:var(--accent)}.pad .stop{background:#5b2030}
input[type=range]{width:100%;accent-color:var(--accent)}
.btn{border:0;border-radius:10px;padding:10px 14px;font:600 14px inherit;cursor:pointer;color:#fff;background:#22305a}
.btn.ok{background:var(--ok)}.btn.bad{background:var(--bad)}
.log{max-height:420px;overflow:auto;display:flex;flex-direction:column;gap:8px}
.ev{display:flex;gap:10px;align-items:flex-start;padding:9px 10px;border-radius:10px;background:#0f1528;border-left:4px solid #3a4568}
.ev.ok{border-color:var(--ok)}.ev.warn{border-color:var(--warn)}.ev.alert{border-color:var(--bad);background:#2a1220}.ev.emotion{border-color:#a678ff}
.ev time{color:var(--mute);font-size:12px;min-width:58px;padding-top:1px}.ev .tx{flex:1}
.ev img{width:54px;height:54px;object-fit:cover;border-radius:8px;cursor:pointer}
.sets label{display:flex;gap:10px;align-items:center;padding:7px 0;cursor:pointer}
.sets input{width:18px;height:18px;accent-color:var(--accent)}
.hint{color:var(--mute);font-size:13px;margin:10px 0 0}
#banner{display:none;position:sticky;top:62px;z-index:4;background:#b3122a;color:#fff;font-weight:700;padding:14px 18px;
 display:none;align-items:center;justify-content:center;gap:16px;font-size:18px}
#banner button{background:#fff;color:#b3122a;border:0;border-radius:8px;padding:7px 14px;font-weight:700;cursor:pointer}
#ask{display:none;position:fixed;inset:0;z-index:20;background:rgba(5,8,18,.78);align-items:center;justify-content:center;padding:16px}
#ask .box{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:22px;max-width:420px;width:100%;text-align:center}
#ask img{width:100%;max-height:340px;object-fit:contain;border-radius:12px;background:#000}
#ask h2{margin:14px 0 4px;font-size:21px}#ask p{color:var(--mute);margin:0 0 16px}
#ask .btns{display:flex;gap:12px}#ask .btns button{flex:1;padding:14px;font-size:17px}
#zoom{display:none;position:fixed;inset:0;z-index:30;background:rgba(0,0,0,.85);align-items:center;justify-content:center}
#zoom img{max-width:94vw;max-height:90vh;border-radius:12px}
.full{grid-column:1/-1}
.ldot{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:7px;vertical-align:-1px;box-shadow:0 0 8px currentColor}
.emobars{display:none;grid-template-columns:auto 1fr;gap:3px 10px;font-size:12px;color:var(--mute);padding:4px 0 8px;border-bottom:1px solid var(--line)}
.emobars .b{height:7px;border-radius:4px;background:#232b45;align-self:center;overflow:hidden}
.emobars .b i{display:block;height:100%;background:#a678ff;border-radius:4px}
.emobars .b i.hit{background:#2fbf71}
.lbtns{display:flex;flex-wrap:wrap;gap:8px}
.lbtns button{border:1px solid var(--line);background:#0f1528;color:var(--fg);border-radius:10px;padding:8px 12px;font:600 13px inherit;cursor:pointer;display:flex;align-items:center}
.lbtns button.on{border-color:var(--accent);background:#18213d;box-shadow:0 0 0 2px var(--accent) inset}
.legend{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:6px 14px;font-size:13px;margin-top:6px}
</style></head><body data-tab="control">
<header>
 <div class="brand">🤖 ORBY <small>Eldercare companion</small></div>
 <div class="seg"><button id="bMANUAL" onclick="setMode('MANUAL')">Manual</button><button id="bAUTONOMOUS" onclick="setMode('AUTONOMOUS')">Autonomous</button></div>
 <button class="estop" onclick="estop()">■ STOP</button>
</header>
<div id="banner">⚠ FALL DETECTED <span id="btime"></span><button onclick="ack()">Acknowledge</button></div>
<div id="missbar" style="display:none;position:sticky;top:62px;z-index:4;background:#b86a00;color:#fff;font-weight:700;padding:12px 18px;text-align:center;font-size:16px"></div>

<main>
 <section class="card video" data-tab="control"><img id="cam" src="/video_feed" alt="live camera"></section>

 <section class="card" data-tab="control">
  <div class="statebig"><span class="dot" id="sdot"></span><div><b id="stitle">—</b><small id="ssub"></small></div></div>
  <div class="row"><span>Locked person</span><span id="lockbox" class="pill n">none</span></div>
  <div class="row"><span>Person in view</span><span id="person" class="pill n">—</span></div>
  <div class="row"><span>Emotion</span><span><span id="emotion" class="pill n">—</span> <button class="btn" style="padding:4px 10px;font-size:12px" onclick="calEmo()" title="Person looks at the camera with a relaxed face">calibrate</button></span></div>
  <div id="emobars" class="emobars"></div>
  <div class="row"><span>Fall status</span><span id="falls" class="pill n">—</span></div>
  <div class="row"><span>Status light</span><span class="pill n" id="light"><i class="ldot" id="ldot"></i><span id="lname">—</span></span></div>
  <div class="row"><span>Battery / power</span><span id="batt" class="pill n">—</span></div>
  <div class="row"><span>Pi temperature</span><span id="ptemp" class="pill n">—</span></div>
  <div class="row"><span>Obstacle ahead</span><span id="obst" class="pill n">—</span></div>
  <div class="row"><span>Camera</span><span id="fps">—</span></div>
  <div class="row"><span>Motor controller</span><span id="link" class="pill n">—</span></div>
  <div id="linkinfo" class="hint" style="margin:4px 0 0;word-break:break-all"></div>
 </section>

 <section class="card" id="manualCard" data-tab="control">
  <h3>Manual drive</h3>
  <div class="row" style="border:0;padding:0 0 6px"><span>Speed</span><b id="spd">170</b></div>
  <input type="range" min="40" max="255" value="170" id="speed" oninput="document.getElementById('spd').innerText=this.value">
  <div class="pad">
   <span></span><button data-d="F">▲</button><span></span>
   <button data-d="L">◀</button><button class="stop" data-d="S">■</button><button data-d="R">▶</button>
   <span></span><button data-d="B">▼</button><span></span>
  </div>
  <p class="hint">Press and hold to move. Keyboard: arrow keys or W A S D, Space = stop.</p>
 </section>

 <section class="card" data-tab="control">
  <h3>Status light</h3>
  <div class="lbtns" id="lbtns"></div>
  <div class="row" style="border:0;padding:12px 0 4px"><span>Brightness</span><b id="lbv">50</b></div>
  <input type="range" min="5" max="255" value="50" id="lbright" oninput="$('lbv').innerText=this.value" onchange="fetch('/light?bright='+this.value)">
  <p class="hint" style="margin-top:4px">ESP32: <span id="fwinfo2">—</span></p>
  <p class="hint">Auto = the light shows what the robot is doing. Pick a colour to set it yourself (a fall always shows red).</p>
 </section>

 <section class="card" id="autoCard" data-tab="control" data-hide style="display:none">
  <h3>Autonomous</h3>
  <div class="locked" id="lockview"><img id="lockimg" alt=""><div><b>Locked person</b><br><small id="locksince" class="hint" style="margin:0"></small></div></div>
  <p class="hint" id="autohelp">The robot looks around and drives to new spots to find a person (backing away if it bumps into something), then asks you before locking on.</p>
  <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:12px">
   <button class="btn" onclick="fetch('/unlock')">Unlock / find another person</button>
   <button class="btn" onclick="calEmo()">Calibrate neutral face</button>
  </div>
 </section>

 <section class="card" data-tab="activity">
  <h3>Activity</h3>
  <div class="log" id="log"><div class="hint">No activity yet.</div></div>
 </section>

 <section class="card full" data-tab="map">
  <h3>Map <span style="text-transform:none;letter-spacing:0;font-weight:400">— robot path from wheel encoders, people and events from the camera</span></h3>
  <div style="display:grid;grid-template-columns:minmax(0,1fr) 230px;gap:16px" id="mapgrid">
   <canvas id="map" style="width:100%;height:420px;background:#0b1020;border-radius:12px;border:1px solid var(--line)"></canvas>
   <div>
    <div class="row"><span>Distance travelled</span><b id="mdist">0 m</b></div>
    <div class="row"><span>Area covered</span><b id="mext">—</b></div>
    <div class="row"><span>Person sightings</span><b id="msee">0</b></div>
    <div class="row"><span>Falls</span><b id="mfall">0</b></div>
    <div class="row"><span>Robot position</span><b id="mpos">—</b></div>
    <div style="margin:12px 0;font-size:13px;line-height:1.9">
     <span style="color:#f5a623">━</span> robot path &nbsp; <span style="color:#4f8cff">▲</span> robot<br>
     <span style="color:#6aa8ff">●</span> person seen &nbsp; <span style="color:#2fbf71">◆</span> locked / found<br>
     <span style="color:#f5b13d">○</span> lost / unlocked &nbsp; <span style="color:#ff4d5e">✖</span> fall<br>
     <span style="color:#9aa3b8">■</span> obstacle (bumped / sensed)
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
     <button class="btn" onclick="fetch('/map_reset')">Reset map</button>
     <a class="btn" href="/map.csv" style="text-decoration:none">Download CSV</a>
    </div>
   </div>
  </div>
  <p class="hint">No LiDAR is fitted, so walls and furniture are not mapped. Person positions are estimated from the camera (shoulder width) and are approximate.</p>
 </section>

 <section class="card sets full" data-tab="setup">
  <h3>Phone app</h3>
  <p class="hint" style="margin-top:0" id="appinfo"></p>
  <div style="display:flex;gap:10px;flex-wrap:wrap;margin:10px 0 18px">
   <button class="btn ok" id="pushbtn" onclick="enablePush()">Turn on alerts on this device</button>
   <button class="btn" onclick="fetch('/push/test',{method:'POST'})">Send test alert</button>
  </div>
  <p class="hint" id="pushmsg" style="margin-top:-8px"></p>
 </section>
 <section class="card sets full" data-tab="setup">
  <h3>Robot setup</h3>
  <label><input type="checkbox" id="rev_fb" onchange="saveSet()"> Reverse forward / backward</label>
  <label><input type="checkbox" id="swap_sides" onchange="saveSet()"> Swap left / right</label>
  <label><input type="checkbox" id="vision_in_manual" onchange="saveSet()"> Camera monitoring in Manual mode</label>
  <label><input type="checkbox" id="gesture_yes" onchange="saveSet()"> Person can say "yes, lock me" by raising a hand for 2 s</label>
  <label><input type="checkbox" id="patrol" onchange="saveSet()"> Autonomous: move around the room to look for people (floor only — it cannot see edges, so not on a table or sofa)</label>
  <div style="display:flex;flex-wrap:wrap;gap:16px;margin-top:10px">
   <label>Distance scale <input type="number" step="0.01" min="0.2" max="5" id="odom_scale" onchange="saveSet()" style="width:80px;height:auto;padding:5px;background:#0b1020;color:var(--fg);border:1px solid var(--line);border-radius:6px"></label>
   <label>Turn scale <input type="number" step="0.01" min="0.2" max="5" id="yaw_scale" onchange="saveSet()" style="width:80px;height:auto;padding:5px;background:#0b1020;color:var(--fg);border:1px solid var(--line);border-radius:6px"></label>
   <label>Follow distance (m) <input type="number" step="0.1" min="0.6" max="3" id="follow_dist" onchange="saveSet()" style="width:80px;height:auto;padding:5px;background:#0b1020;color:var(--fg);border:1px solid var(--line);border-radius:6px"></label>
  </div>
  <p class="hint">Map calibration: reset the map, drive straight exactly 1 m (tape measure) and read "Robot position". If it shows 0.80 m, set Distance scale = current × 1/0.80. Then spin the robot one full turn on the spot; if the map arrow turned only 300°, set Turn scale = current × 360/300.</p>
  <p class="hint">Saved on the robot. No obstacle sensor is fitted — use Autonomous mode in a clear area.</p>
 </section>
 <section class="card full" data-tab="setup">
  <h3>Status light colours</h3>
  <div class="legend" id="legend"></div>
  <p class="hint">Shown on the NeoPixel strip. With a low battery during another task, the first LED blinks orange.</p>
  <p class="hint">ESP32 reports: <b id="fwinfo">—</b></p>
 </section>
</main>

<nav id="tabs">
 <button data-t="control" class="on"><span>🕹️</span>Control</button>
 <button data-t="activity"><span>🔔</span>Activity<b class="badge" id="evbadge">0</b></button>
 <button data-t="map"><span>🗺️</span>Map</button>
 <button data-t="setup"><span>⚙️</span>Setup</button>
</nav>
<div id="ask"><div class="box">
 <img id="askimg" alt="person found">
 <h2>Should I lock this person?</h2>
 <p>ORBY will follow them and watch for falls and emotions.<br>The person can also raise a hand for 2 s to say yes.</p>
 <div class="btns"><button class="btn bad" onclick="answer('no')">No</button><button class="btn ok" onclick="answer('yes')">Yes, lock</button></div>
</div></div>
<div id="zoom" onclick="this.style.display='none'"><img id="zoomimg"></div>

<script>
const $=id=>document.getElementById(id);
let S={}, SET={}, MODE='', lastEv=0, acked=0, holdT=null, actx=null;
const LIGHTS=%%LIGHTS%%;
const LDESC={N:'soft cyan, breathing',S:'blue, running dot',P:'yellow, steady',A:'yellow, blinking',F:'green, steady',E:'purple, pulsing',L:'orange, slow blink',W:'red, slow pulse',X:'red, fast flashing'};
$('legend').innerHTML=Object.keys(LIGHTS).map(k=>'<div><i class="ldot" style="color:'+LIGHTS[k][1]+';background:'+LIGHTS[k][1]+'"></i><b>'+LIGHTS[k][0]+'</b> <span style="color:var(--mute)">— '+LDESC[k]+'</span></div>').join('');
function setLight(m){fetch('/light?mode='+m).then(r=>r.json()).then(d=>{SET.light_mode=d.mode;drawLB()})}
function drawLB(){const cur=SET.light_mode||'auto',opts=[['auto','Auto','linear-gradient(90deg,#3fb8d0,#2fdf5a,#ffb000,#ff2020)']]
 .concat(Object.keys(LIGHTS).map(k=>[k,LIGHTS[k][0],LIGHTS[k][1]])).concat([['O','Off','#000']]);
 $('lbtns').innerHTML=opts.map(o=>'<button class="'+(o[0]===cur?'on':'')+'" onclick="setLight(&quot;'+o[0]+'&quot;)"><i class="ldot" style="background:'+o[2]+';color:'+(o[0]==='O'||o[0]==='auto'?'#888':o[2])+'"></i>'+o[1]+'</button>').join('')}
const STATES={
 IDLE:['#5b6787','Manual control','You are driving the robot'],
 SCANNING:['#4f8cff','Searching the room','Looking for a person'],
 ASKING:['#f5b13d','Person found','Waiting for your answer'],
 LOCKED:['#2fbf71','Locked & following','Watching emotion and falls'],
 SEARCHING:['#f5b13d','Searching','Lost sight of the person — turning to find them'],
 FALL:['#ff4d5e','FALL DETECTED','Robot stopped and is watching the person']};
function pill(id,t,c){const e=$(id);e.textContent=t;e.className='pill '+c}
function beep(){try{actx=actx||new AudioContext();for(let i=0;i<3;i++){const o=actx.createOscillator(),g=actx.createGain();
 o.frequency.value=880;o.connect(g);g.connect(actx.destination);g.gain.value=.2;o.start(actx.currentTime+i*.35);o.stop(actx.currentTime+i*.35+.2)}}catch(e){}}

function setMode(m){fetch('/mode?set='+m)}
// ---- bottom tabs (phone)
let TAB='control', unseen=0;
document.querySelectorAll('#tabs button').forEach(b=>b.onclick=()=>{TAB=b.dataset.t;document.body.dataset.tab=TAB;
 document.querySelectorAll('#tabs button').forEach(x=>x.classList.toggle('on',x===b));
 if(TAB==='activity'){unseen=0;$('evbadge').style.display='none'} if(TAB==='map')drawMap(); window.scrollTo(0,0)});
// ---- installable app + push notifications
const SECURE=window.isSecureContext, STANDALONE=window.matchMedia('(display-mode: standalone)').matches||navigator.standalone;
if(SECURE&&'serviceWorker' in navigator)navigator.serviceWorker.register('/sw.js').catch(()=>{});
function b64u(s){const p='='.repeat((4-s.length%4)%4),b=atob((s+p).replace(/-/g,'+').replace(/_/g,'/'));return Uint8Array.from(b,c=>c.charCodeAt(0))}
async function enablePush(){const m=$('pushmsg');
 try{
  if(!SECURE){m.textContent='Alerts need the secure https:// address of ORBY (see the setup guide).';return}
  if(!('serviceWorker' in navigator)||!('PushManager' in window)){
   m.textContent=/iPhone|iPad/.test(navigator.userAgent)&&!STANDALONE?'On iPhone: first tap Share → Add to Home Screen, open ORBY from the home screen, then press this again.':'This browser does not support push alerts.';return}
  const k=await(await fetch('/push/key')).json();
  if(!k.enabled){m.textContent='Alerts are not set up on the robot yet (run install.sh again on the Pi).';return}
  const perm=await Notification.requestPermission();
  if(perm!=='granted'){m.textContent='Notifications were blocked. Allow them in the phone settings for ORBY.';return}
  const reg=await navigator.serviceWorker.ready;
  const sub=await reg.pushManager.subscribe({userVisibleOnly:true,applicationServerKey:b64u(k.key)});
  await fetch('/push/subscribe',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(sub)});
  m.textContent='✓ Alerts are on for this device. You will be notified about falls and lock requests, even with the app closed.';
  $('pushbtn').textContent='Alerts on ✓';
 }catch(e){m.textContent='Could not turn on alerts: '+e.message}}
(function(){const i=$('appinfo');
 if(STANDALONE)i.textContent='Running as an installed app.';
 else if(/iPhone|iPad/.test(navigator.userAgent))i.textContent='Install: tap Share (□↑) → "Add to Home Screen", then open ORBY from the home screen.';
 else if(/Android/.test(navigator.userAgent))i.textContent='Install: tap ⋮ → "Install app" (or "Add to Home screen").';
 else i.textContent='Open this page on your phone to install ORBY as an app.';})();
// ---- the camera stream stops when the phone sleeps; restart it on return
document.addEventListener('visibilitychange',()=>{if(!document.hidden){$('cam').src='/video_feed?'+Date.now();poll();pollEv()}});
function calEmo(){fetch('/emotion_calibrate');pill('emotion','calibrating — relaxed face, look at camera','y')}
async function drawMap(){try{const D=await(await fetch('/map_data')).json();const cv=$('map');
 const W=cv.clientWidth,H=cv.clientHeight,dpr=window.devicePixelRatio||1;cv.width=W*dpr;cv.height=H*dpr;
 const g=cv.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,H);
 const pts=D.path.concat(D.marks.map(m=>[m.x,m.y])).concat([[D.robot.x,D.robot.y]]);
 let x0=Math.min(...pts.map(p=>p[0])),x1=Math.max(...pts.map(p=>p[0])),y0=Math.min(...pts.map(p=>p[1])),y1=Math.max(...pts.map(p=>p[1]));
 const span=Math.max(x1-x0,y1-y0,2)*1.2,cx=(x0+x1)/2,cy=(y0+y1)/2,sc=Math.min(W,H)/span;
 const X=x=>W/2+(x-cx)*sc, Y=y=>H/2-(y-cy)*sc;
 // grid every 0.5 m
 g.strokeStyle='#1b2340';g.lineWidth=1;const step=span>12?2:(span>5?1:0.5);
 for(let gx=Math.floor((cx-span)/step)*step;gx<cx+span;gx+=step){g.beginPath();g.moveTo(X(gx),0);g.lineTo(X(gx),H);g.stroke()}
 for(let gy=Math.floor((cy-span)/step)*step;gy<cy+span;gy+=step){g.beginPath();g.moveTo(0,Y(gy));g.lineTo(W,Y(gy));g.stroke()}
 g.fillStyle='#5b6787';g.font='11px system-ui';g.fillText('grid '+step+' m',8,H-8);
 // path
 g.strokeStyle='#f5a623';g.lineWidth=2.5;g.beginPath();D.path.forEach((p,i)=>i?g.lineTo(X(p[0]),Y(p[1])):g.moveTo(X(p[0]),Y(p[1])));g.stroke();
 // start
 g.fillStyle='#8d98b5';g.beginPath();g.arc(X(0),Y(0),4,0,7);g.fill();g.fillText('start',X(0)+6,Y(0)-6);
 // marks
 for(const m of D.marks){const px=X(m.x),py=Y(m.y);
  if(m.k==='seen'){g.fillStyle='rgba(106,168,255,.55)';g.beginPath();g.arc(px,py,4,0,7);g.fill()}
  else if(m.k==='lock'||m.k==='found'||m.k==='up'){g.fillStyle='#2fbf71';g.beginPath();g.moveTo(px,py-8);g.lineTo(px+7,py);g.lineTo(px,py+8);g.lineTo(px-7,py);g.fill()}
  else if(m.k==='fall'){g.strokeStyle='#ff4d5e';g.lineWidth=3;g.beginPath();g.moveTo(px-7,py-7);g.lineTo(px+7,py+7);g.moveTo(px+7,py-7);g.lineTo(px-7,py+7);g.stroke();g.fillStyle='#ff4d5e';g.fillText('fall '+m.t,px+9,py-8)}
  else if(m.k==='obstacle'){g.fillStyle='#9aa3b8';g.fillRect(px-5,py-5,10,10)}
  else {g.strokeStyle='#f5b13d';g.lineWidth=2;g.beginPath();g.arc(px,py,6,0,7);g.stroke()}}
 // robot
 const rx=X(D.robot.x),ry=Y(D.robot.y),th=D.robot.th;g.fillStyle='#4f8cff';g.beginPath();
 g.moveTo(rx+12*Math.cos(th),ry-12*Math.sin(th));g.lineTo(rx+7*Math.cos(th+2.5),ry-7*Math.sin(th+2.5));g.lineTo(rx+7*Math.cos(th-2.5),ry-7*Math.sin(th-2.5));g.fill();
 const s=D.stats;$('mdist').textContent=s.distance_m.toFixed(2)+' m';$('mext').textContent=s.extent_m[0].toFixed(1)+' × '+s.extent_m[1].toFixed(1)+' m';
 $('msee').textContent=s.sightings;$('mfall').textContent=s.falls;$('mpos').textContent=D.robot.x.toFixed(2)+', '+D.robot.y.toFixed(2)+' m'
}catch(e){}}
function estop(){fetch('/stop')}
function answer(a){fetch('/answer?a='+a);$('ask').style.display='none'}
function ack(){acked=S.fall_count||0;$('banner').style.display='none'}
function drive(d){fetch('/drive?cmd='+d+'&spd='+$('speed').value)}
function hold(d){drive(d);clearInterval(holdT);if(d!=='S')holdT=setInterval(()=>drive(d),200)}
function rel(){clearInterval(holdT);drive('S')}
document.querySelectorAll('.pad button').forEach(b=>{const d=b.dataset.d;
 b.addEventListener('pointerdown',e=>{e.preventDefault();hold(d)});
 ['pointerup','pointerleave','pointercancel'].forEach(ev=>b.addEventListener(ev,()=>{if(d!=='S'&&holdT)rel()}))});
const KEYS={ArrowUp:'F',ArrowDown:'B',ArrowLeft:'L',ArrowRight:'R',w:'F',s:'B',a:'L',d:'R',W:'F',S:'B',A:'L',D:'R'};
document.addEventListener('keydown',e=>{if(MODE!=='MANUAL')return;const m=KEYS[e.key];if(m&&!e.repeat){e.preventDefault();hold(m)}if(e.key===' '){e.preventDefault();rel()}});
document.addEventListener('keyup',e=>{if(KEYS[e.key])rel()});

async function loadSet(){SET=await(await fetch('/settings')).json();
 $('rev_fb').checked=SET.invert_left&&SET.invert_right;
 for(const k of ['swap_sides','vision_in_manual','gesture_yes','patrol'])$(k).checked=!!SET[k];
 $('odom_scale').value=SET.odom_scale;$('yaw_scale').value=SET.yaw_scale;$('follow_dist').value=SET.follow_dist;
 $('lbright').value=SET.light_bright||50;$('lbv').innerText=SET.light_bright||50;drawLB()}
async function saveSet(){const r=$('rev_fb').checked,b={invert_left:r,invert_right:r};
 for(const k of ['swap_sides','vision_in_manual','gesture_yes','patrol'])b[k]=$(k).checked;
 b.odom_scale=parseFloat($('odom_scale').value)||1;b.yaw_scale=parseFloat($('yaw_scale').value)||1;b.follow_dist=parseFloat($('follow_dist').value)||1.2;
 SET=await(await fetch('/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)})).json()}

function render(){
 const M=S.mode, A=S.auto, V=M==='AUTONOMOUS'||SET.vision_in_manual;
 if(M!==MODE){MODE=M;$('bMANUAL').className=M==='MANUAL'?'on':'';$('bAUTONOMOUS').className=M==='AUTONOMOUS'?'on':'';
  $('manualCard').style.display=M==='MANUAL'?'':'none';$('autoCard').style.display=M==='AUTONOMOUS'?'':'none';
  if(M==='MANUAL'){$('manualCard').removeAttribute('data-hide');$('autoCard').setAttribute('data-hide','')}
  else{$('autoCard').removeAttribute('data-hide');$('manualCard').setAttribute('data-hide','')}}
 const st=STATES[M==='MANUAL'?'IDLE':A]||STATES.IDLE;
 $('sdot').style.background=st[0];$('stitle').textContent=st[1];$('ssub').textContent=(M!=='MANUAL'&&A==='SCANNING'&&S.patrol)?'Looking for a person — '+S.patrol:st[2];
 $('fwinfo').textContent=S.fw_info||'waiting for the ESP32…';$('fwinfo2').textContent=S.fw_info||'waiting…';$('fwinfo2').style.color=/old|WITHOUT/.test(S.fw_info||'')?'var(--bad)':'';$('fwinfo').style.color=/old|WITHOUT/.test(S.fw_info||'')?'var(--bad)':'';
 // locked person
 if(S.locked&&S.lock_img){pill('lockbox','locked since '+S.lock_since,'g');$('lockview').style.display='flex';
  $('lockimg').src='/snap/'+S.lock_img;$('locksince').textContent='since '+S.lock_since+(S.match!==null?'  ·  match '+Math.round(S.match*100)+'%':'');
  $('autohelp').style.display='none'}
 else{pill('lockbox',M==='AUTONOMOUS'?'none yet':'— (Autonomous only)','n');$('lockview').style.display='none';$('autohelp').style.display=''}
 if(!V){pill('person','camera monitoring off','n');pill('emotion','off','n');pill('falls','off','n');$('emobars').style.display='none'}
 else{pill('person',S.person?'yes'+(S.person_dist?' · '+S.person_dist.toFixed(1)+' m':''):'no one in view',S.person?'g':'n');
  const EM=S.emotion,learning=EM.startsWith('Learning')||EM.startsWith('Calibrating');
  const note=/^(Too far|Face )/.test(EM);
  pill('emotion',EM==='—'?'no face visible':EM+(S.emo_conf?' · '+S.emo_conf+'%':''),EM==='—'||note?'n':(learning?'y':'g'));
  const sc=S.emo_scores||{},ks=Object.keys(sc);$('emobars').style.display=ks.length?'grid':'none';
  $('emobars').innerHTML=ks.map(k=>'<span>'+k+'</span><div class="b"><i class="'+(sc[k]>=100?'hit':'')+'" style="width:'+Math.min(100,sc[k]*2/3)+'%"></i></div>').join('');
  if(S.fall)pill('falls','⚠ FALL','r');else if(S.fall_pending)pill('falls','person down — checking','y');else pill('falls','no fall','g')}
 $('fps').textContent=S.fps+' FPS';
 const L=S.light==='O'?['Off','#000']:(LIGHTS[S.light]||['—','#5b6787']);$('lname').textContent=L[0];$('ldot').style.background=L[1];$('ldot').style.color=L[1];
 if(S.cpu_temp!=null)pill('ptemp',S.cpu_temp.toFixed(0)+' °C'+(S.cpu_temp>=80?' — too hot, slowing down':S.cpu_temp>=75?' — hot, slowing down':' · '+(S.proc_fps||'')+' fps'),S.cpu_temp>=80?'r':S.cpu_temp>=70?'y':'g');
 if(!S.has_dist)pill('obst','no distance sensor (bump detection only)','n');else pill('obst',S.dist!=null?(S.dist>=1.9?'clear':S.dist.toFixed(2)+' m'):'—',S.obstacle?'r':(S.dist!=null&&S.dist<0.6?'y':'g'));
 if(S.low_batt)pill('batt','LOW — '+S.power_note,'r');else if(S.batt_v)pill('batt',S.batt_v.toFixed(2)+' V','g');else pill('batt','OK (no voltage sensor)','n');
 if(S.link)pill('link','connected','g');else if(S.lines_rx>0)pill('link','unknown data','r');else pill('link','not connected','r');
 $('linkinfo').textContent=S.link?'':(S.serial_status+(S.last_raw?' | last: '+S.last_raw:''));
 // ask dialog
 if(M==='AUTONOMOUS'&&A==='ASKING'&&S.ask_img){if($('ask').style.display!=='flex'){$('askimg').src='/snap/'+S.ask_img;$('ask').style.display='flex';beep()}}
 else $('ask').style.display='none';
 // locked person out of sight
 const ML=S.missing_level||0;
 if(M==='AUTONOMOUS'&&ML>=1&&ML<3){$('missbar').style.display='block';
  $('missbar').textContent='⚠ ALERT '+ML+': locked person not seen for '+S.missing_s+' s — possible fall. '+(ML===1?'ORBY is searching.':'Please check on them.');
  if(ML!==window._ml){beep();if(navigator.vibrate)navigator.vibrate([300,150,300])}}
 else $('missbar').style.display='none';
 window._ml=ML;
 if(ML>=3&&S.fall_count>acked)$('btime').textContent='— not seen for 2 min';
 // fall banner
 if(S.fall_count>acked){$('banner').style.display='flex';$('btime').textContent='at '+S.fall_time;
  if(ML>=3)$('btime').textContent='at '+S.fall_time+' — locked person not seen for 2 min';
  if(S.fall||ML>=3){beep();if(navigator.vibrate)navigator.vibrate([400,150,400])}}
}
async function poll(){try{S=await(await fetch('/state')).json();render()}catch(e){}}
async function pollEv(){try{const evs=await(await fetch('/events?after='+lastEv)).json();if(!evs.length)return;
 const L=$('log'),first=lastEv===0;if(first)L.innerHTML='';
 for(const e of evs){lastEv=e.id;const d=document.createElement('div');d.className='ev '+e.kind;
  d.innerHTML='<time>'+e.t+'</time><div class="tx"></div>'+(e.img?'<img src="/snap/'+e.img+'">':'');
  d.querySelector('.tx').textContent=e.text;
  const im=d.querySelector('img');if(im)im.onclick=()=>{$('zoomimg').src=im.src;$('zoom').style.display='flex'};
  L.prepend(d);if(TAB!=='activity'&&!first&&window.innerWidth<=700){unseen++;$('evbadge').textContent=unseen;$('evbadge').style.display='inline'}}}catch(e){}}
loadSet();poll();pollEv();drawMap();setInterval(poll,500);setInterval(pollEv,1000);setInterval(drawMap,1000);
</script></body></html>"""


@app.route("/")
def index():
    return render_template_string(DASH.replace("%%LIGHTS%%", json.dumps(LIGHTS)))


@app.route("/video_feed")
def video_feed():
    def gen():
        VIEWERS[0] += 1
        try:
            last = None
            while True:
                with jpeg_lock:
                    j = latest_jpeg[0]
                if j is None or j is last:
                    time.sleep(0.03)
                    continue
                last = j
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
        finally:
            VIEWERS[0] -= 1
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/drive")
def drive_route():
    with state_lock:
        mode = state["mode"]
    if mode != "MANUAL":
        return jsonify(ok=False, reason="drive pad works in MANUAL mode only")
    cmd = request.args.get("cmd", "S")[:1].upper()
    try:
        spd = max(0, min(255, int(request.args.get("spd", CONFIG["base_speed"]))))
    except ValueError:
        spd = CONFIG["base_speed"]
    motors.send("S" if cmd not in "FBLR" else f"{cmd},{spd}")
    return jsonify(ok=True)


@app.route("/mode")
def mode_route():
    m = request.args.get("set", "MANUAL").upper()
    m = {"MONITOR": "MANUAL", "FOLLOW": "AUTONOMOUS", "AUTO": "AUTONOMOUS"}.get(m, m)
    if m in ("MANUAL", "AUTONOMOUS"):
        motors.stop()
        with state_lock:
            state["mode"] = m
    return jsonify(ok=True, mode=m)


@app.route("/stop")
def stop_route():
    with state_lock:
        was = state["mode"]
        state.update(mode="MANUAL", auto="IDLE", ask_img=None)
    motors.stop()
    if was != "MANUAL":
        log_event("warn", "STOP pressed — robot stopped, switched to Manual")
    return jsonify(ok=True)


@app.route("/answer")
def answer_route():
    a = request.args.get("a", "").lower()
    if autonomy and a in ("yes", "no"):
        autonomy.say(a)
    return jsonify(ok=True)


@app.route("/unlock")
def unlock_route():
    if autonomy:
        autonomy.unlock()
    return jsonify(ok=True)


@app.route("/events")
def events_route():
    try:
        after = int(request.args.get("after", 0))
    except ValueError:
        after = 0
    with _ev_lock:
        out = [e for e in EVENTS if e["id"] > after]
    return jsonify(out)


@app.route("/snap/<int:sid>")
def snap_route(sid):
    with _ev_lock:
        b = SNAPS.get(sid)
    if b is None:
        abort(404)
    return Response(b, mimetype="image/jpeg")


@app.route("/settings", methods=["GET", "POST"])
def settings_route():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        for k, v in data.items():
            if k in FLOAT_SETTINGS:
                try:
                    SETTINGS[k] = max(0.2, min(5.0, float(v)))
                except (TypeError, ValueError):
                    pass
            elif k in SETTINGS and isinstance(SETTINGS[k], bool):
                SETTINGS[k] = bool(v)               # only on/off settings are set here
        clean_settings()
        save_settings()
        motors.apply_inversion()
        motors.stop()
    return jsonify(SETTINGS)


@app.route("/manifest.webmanifest")
def manifest_route():
    return Response(json.dumps(MANIFEST), mimetype="application/manifest+json")


@app.route("/sw.js")
def sw_route():
    return Response(SW_JS, mimetype="application/javascript",
                    headers={"Cache-Control": "no-cache"})


@app.route("/icon-<int:size>.png")
def icon_route(size):
    if size not in (180, 192, 512):
        abort(404)
    return Response(icon_bytes(size), mimetype="image/png")


@app.route("/apple-touch-icon.png")
def apple_icon_route():
    return Response(icon_bytes(180), mimetype="image/png")


@app.route("/push/key")
def push_key_route():
    return jsonify(enabled=bool(HAVE_PUSH and PUSH_KEY), key=PUSH_KEY,
                   phones=len(_load_subs()) if HAVE_PUSH else 0)


@app.route("/push/subscribe", methods=["POST"])
def push_subscribe_route():
    sub = request.get_json(silent=True) or {}
    if not sub.get("endpoint"):
        return jsonify(ok=False), 400
    with _subs_lock:
        subs = [s for s in _load_subs() if s.get("endpoint") != sub["endpoint"]]
        subs.append(sub)
        _save_subs(subs)
    log_event("info", "A phone turned on ORBY notifications")
    push_notify("ORBY notifications on", "You will be alerted about falls and lock requests.",
                tag="welcome")
    return jsonify(ok=True, phones=len(subs))


@app.route("/push/test", methods=["POST"])
def push_test_route():
    push_notify("ORBY test", "Notifications are working on this phone.", tag="test")
    return jsonify(ok=True)


@app.route("/light")
def light_route():
    """Status light from the dashboard: mode=auto|N|S|P|A|F|E|L|X|O, bright=5..255"""
    m = request.args.get("mode")
    if m in ("auto",) or (m and m in LIGHTS) or m == "O":
        SETTINGS["light_mode"] = m
    b = request.args.get("bright")
    if b is not None:
        try:
            SETTINGS["light_bright"] = max(5, min(255, int(b)))
        except ValueError:
            pass
    save_settings()
    motors.last_light = None                          # send now
    return jsonify(mode=SETTINGS["light_mode"], bright=SETTINGS["light_bright"])


@app.route("/emotion_calibrate")
def emotion_calibrate():
    if emotion_thread:
        emotion_thread.calibrate()
    return jsonify(ok=True)


@app.route("/map_data")
def map_data():
    with map_lock:
        path = [[p[1], p[2]] for p in ODOM.path]
        marks = list(ODOM.marks)
        rob = {"x": round(ODOM.x, 3), "y": round(ODOM.y, 3), "th": round(ODOM.th, 3)}
        dist = ODOM.dist
    xs = [p[0] for p in path] + [m["x"] for m in marks]
    ys = [p[1] for p in path] + [m["y"] for m in marks]
    stats = {"distance_m": round(dist, 2),
             "extent_m": [round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2)] if xs else [0, 0],
             "sightings": sum(1 for m in marks if m["k"] == "seen"),
             "falls": sum(1 for m in marks if m["k"] == "fall")}
    return jsonify(robot=rob, path=path, marks=marks, stats=stats)


@app.route("/map.csv")
def map_csv():
    rows = ["time,type,x_m,y_m"]
    with map_lock:
        for tt, x, y in ODOM.path:
            rows.append(f"{time.strftime('%H:%M:%S', time.localtime(tt))},path,{x},{y}")
        for m in ODOM.marks:
            rows.append(f"{m['t']},{m['k']},{m['x']},{m['y']}")
    return Response("\n".join(rows) + "\n", mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=orby_map.csv"})


@app.route("/map_reset")
def map_reset_route():
    reset_map()
    log_event("info", "Map and robot position reset")
    return jsonify(ok=True)


@app.route("/state")
def state_route():
    with state_lock:
        s = dict(state)
    s["link"] = (time.time() - motors.last_telem) < 2.0
    return jsonify(s)


if __name__ == "__main__":
    import socket
    _s = socket.socket()
    _s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # same rule as the web server
    try:
        _s.bind(("0.0.0.0", 5000))
    except OSError:
        print("\n!! Port 5000 is already in use - another ORBY (or the old server.py) is running.")
        print("   Use ./run.sh, which stops the running copy first, or: pkill -f orby_app.py\n")
        os._exit(1)
    finally:
        _s.close()
    push_setup()
    threading.Thread(target=worker, daemon=True).start()
    log_event("info", "ORBY started")
    print("ORBY dashboard on http://0.0.0.0:5000  (Ctrl+C to stop)")
    app.run(host="0.0.0.0", port=5000, threaded=True)
