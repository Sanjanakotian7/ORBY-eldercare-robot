#!/usr/bin/env python3
"""
ORBY  -  measurement harness for Chapter 4 results
=====================================================================
Run this WHILE orby_app.py is running. It talks to the dashboard's
HTTP API, walks you through each test, and prints the numbers to type
into the report tables. Nothing is invented - every value comes from
the live robot.

    python3 measure.py fps          # Table 4.4 frame rates
    python3 measure.py latency      # Table 4.4 command delay + CPU temp
    python3 measure.py fall         # Table 4.1 + sensitivity/specificity
    python3 measure.py emotion      # Table 4.2 emotion accuracy
    python3 measure.py battery      # Table 4.5 voltage log (needs a multimeter)

Point it at the Pi (default localhost):
    python3 measure.py fall --host 100.x.x.x
=====================================================================
"""
import sys
import time
import json
import argparse
import subprocess
import urllib.request

BASE = "http://127.0.0.1:5000"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as r:
        return json.load(r)


def set_mode(m):
    get(f"/mode?set={m}")


def cpu_temp():
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"]).decode()
        return float(out.split("=")[1].split("'")[0])
    except Exception:
        try:
            with open("/sys/class/thermal/thermal_zone0/temp") as f:
                return int(f.read()) / 1000.0
        except Exception:
            return None


# ----------------------------------------------------------------- FPS
def _post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)


def _avg_fps(secs=6):
    time.sleep(2.0)
    samples = []
    t0 = time.time()
    while time.time() - t0 < secs:
        samples.append(get("/state")["fps"])
        time.sleep(0.3)
    return sum(samples) / len(samples)


def measure_fps():
    print("Measuring frame rate (about 25 s). Stand in front of the camera.\n")
    orig = get("/settings")
    set_mode("MANUAL")
    _post("/settings", dict(orig, vision_in_manual=False))
    a = _avg_fps()
    print(f"  Manual, camera monitoring OFF (video only) : {a:4.1f} FPS")
    _post("/settings", dict(orig, vision_in_manual=True))
    b = _avg_fps()
    print(f"  Manual, monitoring ON (pose+fall+emotion)  : {b:4.1f} FPS")
    input("\n  Next: AUTONOMOUS mode - the robot will start turning. Clear the area, press Enter...")
    set_mode("AUTONOMOUS")
    c = _avg_fps()
    print(f"  Autonomous (scanning / following)          : {c:4.1f} FPS")
    get("/stop")
    _post("/settings", orig)
    print("\nTable 4.4 ->")
    print(f"  Video stream frame rate (dashboard only)      : {a:.0f} FPS")
    print(f"  Frame rate with fall + emotion detection      : {b:.0f} FPS")
    print(f"  Frame rate in Autonomous (follow) mode        : {c:.0f} FPS")


# ----------------------------------------------------------------- LATENCY
def measure_latency():
    set_mode("MANUAL")
    n = 30
    t = []
    for _ in range(n):
        a = time.time()
        get("/drive?cmd=S&spd=150")
        t.append((time.time() - a) * 1000)
    t.sort()
    med = t[len(t) // 2]
    print(f"Drive command delay (this machine -> Pi): median {med:.0f} ms over {n} calls")
    print("  * Run this ON THE PI (localhost) for the 'local network' row.")
    print("  * Run it on your laptop over Tailscale (--host <pi-ip>) for the 'remote' row.")
    temp = cpu_temp()
    if temp is not None:
        print(f"Raspberry Pi CPU temperature now: {temp:.0f} °C")
        print("  (Run during full load - Manual mode, camera monitoring on, a person in view - for Table 4.4.)")


# ----------------------------------------------------------------- FALL
def measure_fall():
    set_mode("MANUAL")
    _post("/settings", dict(get("/settings"), vision_in_manual=True))
    print("FALL DETECTION TEST (Table 4.1).  Robot held still in MANUAL with camera monitoring on.")
    print("For each row you'll do N trials. After each trial I read the robot's")
    print("fall flag and ask you to confirm. Press Enter to begin each trial.\n")
    activities = [
        ("Forward fall onto mattress", True),
        ("Sideways fall onto mattress", True),
        ("Sitting down on chair", False),
        ("Bending to pick up object", False),
        ("Lying down slowly on bed", False),
    ]
    try:
        N = int(input("Trials per activity [10]: ") or "10")
    except ValueError:
        N = 10
    TP = FP = TN = FN = 0
    table = []
    for name, is_fall in activities:
        print(f"\n--- {name}  ({'FALL' if is_fall else 'normal activity'}) ---")
        detected = 0
        for i in range(1, N + 1):
            input(f"  Trial {i}/{N}: get ready, then press Enter and perform the action...")
            # watch the flag for up to 6 s
            flagged = False
            t0 = time.time()
            while time.time() - t0 < 6:
                if get("/state")["fall"]:
                    flagged = True
                    break
                time.sleep(0.2)
            print("    -> robot reported:", "FALL" if flagged else "no fall")
            if flagged:
                detected += 1
            if is_fall:
                TP += 1 if flagged else 0
                FN += 0 if flagged else 1
            else:
                FP += 1 if flagged else 0
                TN += 0 if flagged else 1
            time.sleep(1.0)  # let the person get up / flag clear
        correct = detected if is_fall else (N - detected)
        table.append((name, N, detected, round(correct / N * 100)))
    print("\n================  TABLE 4.1  ================")
    print(f"{'Activity':32s} Trials  Detected  Correct%")
    for name, n, det, pct in table:
        print(f"{name:32s} {n:^6d} {det:^8d} {pct:^7d}")
    sens = TP / (TP + FN) * 100 if TP + FN else 0
    spec = TN / (TN + FP) * 100 if TN + FP else 0
    acc = (TP + TN) / (TP + TN + FP + FN) * 100
    print(f"\nTP={TP} FN={FN} TN={TN} FP={FP}")
    print(f"Sensitivity = {sens:.0f} %   Specificity = {spec:.0f} %   Accuracy = {acc:.0f} %")
    print("Type these into Table 4.1 and the sentence under eq. 4.2.")
    set_mode("MANUAL")


# ----------------------------------------------------------------- EMOTION
def measure_emotion():
    set_mode("MANUAL")
    _post("/settings", dict(get("/settings"), vision_in_manual=True))
    print("EMOTION TEST (Table 4.2). Robot held still in MANUAL. Sit in front of the camera.\n")
    exprs = ["Happy", "Sad", "Surprised", "Angry", "Neutral"]
    try:
        N = int(input("Trials per expression [20]: ") or "20")
    except ValueError:
        N = 20
    rows = []
    for exp in exprs:
        print(f"\n--- Show: {exp} ---")
        correct = 0
        for i in range(1, N + 1):
            input(f"  Trial {i}/{N}: make a clear '{exp}' face, hold it, press Enter...")
            time.sleep(1.0)  # let the 10-frame smoother settle
            got = get("/state")["emotion"]
            ok = got.lower() == exp.lower()
            print(f"    -> robot read: {got}  {'OK' if ok else 'x'}")
            correct += 1 if ok else 0
        rows.append((exp, N, correct, round(correct / N * 100)))
    print("\n================  TABLE 4.2  ================")
    print(f"{'Expression':12s} Trials  Correct  Accuracy%")
    for e, n, c, p in rows:
        print(f"{e:12s} {n:^6d} {c:^7d} {p:^8d}")
    overall = sum(c for _, _, c, _ in rows) / sum(n for _, n, _, _ in rows) * 100
    print(f"Overall accuracy = {overall:.0f} %")
    set_mode("MANUAL")


# ----------------------------------------------------------------- BATTERY
def measure_battery():
    print("BATTERY TEST (Table 4.5). You read the pack voltage with a multimeter.")
    print("Keep the robot running (Autonomous mode, or Manual with camera monitoring on). Enter the voltage when asked.\n")
    rows = []
    t0 = time.time()
    minute = 0
    try:
        while True:
            v = input(f"t = {minute:3d} min  -> pack voltage (V), or 'q' to finish: ").strip()
            if v.lower() == "q":
                break
            mode = get("/state")["mode"]
            rows.append((minute, v, mode))
            minute += 10
            print("   waiting 10 minutes... (Ctrl+C to stop early, then run again)")
            # sleep in small steps so Ctrl+C is responsive
            for _ in range(600):
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    print("\n================  TABLE 4.5  ================")
    print("Time(min)  Voltage  Mode")
    for m, v, mode in rows:
        print(f"{m:^9d}  {v:^7s}  {mode}")
    if rows:
        print(f"\nTotal runtime so far: {rows[-1][0]} min (continue until cut-off ~6.0 V).")


CMDS = {"fps": measure_fps, "latency": measure_latency, "fall": measure_fall,
        "emotion": measure_emotion, "battery": measure_battery}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=list(CMDS))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default="5000")
    args = ap.parse_args()
    global BASE
    BASE = f"http://{args.host}:{args.port}"
    try:
        get("/state")
    except Exception as e:
        print(f"Cannot reach ORBY at {BASE} - is orby_app.py running?  ({e})")
        sys.exit(1)
    CMDS[args.test]()


if __name__ == "__main__":
    main()
