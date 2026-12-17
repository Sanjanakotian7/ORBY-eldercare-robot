#!/usr/bin/env python3
"""ORBY self-test: prints what works on this Pi. Paste the whole output back."""
import os, sys, glob, shutil, subprocess, time
def line(k, v): print(f"  {k:<22} {v}")
print("-------- ORBY SELF-TEST --------")
try: line("Pi model", open("/proc/device-tree/model").read().strip("\x00\n"))
except Exception: line("Pi model", "?")
line("Python", sys.version.split()[0] + "  (" + sys.executable + ")")
for mod in ("flask", "cv2", "numpy", "serial", "mediapipe", "picamera2"):
    try:
        m = __import__(mod); line("module " + mod, "OK " + "")
    except Exception as e:
        line("module " + mod, "MISSING (" + type(e).__name__ + ")")
try:
    import mediapipe as mp
    line("mediapipe.solutions", "OK" if hasattr(mp, "solutions") else "MISSING")
except Exception: pass
_m = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task")
if os.path.exists(_m):
    try:
        from mediapipe.tasks import python as _mt
        from mediapipe.tasks.python import vision as _mv
        _mv.FaceLandmarker.create_from_options(_mv.FaceLandmarkerOptions(
            base_options=_mt.BaseOptions(model_asset_path=_m), output_face_blendshapes=True))
        line("emotion model", "OK (blendshapes)")
    except Exception as e:
        line("emotion model", "present but failed to load: " + str(e)[:60])
else:
    line("emotion model", "MISSING - run ./install.sh (basic emotion method used)")
# camera
exe = shutil.which("rpicam-hello") or shutil.which("libcamera-hello")
if exe:
    try:
        out = subprocess.run([exe, "--list-cameras"], capture_output=True, text=True, timeout=15)
        txt = (out.stdout + out.stderr).strip()
        line("Pi camera", "FOUND" if " : " in txt and "No cameras" not in txt else "NOT DETECTED")
        for l in txt.splitlines()[:6]: print("      " + l)
    except Exception as e: line("Pi camera", "error " + str(e))
else: line("Pi camera", "rpicam tools not installed")
line("USB video devices", ", ".join(sorted(glob.glob("/dev/video*"))[:6]) or "none")
try:
    r = subprocess.run(["lsusb"], capture_output=True, text=True).stdout
    for l in r.splitlines():
        if "hub" not in l.lower(): print("      usb: " + l.split("ID ")[-1])
except Exception: pass
# serial / ESP32
ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
line("USB serial ports", ", ".join(ports) or "NONE - is the ESP32 plugged into the Pi by USB?")
line("GPIO UART", ", ".join(p for p in ("/dev/serial0", "/dev/ttyAMA0", "/dev/ttyS0") if os.path.exists(p)) or "none")
try:
    import serial
    for p in ports:
        try:
            s = serial.Serial(p, 115200, timeout=0.5); time.sleep(2.2)
            boot = s.read(400).decode(errors="replace").strip()
            s.reset_input_buffer(); s.write(b"P\n"); time.sleep(0.4)
            rep = s.read(100).decode(errors="replace").strip(); s.close()
            line("  " + p, ("ORBY firmware answers OK" if "OK" in rep else "no ORBY firmware reply"))
            if boot: print("      boot text: " + boot[:160].replace("\n", " | "))
            if rep and "OK" not in rep: print("      reply: " + rep[:80])
        except Exception as e: line("  " + p, "cannot open: " + str(e))
except Exception: pass
# ESP32 on the Pi's UART pins (existing firmware sends "x,y,yaw,distance")
running = subprocess.run(["pgrep", "-f", "orby_app.py"], capture_output=True).returncode == 0
if running:
    line("ESP32 on /dev/serial0", "skipped - ORBY is running and using the port (that is fine)")
elif os.path.exists("/dev/serial0"):
    try:
        import serial
        s = serial.Serial("/dev/serial0", 115200, timeout=0.5); t0 = time.time(); lines = []
        while time.time() - t0 < 3 and len(lines) < 4:
            l = s.readline().decode(errors="replace").strip()
            if l: lines.append(l)
        s.close()
        line("ESP32 on /dev/serial0", "SENDING DATA" if lines else "silent (ESP32 off, or not wired to the Pi's TX/RX)")
        for l in lines: print("      " + l[:70])
    except Exception as e: line("ESP32 on /dev/serial0", "cannot open: " + str(e))
try:
    t = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout.strip()
    line("CPU", t)
except Exception: pass
free = shutil.disk_usage(os.path.expanduser("~")).free // 2**20
line("Free disk", f"{free} MB")
ip = subprocess.run("tailscale ip -4 2>/dev/null | head -1", shell=True, capture_output=True, text=True).stdout.strip()
line("Dashboard URL", f"http://{ip or '<pi-ip>'}:5000/")
print("-------- END --------")
