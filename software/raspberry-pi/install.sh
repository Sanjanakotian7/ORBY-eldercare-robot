#!/bin/bash
# ORBY one-shot installer for the Raspberry Pi. Safe to re-run.
cd "$(dirname "$0")"
LOG=install.log; : > $LOG
say(){ echo -e "\n=== $* ==="; }

say "1/4 System packages (asks for the Pi password once)"
sudo apt-get update -qq >>$LOG 2>&1
sudo apt-get install -y python3-picamera2 python3-opencv python3-flask python3-serial \
     python3-numpy python3-pip rpicam-apps curl >>$LOG 2>&1 || echo "  (some apt packages failed - see install.log)"
sudo usermod -aG dialout,video "$USER" 2>/dev/null

say "2/4 MediaPipe (vision library)"
# ORBY needs MediaPipe's pose/face "solutions" API (mediapipe 0.10.18).
# That build exists for Python 3.11, not for the Pi's newer system Python,
# so a private Python 3.11 environment is created in ./venv .
PY=/usr/bin/python3
HAS='import mediapipe as mp, cv2, flask, serial; assert hasattr(mp, "solutions")'
if $PY -c "$HAS" 2>/dev/null; then
  echo "  system Python already has everything"
elif [ -x venv/bin/python ] && venv/bin/python -c "$HAS" 2>/dev/null; then
  PY="$PWD/venv/bin/python"; echo "  private environment already set up"
else
  echo "  building private Python 3.11 environment (5-15 min, needs internet)..."
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >>$LOG 2>&1; }
  uv venv --python 3.11 venv >>$LOG 2>&1
  uv pip install --python venv/bin/python "mediapipe==0.10.18" opencv-python-headless \
       flask pyserial "numpy<2" pywebpush >>$LOG 2>&1
  if venv/bin/python -c "$HAS" 2>>$LOG; then
    PY="$PWD/venv/bin/python"; echo "  private environment ready"
  else
    echo "  !! MediaPipe install FAILED. Driving + video still work; vision will not."
    echo "     Last lines of install.log:"; tail -8 $LOG | sed 's/^/     /'
    [ -x venv/bin/python ] && venv/bin/python -c "import cv2, flask, serial" 2>/dev/null && PY="$PWD/venv/bin/python"
  fi
fi
# phone notifications (pywebpush)
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! $PY -c "import pywebpush" 2>/dev/null; then
  echo "  adding phone-notification support..."
  if [ "$PY" = "$PWD/venv/bin/python" ] && command -v uv >/dev/null; then
    uv pip install --python venv/bin/python pywebpush >>$LOG 2>&1
  else
    $PY -m pip install --break-system-packages -q pywebpush >>$LOG 2>&1
  fi
  $PY -c "import pywebpush" 2>/dev/null && echo "  phone notifications ready" || echo "  (phone notifications not available - see install.log)"
fi
echo "$PY" > .python

say "Face model for emotion detection"
# MediaPipe Face Landmarker with blendshapes (52 facial-movement scores, ~3.7 MB)
mkdir -p models
if [ -s models/face_landmarker.task ]; then
  echo "  already present"
elif curl -fsSL -o models/face_landmarker.task \
     https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task; then
  echo "  downloaded ($(du -h models/face_landmarker.task | cut -f1))"
else
  rm -f models/face_landmarker.task
  echo "  !! download failed (no internet?) - emotion will use the basic method"
fi

say "3/4 Start script"
cat > run.sh <<'RUN'
#!/bin/bash
# Start ORBY. Stops any copy that is already running (e.g. the one started at boot),
# because only one program can use the camera and the ESP32 serial port.
cd "$(dirname "$0")"
if pgrep -f "orby_app.py" >/dev/null; then
  echo "Stopping the ORBY that is already running..."
  pkill -f "orby_app.py"
  for i in $(seq 1 20); do pgrep -f "orby_app.py" >/dev/null || break; sleep 0.5; done
  pkill -9 -f "orby_app.py" 2>/dev/null
  pkill -f "rpicam-vid -t 0" 2>/dev/null      # free the camera
  sleep 1
fi
exec $(cat .python) orby_app.py
RUN
chmod +x run.sh 2>/dev/null
echo "  ./run.sh starts ORBY"

say "4/4 Self-test"
$PY selftest.py
