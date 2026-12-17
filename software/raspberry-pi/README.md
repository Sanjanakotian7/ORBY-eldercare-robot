# ORBY — Raspberry Pi software

`orby_app.py` is the complete robot program. It contains:
- the camera pipeline
- the AI: person detection, fall detection, emotion detection, following
- the autonomous behaviour
- the link to the ESP32
- the Flask web dashboard, including the phone app

## Requirements

- Raspberry Pi 4 (4 GB) with Raspberry Pi OS (64-bit, Bookworm)
- Raspberry Pi Camera V2 (NoIR) on the CSI port
- ESP32-S3 with the ORBY firmware, wired to the Pi serial port (`/dev/serial0`, 115 200 baud)
- Internet access once, for the install

## Install (once)

Copy this folder to the Pi as `~/orby`, then:

```bash
cd ~/orby
./install.sh
```

The installer:
- creates a private Python 3.11 environment (needed by MediaPipe 0.10.18)
- installs OpenCV, MediaPipe, Flask, pyserial and pywebpush
- downloads the MediaPipe **face landmarker** model into `models/`
- writes `run.sh`
- runs `selftest.py`

## Run

```bash
cd ~/orby && ./run.sh           # start (stops any copy already running)
```

Then open the dashboard: `http://<pi-address>:5000`.

| Task | Command |
|---|---|
| Stop | `Ctrl + C`, or `pkill -f orby_app.py` |
| Start at every boot | `./enable_boot.sh`, log in `orby.log` |
| Hardware check | `$(cat .python) selftest.py` (stop ORBY first) |
| Phone notifications (HTTPS) | `./enable_https.sh` (needs HTTPS enabled in the Tailscale admin console) |
| Power / temperature | `vcgencmd get_throttled` · `vcgencmd measure_temp` |

## Dashboard

- **Manual / Autonomous** switch and a big **STOP** button
- Live video with the pose skeleton, plus status cards:
  - person in view and distance
  - emotion, with score bars
  - fall status
  - status light
  - battery
  - Pi temperature
  - obstacle distance
- "Should I lock this person?" pop-up with a snapshot; the person can also answer by raising a hand for 2 s
- Activity log with snapshots, an odometry map with CSV export, and settings:
  - motor direction
  - follow distance
  - patrol on/off
  - light colour and brightness
- Works on phones; can be added to the home screen as an app

## Measuring the report values

Run in a second terminal while ORBY is running:

```bash
$(cat .python) measure.py fps        # frame rates
$(cat .python) measure.py latency    # command delay, CPU temperature
$(cat .python) measure.py fall       # fall test table, sensitivity / specificity / accuracy
$(cat .python) measure.py emotion    # emotion accuracy table
$(cat .python) measure.py battery    # battery voltage log
```

## Main settings

All tuning values are in the `CONFIG` dictionary at the top of `orby_app.py`. The most useful ones:

| Key | Default | Meaning |
|---|---|---|
| `follow_band_m`, `follow_v_gain`, `follow_turn_kp` | 0.15, 130, 120 | Following control |
| `torso_angle_th`, `fall_drop`, `fall_confirm_s` | 60°, 0.35, 3 s | Fall detection |
| `emo_th` | per emotion | Emotion thresholds (above the person's neutral face) |
| `missing_alarm_s` | (30, 60, 120) | Missing-person alert 1, alert 2, fall |
| `fps_active`, `fps_idle`, `hot_c` | 8, 3, 75 °C | CPU load and temperature guard |

Settings changed in the dashboard are saved to `settings.json`.
