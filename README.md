# ORBY — An Elderly Care Personal Assistant Robot

ORBY is a low-cost AI companion robot for elderly people who live alone. It moves around the home, **detects falls**, **recognises facial emotions** and **follows the person**, and lets a family member **watch and drive it remotely** from a web dashboard on a laptop or phone.

All video is processed **on the robot** (Raspberry Pi 4), so no camera images leave the home.

<p align="center">
  <img src="media/result_following.jpeg" height="280" alt="ORBY robot with its status light on">
  <img src="media/prototype_1.png" height="280" alt="ORBY design, front view (CAD)">
  <img src="media/prototype_2.png" height="280" alt="ORBY design, side view (CAD)">
</p>
<p align="center"><i>Left: the ORBY robot. Middle and right: the CAD design, front and side.</i></p>

> Final-year major project, Department of Robotics and Automation Engineering,
> Sahyadri College of Engineering & Management (SCEM), Mangaluru, 2025-26.

---

## Contents

- [Features](#features)
- [Hardware](#hardware)
- [How it works](#how-it-works)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Documents](#documents)
- [Future work](#future-work)
- [Team](#team)
- [License](#license)

---

## Features

| Feature | What it does |
|---|---|
| **Manual mode** | Drive the robot from a browser (buttons, keyboard or phone) with live video |
| **Autonomous mode** | Patrols the room, finds a person, asks *"should I lock this person?"*, then follows only that person |
| **Fall detection** | Body pose (MediaPipe, 33 landmarks): a fast drop followed by lying still for 3 s raises an alarm with a snapshot |
| **Emotion detection** | Face analysis (MediaPipe Face Landmarker): Happy, Sad, Surprised, Angry, Fear, Disgust, Neutral |
| **Person following** | Keeps about 1.2 m from the locked person using distance from shoulder width and torso length |
| **Missing-person alarms** | Locked person out of sight: alert at 30 s and 1 min, fall alarm at 2 min |
| **Obstacle handling** | Bump detection (wheel encoders + camera); optional VL53L0X laser or HC-SR04 ultrasonic sensor for avoidance |
| **Status light** | NeoPixel strip: a different colour for idle, scanning, person found, following, emotion, low battery and fall |
| **OLED face** | Animated eyes that look at the person and show the robot's mood and status |
| **Remote access** | Secure from anywhere through a Tailscale VPN; the dashboard installs on a phone as an app (PWA) |
| **Safety** | ESP32 stops the motors if commands stop for 500 ms; soft-start; CPU temperature and power monitoring |

## Hardware

| Component | Role |
|---|---|
| Raspberry Pi 4 Model B (4 GB) | Main computer: vision AI, decisions, web dashboard |
| ESP32-S3 | Motor control, wheel encoders, odometry, LED strip, OLED |
| TB6612FNG dual H-bridge | Drives the two DC gear motors |
| N20 DC gear motors with encoders (×2) | Differential drive |
| Raspberry Pi Camera V2 (NoIR) | The robot's eyes |
| 2S Li-ion battery (7.4 V, 2200 mAh) + MP1584 buck converter (5 V) | Power |
| NeoPixel LED strip (27 LEDs) | Status light |
| 0.96" SSD1306 OLED (I2C) | Robot face |

**Total hardware cost: about ₹ 19,997.**

<p align="center"><img src="docs/diagrams/orby_block_diagram.png" width="720" alt="ORBY block diagram"></p>
<p align="center"><i>Block diagram with the role of each component</i></p>

## How it works

<p align="center"><img src="media/architecture.png" width="640" alt="System architecture"></p>

- The **Raspberry Pi 4** captures video, runs the AI (OpenCV + MediaPipe) and serves the **Flask** web dashboard.
- It sends wheel speeds to the **ESP32** over a serial link (115 200 baud). The ESP32 drives the motors through the **TB6612FNG** and reports the robot's position from the wheel encoders.
- The caretaker connects through **Tailscale**, a private encrypted network. No port forwarding is needed.

**Autonomous behaviour (state machine)**

```
SCANNING ──person found──▶ ASKING ──"Yes" (button or raised hand)──▶ LOCKED (follow + monitor)
   ▲                          │ "No"                                    │  ▲
   └──────────────────────────┘                          lost sight ▼  │ found again
                                                                     SEARCHING
LOCKED ──fall detected──▶ FALL (alarm) ──person gets up──▶ LOCKED
```

**Person following (control law)**

```
eₓ = cₓ − W/2          ω = Kₚ · eₓ                (turn towards the person)
e_d = d − d_ref        v = K_d · e_d              (keep the follow distance)
v_left = v + ω         v_right = v − ω
```

| Parameter | Value | Meaning |
|---|---|---|
| Kₚ | 120 PWM | Turning strength (person at the edge of the image) |
| K_d | 130 PWM / m | Forward speed per metre too far away |
| d_ref | 1.2 m | Follow distance (adjustable in the dashboard) |
| Max PWM | 200 / 255 | Speed limit |
| Dead-band | ± 22 px | No turning when the person is almost centred |

**Fall detection:** the body centre drops by more than 0.35 × body height within 2 s. Then "lying" (torso more than 60° from vertical, body wider than tall, or head at hip level) must be seen in 3 of the last 5 frames for 3 s. Sitting down and lying down slowly are not reported as falls.

<p align="center">
  <img src="media/dashboard.png" width="640" alt="Web dashboard">
</p>

## Results

Measured on the robot (see Chapter 4 of the [project report](docs/report/ORBY_Project_Report.pdf)):

| Test | Result |
|---|---|
| Fall detection (20 falls, 30 normal activities) | **Sensitivity 80 %, specificity 100 %, accuracy 92 %** |
| Emotion detection (20 trials each) | Neutral 100 %, Angry 80 %, Happy 30 %, Surprised 30 %, Sad 0 % |
| Person following (20 trials) | 15 / 20 successful, about 1.5 m following distance |
| Frame rate | 27 FPS video only, 12 FPS with fall/emotion, 10.3 FPS following |
| Fall → dashboard alert | about 3 s |
| Battery (mixed use) | about 104 minutes |

> The report figures were measured with the first software version. The current
> code adds a stronger emotion model (52 facial "blendshape" scores), distance-based
> following, multi-frame fall voting, patrol with obstacle handling and missing-person alarms.
> Its accuracy has not been re-measured yet; `software/raspberry-pi/measure.py` does this.

<p align="center">
  <img src="media/result_fall_detected.png" width="420" alt="Fall detected">
  <img src="media/result_following.jpeg" width="420" alt="ORBY following a person">
</p>

## Repository layout

```
ORBY-eldercare-robot/
├── software/raspberry-pi/      Main program for the Raspberry Pi (dashboard + AI)
│   ├── orby_app.py             The whole robot brain: vision, autonomy, Flask dashboard
│   ├── install.sh              One-time setup (Python env, MediaPipe, face model)
│   ├── selftest.py             Checks camera, ESP32 link and AI models
│   ├── measure.py              Measures the report's test values
│   ├── enable_boot.sh          Start ORBY automatically at power-on
│   └── enable_https.sh         HTTPS through Tailscale (for phone notifications)
├── firmware/esp32/             Arduino firmware for the ESP32-S3
├── simulation/gazebo/          Gazebo world of a furnished room with the ORBY model
├── docs/
│   ├── report/                 Project report (Word + PDF)
│   ├── presentation/           Final presentation (PowerPoint + PDF)
│   ├── proposal/               KSCST student project proposal
│   └── diagrams/               Block diagram (image + Mermaid source)
└── media/                      Photos and figures used in this README
```

## Quick start

1. **ESP32:** flash `firmware/esp32/orby_esp32_v34/orby_esp32_v34.ino`. See [firmware/esp32/README.md](firmware/esp32/README.md).
2. **Raspberry Pi:** copy `software/raspberry-pi/` to the Pi as `~/orby`, then:
   ```bash
   cd ~/orby && ./install.sh     # once (about 10 minutes)
   ./run.sh                      # start ORBY
   ```
3. **Dashboard:** open `http://<pi-address>:5000` in any browser on the same network, or over Tailscale.

Full details: [software/raspberry-pi/README.md](software/raspberry-pi/README.md).

## Documents

| Document | Files |
|---|---|
| Project report | [PDF](docs/report/ORBY_Project_Report.pdf) · [Word](docs/report/ORBY_Project_Report.docx) |
| Presentation | [PDF](docs/presentation/ORBY_Presentation.pdf) · [PowerPoint](docs/presentation/ORBY_Presentation.pptx) |
| KSCST project proposal | [PDF](docs/proposal/ORBY_KSCST_SPP_Proposal.pdf) · [Word](docs/proposal/ORBY_KSCST_SPP_Proposal.docx) |
| Block diagram | [PNG](docs/diagrams/orby_block_diagram.png) · [Mermaid](docs/diagrams/orby_block_diagram.mmd) |

## Future work

- **Smartwatch integration:** heart rate, SpO₂ and SOS as a second alert source
- **Voice interaction:** speaker and microphone for reminders and "Are you okay?" after a fall
- **Automatic charging dock**
- **Mapping and navigation** with IMU + encoders, or LiDAR
- **Recognising family members** (not only by clothing colours)

## Team

| Name | Role |
|---|---|
| _Add name_ | Software, AI and dashboard |
| _Add name_ | Hardware and assembly |
| _Add name_ | |
| _Add name_ | |

**Project guide:** _Add name_

## License

Released under the [MIT License](LICENSE). Free to use, change and share with credit.
