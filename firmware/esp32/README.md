# ORBY — ESP32-S3 firmware

The firmware runs the motors, wheel encoders, NeoPixel status light, OLED face and optional distance sensor. It takes commands from the Raspberry Pi over serial.

## Upload

1. Arduino IDE → Boards Manager → install **esp32 by Espressif** (tested with 3.3.x).
2. Library Manager → install:
   - **Adafruit NeoPixel**
   - **Adafruit SSD1306**
   - **Adafruit GFX Library**
   - *(only with the laser sensor)* **Adafruit_VL53L0X**
3. Open `orby_esp32_v34/orby_esp32_v34.ino`. It must be the only `.ino` file in its folder.
4. Board: **ESP32S3 Dev Module**. Click Upload.

At power-on the strip flashes red → green → blue and the OLED shows **ORBY**.

## Wiring

| Signal | ESP32-S3 GPIO |
|---|---|
| Left motor PWMA / AIN1 / AIN2 | 6 / 4 / 5 |
| Right motor PWMB / BIN1 / BIN2 | 18 / 7 / 15 |
| Left encoder A / B | 40 / 41 |
| Right encoder A / B | 42 / 2 |
| Serial to Pi (TX / RX) | 43 / 44 |
| NeoPixel DIN (27 LEDs) | 38 |
| OLED SDA / SCL (I2C) | 21 / 47 |
| VL53L0X SDA / SCL (optional, same bus) | 21 / 47 |
| TB6612 STBY | 3.3 V |

The TB6612 VM pin goes to the battery (7.4 V). The Pi and the LEDs take 5 V from the buck converter. **All grounds are common.**

## Serial commands (115 200 baud)

| Command | Action |
|---|---|
| `D,<left>,<right>` | Wheel speeds −255..255 |
| `F,<spd>` `B,<spd>` `L,<spd>` `R,<spd>` `S` | Forward, back, spin left, spin right, stop |
| `I,<invL>,<invR>` | Reverse a motor's direction |
| `C,<state>,<lowbatt>,<brightness>` | Status light |
| `E,<face>,<gaze>,<text>` | OLED face, gaze −8..8, one line of text |
| `P` | Info, e.g. `OK ORBY v3.4 strip=yes pin=38 n=27 sonar=no tof=no oled=yes` |
| `Q` | Raw encoder counts |

Telemetry: `x,y,yaw,distance`. The distance is −1 when no sensor is fitted. Safety: the motors stop if no command arrives for 500 ms.

## Status light colours

| Colour | Meaning |
|---|---|
| Cyan, breathing | Neutral / idle |
| Blue, running dot | Scanning |
| Yellow (blinking while asking) | Person detected |
| Green | Following |
| Purple pulse | Emotion detected |
| Orange blink | Low battery |
| Red slow pulse | Locked person missing |
| Red fast flash | Fall |

## Optional obstacle sensor

- **VL53L0X laser (recommended):** connect it to the OLED's I2C wires, set `#define USE_TOF 1`, then upload.
- **HC-SR04 ultrasonic:** set `US_TRIG` / `US_ECHO`. ECHO needs a 1 kΩ / 2 kΩ divider, because it outputs 5 V.

With a sensor fitted, the robot checks left and right and turns towards the clearer side.
