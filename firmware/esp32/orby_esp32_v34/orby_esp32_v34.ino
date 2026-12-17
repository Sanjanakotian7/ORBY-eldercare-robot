/*
 * ORBY  -  ESP32-S3 motor + status-light firmware   (v3, low power)
 * =====================================================================
 * IMPORTANT: this must be the ONLY .ino file in the "orby_esp32_v34"
 * folder. Arduino joins every .ino in a sketch folder into one program,
 * so an extra copy (e.g. orby_firmware_lowpower.ino) gives
 * "redefinition of ..." errors.
 *
 * Libraries needed (Arduino IDE -> Tools -> Manage Libraries):
 *   "Adafruit NeoPixel", "Adafruit SSD1306" and "Adafruit GFX Library".
 *
 * Wiring:
 *   TB6612FNG  PWMA=6  AIN1=4  AIN2=5   -> LEFT  motor (AO1/AO2)
 *              PWMB=18 BIN1=7  BIN2=15  -> RIGHT motor (BO1/BO2)
 *              VM = battery (7.4 V), VCC = 3.3 V, STBY tied to 3.3 V
 *   Encoders   LEFT  A=40 B=41      RIGHT A=42 B=2
 *   OLED       0.96" SSD1306 I2C: SDA -> GPIO 21, SCL -> GPIO 47, VCC 3.3 V, GND
 *   NeoPixel   DIN -> LED_PIN (GPIO 38) through a 330 ohm resistor,
 *              +5V -> buck 5 V, GND -> common ground
 *   Pi serial  ESP32 TX/RX (GPIO 43/44) <-> Pi RX/TX, common ground
 *   Battery    optional: battery+ -> 100k -> BATT_PIN -> 33k -> GND
 *
 * Commands from the Pi (115200 baud, one per line):
 *   D,<left>,<right>   wheel speed -255..255
 *   F,<spd> B,<spd> L,<spd> R,<spd>   S = stop     (CMD:F etc. also accepted)
 *   I,<invL>,<invR>    reverse a motor (0/1)
 *   C,<state>,<low>[,<bright>]  status light (see table below), low = 1 if battery
 *                      low, bright = 5..255 (optional)
 *   E,<face>,<gaze>,<text>  OLED face (see drawFace), eyes look at gaze -8..8
 *   P                  ping -> "OK ORBY v3.4 strip=yes pin=38 n=27 sonar=no tof=no oled=yes"
 *   Q                  raw encoder counts
 *
 * Status light (the Pi decides the state):
 *   N  neutral / idle ........ soft cyan, slow breathing
 *   S  scanning / searching .. blue, running dot
 *   P  person detected ....... yellow, steady  (A = asking "lock?": yellow blinking)
 *   F  following person ...... green, steady
 *   E  emotion detected ...... purple, pulsing
 *   L  low battery ........... orange, slow blink
 *   W  locked person missing . red, slow pulse (alerts at 30 s / 1 min)
 *   X  fall detected ......... red, fast flashing
 *   With low battery and another task running, the first LED blinks orange.
 *
 * Telemetry:   x_m,y_m,yaw_deg,dist_m   (10 Hz moving, 2 Hz still; dist -1 = no sonar)
 *              BAT,<volts>              (every 2 s, only if BATT_PIN is set)
 * At start:    OK ORBY ready reset=<reason>   (BROWNOUT = power dipped)
 *
 * Speed fix: wheels speed up smoothly (soft start) instead of jumping to
 * full power. A sudden jump to PWM 200+ draws a big current spike that
 * pulled the supply down and reset the ESP32, so high speeds "did nothing".
 * =====================================================================
 */
#include <Adafruit_NeoPixel.h>   // needs the "Adafruit NeoPixel" library (Library Manager)
#include <Wire.h>
#include <Adafruit_GFX.h>        // needs "Adafruit GFX Library"
#include <Adafruit_SSD1306.h>    // needs "Adafruit SSD1306"

// ---- Obstacle sensor (choose ONE, see README) -------------------------------
// VL53L0X laser distance sensor on the SAME I2C wires as the OLED (SDA 21, SCL 47,
// VIN 3.3 V, GND). Set to 1 after fitting it and installing "Adafruit_VL53L0X".
#define USE_TOF 0
#if USE_TOF
  #include <Adafruit_VL53L0X.h>
  Adafruit_VL53L0X tof;
#endif
bool  tofOK = false;
float tofM = -1;                 // latest laser distance (m)
#define HAVE_STRIP 1
#include "esp_system.h"

// ------------------------------------------------ pins
const int PWMA = 6,  AIN1 = 4, AIN2 = 5;    // left
const int PWMB = 18, BIN1 = 7, BIN2 = 15;   // right
const int ENC_L_A = 40, ENC_L_B = 41;
const int ENC_R_A = 42, ENC_R_B = 2;
const int STBY_PIN = -1;    // set to the GPIO if TB6612 STBY is wired to one

const int LED_PIN    = 38;  // NeoPixel data pin (DIN)
const int LED_COUNT  = 27;  // number of LEDs on the strip
const int OLED_SDA   = 21;  // 0.96" SSD1306 OLED, I2C
const int OLED_SCL   = 47;
const int LED_BRIGHT = 50;  // 0..255 (27 LEDs: kept low so the 5 V buck is not overloaded)

const int   BATT_PIN    = -1;     // ADC pin of the battery divider, -1 = not fitted
const float BATT_DIV    = (100.0f + 33.0f) / 33.0f;   // (R1 + R2) / R2
const float BATT_LOW_V  = 6.9f;   // 2S pack: 3.45 V per cell
const float BATT_OK_V   = 7.2f;   // must rise above this to clear "low"

// Pi on other pins than TX/RX (43/44)? e.g. PI_RX = 17, PI_TX = 18
const int PI_RX = -1;
const int PI_TX = -1;

// Optional HC-SR04 ultrasonic sensor (obstacle avoidance before touching).
// ECHO is 5 V: use a divider (1k from ECHO, 2k to GND) into the ESP32 pin.
// e.g. US_TRIG = 9, US_ECHO = 10.   -1 = not fitted
const int US_TRIG = -1;
const int US_ECHO = -1;

// ------------------------------------------------ robot geometry (calibrate)
const float WHEEL_DIAM_M   = 0.043;
const float TRACK_M        = 0.15;
const float COUNTS_PER_REV = 700.0;

// ------------------------------------------------ behaviour
const int  CPU_MHZ  = 240;                 // full speed: same LED timing as a plain NeoPixel sketch
const int  PWM_FREQ = 20000, PWM_RES = 8;
const int  MIN_PWM  = 70;                  // motors stall below this duty
const float RAMP_PER_MS = 0.8f;            // speed-up rate: 0 -> 255 in about 0.3 s
const unsigned long TIMEOUT_MS      = 500; // stop if the Pi goes quiet
const unsigned long TEL_MOVING_MS   = 100;
const unsigned long TEL_IDLE_MS     = 500;
const unsigned long STANDBY_AFTER_MS = 2000;
const unsigned long LIGHT_TIMEOUT_MS = 5000;   // no light command -> neutral
const int  LOOP_SLEEP_MS = 2;

bool invL = false, invR = false;
int  tgtL = 0, tgtR = 0;          // speed asked for by the Pi
float curL = 0, curR = 0;         // speed actually applied (ramped)
unsigned long lastCmd = 0, lastTel = 0, lastMove = 0, lastRamp = 0, lastBat = 0;
bool standby = false;

volatile long ticksL = 0, ticksR = 0;
volatile int  dirL = 0, dirR = 0;
float x = 0, y = 0, yaw = 0;
long  prevL = 0, prevR = 0;

char  lightState = 'N';
int   brightness = LED_BRIGHT;     // changed from the dashboard
bool  piLowBatt = false, ownLowBatt = false;
unsigned long lastLightCmd = 0, lastShow = 0;

String bufA, bufB;

// OLED face (set by the Pi with "E,<face>,<gaze>,<text>")
char   face = 'Z';
int    gaze = 0;                   // -8 (left) .. +8 (right): eyes look at the person
String oledText = "Starting...";
bool   oledOK = false;
unsigned long lastOledCmd = 0, lastOledDraw = 0;

// ------------------------------------------------ serial ports
#if ARDUINO_USB_CDC_ON_BOOT
  #define HAVE_TWO_PORTS 1      // Serial = native USB, Serial0 = TX/RX pins
#else
  #define HAVE_TWO_PORTS 0      // Serial = TX/RX pins
#endif
HardwareSerial *PiSerial = nullptr;

void sendAll(const String &s) {
#if HAVE_TWO_PORTS
  if (Serial) Serial.println(s);
#else
  Serial.println(s);
#endif
  if (PiSerial) PiSerial->println(s);
}

// ------------------------------------------------ PWM (core 2.x and 3.x)
void pwmAttach(int pin, int ch) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(pin, PWM_FREQ, PWM_RES);
#else
  ledcSetup(ch, PWM_FREQ, PWM_RES);
  ledcAttachPin(pin, ch);
#endif
}
void pwmWrite(int pin, int ch, int duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(pin, duty);
#else
  ledcWrite(ch, duty);
#endif
}

void rgbOff() {                       // on-board RGB LED off (saves power)
#ifdef RGB_BUILTIN
  #if ESP_ARDUINO_VERSION_MAJOR >= 3
    rgbLedWrite(RGB_BUILTIN, 0, 0, 0);
  #else
    neopixelWrite(RGB_BUILTIN, 0, 0, 0);
  #endif
#endif
}

// ------------------------------------------------ status light
Adafruit_SSD1306 oled(128, 64, &Wire, -1);

#if HAVE_STRIP
Adafruit_NeoPixel strip(LED_COUNT, LED_PIN, NEO_GRB + NEO_KHZ800);
#endif

void fillRGB(int r, int g, int b, float k) {
#if HAVE_STRIP
  uint32_t c = strip.Color((int)(r * k), (int)(g * k), (int)(b * k));
  for (int i = 0; i < LED_COUNT; i++) strip.setPixelColor(i, c);
#endif
}

float breathe(unsigned long now, float period_ms, float lo) {   // lo..1
  float p = (now % (unsigned long)period_ms) / period_ms;
  return lo + (1.0f - lo) * 0.5f * (1.0f - cos(p * 6.2831853f));
}

void showLight(unsigned long now) {
#if HAVE_STRIP
  if (now - lastShow < 33) return;           // ~30 updates per second
  lastShow = now;
  char st = lightState;
  if (now - lastLightCmd > LIGHT_TIMEOUT_MS) st = 'N';   // Pi silent
  bool low = piLowBatt || ownLowBatt;
  if (low && st == 'N') st = 'L';
  bool blink2 = (now / 250) % 2;             // 2 Hz
  switch (st) {
    case 'X': fillRGB(255, 0, 0, (now / 125) % 2 ? 1.0f : 0.05f); break;      // fall
    case 'W': fillRGB(255, 20, 0, breathe(now, 1400, 0.1f)); break;           // locked person missing
    case 'L': fillRGB(255, 70, 0, (now / 600) % 2 ? 1.0f : 0.08f); break;     // low battery
    case 'E': fillRGB(170, 0, 255, breathe(now, 900, 0.25f)); break;          // emotion
    case 'F': fillRGB(0, 255, 40, 1.0f); break;                               // following
    case 'A': fillRGB(255, 170, 0, blink2 ? 1.0f : 0.1f); break;              // asking
    case 'P': fillRGB(255, 170, 0, 1.0f); break;                              // person
    case 'S': {                                                               // scanning
      fillRGB(0, 0, 255, 0.08f);
      int i = (now / 90) % LED_COUNT;
      strip.setPixelColor(i, strip.Color(0, 60, 255));
      break;
    }
    case 'O': strip.clear(); break;                                           // off
    default:  fillRGB(0, 120, 160, breathe(now, 3000, 0.15f)); break;         // neutral
  }
  if (low && st != 'L' && st != 'X' && st != 'O')          // battery warning pixel
    strip.setPixelColor(0, (now / 600) % 2 ? strip.Color(255, 70, 0) : 0);
  strip.show();
#endif
}

void startupLight() {                 // quick colour sweep = strip works
#if HAVE_STRIP
  strip.begin();
  strip.setBrightness(brightness);
  const uint32_t cols[] = {strip.Color(255, 0, 0), strip.Color(0, 255, 0), strip.Color(0, 0, 255)};
  for (int k = 0; k < 3; k++) {
    for (int i = 0; i < LED_COUNT; i++) strip.setPixelColor(i, cols[k]);
    strip.show();
    delay(150);
  }
  strip.clear();
  strip.show();
#endif
}

// ------------------------------------------------ OLED face
// Two big eyes on top, one status line at the bottom. The Pi chooses the face:
//  N neutral   H happy   S sad   U surprised   A angry   F fear   D disgust
//  L looking around   Q asking "lock you?"   W worried (person missing)
//  X fall   B low battery   Z sleepy / waiting
const int EYE_Y = 24, EYE_L = 34, EYE_R = 94, EYE_W = 30, EYE_H = 30;

void eye(int cx, int cy, int w, int h) {
  oled.fillRoundRect(cx - w / 2, cy - h / 2, w, h, min(8, h / 2), SSD1306_WHITE);
}

void drawFace(unsigned long now) {
  char f = face;
  String txt = oledText;
  if (now - lastOledCmd > 5000) { f = 'Z'; txt = "Waiting for Pi..."; }
  oled.clearDisplay();
  int g = gaze * 2;
  if (f == 'L' || f == 'W') g = (int)(14 * sin(now / 600.0));        // look around
  bool blink = (now % 4000) < 130;                                    // blink every 4 s
  int lx = EYE_L + g, rx = EYE_R + g, y = EYE_Y;
  switch (f) {
    case 'H':                                                         // happy: ^ ^
      eye(lx, y, EYE_W, EYE_H); eye(rx, y, EYE_W, EYE_H);
      oled.fillCircle(lx, y + 16, 17, SSD1306_BLACK);
      oled.fillCircle(rx, y + 16, 17, SSD1306_BLACK);
      break;
    case 'S': case 'W':                                               // sad / worried
      eye(lx, y + 3, EYE_W, EYE_H - 6); eye(rx, y + 3, EYE_W, EYE_H - 6);
      oled.fillTriangle(lx - 16, y - 13, lx + 16, y - 13, lx - 16, y + 4, SSD1306_BLACK);
      oled.fillTriangle(rx + 16, y - 13, rx - 16, y - 13, rx + 16, y + 4, SSD1306_BLACK);
      break;
    case 'A':                                                         // angry: \ /
      eye(lx, y, EYE_W, EYE_H); eye(rx, y, EYE_W, EYE_H);
      oled.fillTriangle(lx - 16, y - 16, lx + 16, y - 16, lx + 16, y + 2, SSD1306_BLACK);
      oled.fillTriangle(rx + 16, y - 16, rx - 16, y - 16, rx - 16, y + 2, SSD1306_BLACK);
      break;
    case 'U':                                                         // surprised: O O
      oled.fillCircle(lx, y, 15, SSD1306_WHITE); oled.fillCircle(rx, y, 15, SSD1306_WHITE);
      oled.fillCircle(lx, y, 5, SSD1306_BLACK);  oled.fillCircle(rx, y, 5, SSD1306_BLACK);
      break;
    case 'F': {                                                       // fear: small, trembling
      int t = (now / 60) % 2 ? 1 : -1;
      oled.fillCircle(lx + t, y, 11, SSD1306_WHITE); oled.fillCircle(rx + t, y, 11, SSD1306_WHITE);
      break;
    }
    case 'D':                                                         // disgust: squint
      eye(lx, y + 4, EYE_W, 10); eye(rx, y + 2, EYE_W, 14);
      break;
    case 'X': {                                                       // fall: flashing X X
      if ((now / 300) % 2) {
        for (int d = -1; d <= 1; d++) {
          oled.drawLine(lx - 12 + d, y - 12, lx + 12 + d, y + 12, SSD1306_WHITE);
          oled.drawLine(lx - 12 + d, y + 12, lx + 12 + d, y - 12, SSD1306_WHITE);
          oled.drawLine(rx - 12 + d, y - 12, rx + 12 + d, y + 12, SSD1306_WHITE);
          oled.drawLine(rx - 12 + d, y + 12, rx + 12 + d, y - 12, SSD1306_WHITE);
        }
      }
      break;
    }
    case 'B':                                                         // tired + battery icon
      eye(lx, y + 6, EYE_W, 8); eye(rx, y + 6, EYE_W, 8);
      oled.drawRect(54, 2, 20, 10, SSD1306_WHITE); oled.fillRect(74, 5, 2, 4, SSD1306_WHITE);
      oled.fillRect(56, 4, 4, 6, SSD1306_WHITE);
      break;
    case 'Z':                                                         // sleepy
      oled.fillRect(lx - 14, y + 4, 28, 3, SSD1306_WHITE);
      oled.fillRect(rx - 14, y + 4, 28, 3, SSD1306_WHITE);
      oled.setTextSize(1); oled.setTextColor(SSD1306_WHITE);
      oled.setCursor(112, 4 + (now / 500) % 6); oled.print("z");
      break;
    default:                                                          // N, L, Q: normal eyes
      if (blink) { eye(lx, y, EYE_W, 4); eye(rx, y, EYE_W, 4); }
      else       { eye(lx, y, EYE_W, EYE_H); eye(rx, y, EYE_W, EYE_H); }
      if (f == 'Q') {                                                 // asking: ?
        oled.setTextSize(2); oled.setTextColor(SSD1306_WHITE);
        oled.setCursor(58, 16); oled.print("?");
      }
  }
  if (txt.length() > 21) txt = txt.substring(0, 21);
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor((128 - 6 * (int)txt.length()) / 2, 55);
  oled.print(txt);
  oled.display();
}

void showFace(unsigned long now) {
  if (!oledOK || now - lastOledDraw < 100) return;     // 10 frames per second
  lastOledDraw = now;
  drawFace(now);
}

void oledBegin() {
  Wire.begin(OLED_SDA, OLED_SCL);
  Wire.setClock(400000);
  oledOK = oled.begin(SSD1306_SWITCHCAPVCC, 0x3C) || oled.begin(SSD1306_SWITCHCAPVCC, 0x3D);
  if (!oledOK) return;
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(3);
  oled.setCursor(28, 14);
  oled.print("ORBY");
  oled.setTextSize(1);
  oled.setCursor(31, 50);
  oled.print("starting...");
  oled.display();
}

// ------------------------------------------------ battery (optional)
// "OK ORBY v3 strip=1 pin=38 n=27": tells the dashboard what is running
String info() {
  return String("OK ORBY v3.4 strip=") + (HAVE_STRIP ? "yes" : "nolib") +
         " pin=" + String(LED_PIN) + " n=" + String(LED_COUNT) +
         " sonar=" + (US_TRIG >= 0 ? "yes" : "no") + " tof=" + (tofOK ? "yes" : "no") +
         " oled=" + (oledOK ? "yes" : "no");
}

void tofBegin() {
#if USE_TOF
  tofOK = tof.begin(VL53L0X_I2C_ADDR, false, &Wire);
  if (tofOK) tof.startRangeContinuous(50);          // new reading every 50 ms, no waiting
#endif
}

void tofPoll() {
#if USE_TOF
  if (tofOK && tof.isRangeComplete()) {
    uint16_t mm = tof.readRange();
    tofM = (mm == 0 || mm > 2000) ? 2.0f : mm / 1000.0f;   // nothing in range = clear (2 m)
  }
#endif
}

float sonarM() {                       // distance ahead in metres, -1 = no sensor fitted
  if (tofOK) return tofM;
  if (US_TRIG < 0 || US_ECHO < 0) return -1;
  digitalWrite(US_TRIG, LOW);  delayMicroseconds(2);
  digitalWrite(US_TRIG, HIGH); delayMicroseconds(10);
  digitalWrite(US_TRIG, LOW);
  unsigned long us = pulseIn(US_ECHO, HIGH, 20000);   // <= 3.4 m
  if (us == 0) return 3.0f;            // no echo = nothing close
  return us * 0.000343f / 2.0f;
}

void readBattery(unsigned long now) {
  if (BATT_PIN < 0 || now - lastBat < 2000) return;
  lastBat = now;
  float v = analogReadMilliVolts(BATT_PIN) / 1000.0f * BATT_DIV;
  if (v < BATT_LOW_V) ownLowBatt = true;
  else if (v > BATT_OK_V) ownLowBatt = false;
  char line[24];
  snprintf(line, sizeof(line), "BAT,%.2f", v);
  sendAll(line);
}

// ------------------------------------------------ encoders
void IRAM_ATTR isrL() { ticksL += dirL; }
void IRAM_ATTR isrR() { ticksR += dirR; }

// ------------------------------------------------ motors
void setStandby(bool on) {
  if (STBY_PIN < 0 || on == standby) return;
  digitalWrite(STBY_PIN, on ? LOW : HIGH);
  standby = on;
}

// spd -255..255.  1..255 is spread over MIN_PWM..255, so small commands
// still turn the wheels slowly instead of stalling or jumping.
void setSide(bool left, int spd) {
  int in1 = left ? AIN1 : BIN1, in2 = left ? AIN2 : BIN2;
  int pin = left ? PWMA : PWMB, ch = left ? 0 : 1;
  int sgn = (spd > 0) - (spd < 0);
  if (left) dirL = sgn; else dirR = sgn;
  int out = (left ? invL : invR) ? -spd : spd;
  int mag = abs(out);
  if (mag > 255) mag = 255;
  int duty = mag == 0 ? 0 : MIN_PWM + (long)(255 - MIN_PWM) * mag / 255;
  // IN1 = IN2 = LOW with duty 0 = coast: no current when stopped
  digitalWrite(in1, out > 0 ? HIGH : LOW);
  digitalWrite(in2, out < 0 ? HIGH : LOW);
  pwmWrite(pin, ch, duty);
}

// move "cur" towards "tgt": speeding up is gradual, slowing down is instant
float rampTo(float cur, int tgt, float step) {
  if (tgt == 0) return 0;
  if ((cur > 0 && tgt < 0) || (cur < 0 && tgt > 0)) cur = 0;   // reversing: stop first
  if (abs(tgt) <= fabs(cur)) return tgt;
  if (tgt > 0) return min((float)tgt, cur + step);
  return max((float)tgt, cur - step);
}

void applyRamp(unsigned long now) {
  float step = (now - lastRamp) * RAMP_PER_MS;
  lastRamp = now;
  float nL = rampTo(curL, tgtL, step), nR = rampTo(curR, tgtR, step);
  if ((int)nL != (int)curL || (nL == 0) != (curL == 0)) setSide(true, (int)nL);
  if ((int)nR != (int)curR || (nR == 0) != (curR == 0)) setSide(false, (int)nR);
  curL = nL; curR = nR;
}

void drive(int l, int r) {
  tgtL = constrain(l, -255, 255);
  tgtR = constrain(r, -255, 255);
  if (tgtL || tgtR) { setStandby(false); lastMove = millis(); }
  if (tgtL == 0) { curL = 0; setSide(true, 0); }     // stop at once
  if (tgtR == 0) { curR = 0; setSide(false, 0); }
}

// ------------------------------------------------ commands
int numAfter(const String &s, int from) { return s.substring(from).toInt(); }

void handle(String c) {
  c.trim();
  if (c.length() == 0) return;
  if (c.startsWith("CMD:")) c = c.substring(4);
  char k = c.charAt(0);
  int comma = c.indexOf(',');

  if (k == 'P') { sendAll(info()); return; }
  if (k == 'Q') {
    noInterrupts(); long a = ticksL, b = ticksR; interrupts();
    sendAll("ENC L=" + String(a) + " R=" + String(b)); return;
  }
  if (k == 'I' && comma > 0) {
    int c2 = c.indexOf(',', comma + 1);
    invL = c.substring(comma + 1, c2).toInt() != 0;
    invR = c2 > 0 && c.substring(c2 + 1).toInt() != 0;
    sendAll("OK INV " + String(invL) + " " + String(invR)); return;
  }
  if (k == 'E' && comma > 0) {          // OLED face, does NOT count as a drive command
    int c2 = c.indexOf(',', comma + 1);
    int c3 = c2 > 0 ? c.indexOf(',', c2 + 1) : -1;
    face = c.charAt(comma + 1);
    if (c2 > 0) gaze = constrain((int)c.substring(c2 + 1, c3 > 0 ? c3 : c.length()).toInt(), -8, 8);
    if (c3 > 0) oledText = c.substring(c3 + 1);
    lastOledCmd = millis();
    return;
  }
  if (k == 'C' && comma > 0) {          // status light, does NOT count as a drive command
    lightState = c.charAt(comma + 1);
    int c2 = c.indexOf(',', comma + 1);
    piLowBatt = c2 > 0 && c.substring(c2 + 1).toInt() != 0;
    int c3 = c2 > 0 ? c.indexOf(',', c2 + 1) : -1;       // optional brightness
    if (c3 > 0) {
      int b = constrain((int)c.substring(c3 + 1).toInt(), 5, 255);
      if (b != brightness) {
        brightness = b;
#if HAVE_STRIP
        strip.setBrightness(brightness);
#endif
      }
    }
    lastLightCmd = millis();
    return;
  }

  lastCmd = millis();
  if (k == 'D' && comma > 0) {
    int c2 = c.indexOf(',', comma + 1);
    if (c2 > comma) drive(c.substring(comma + 1, c2).toInt(), numAfter(c, c2 + 1));
    return;
  }
  int spd = comma > 0 ? numAfter(c, comma + 1) : 170;
  switch (k) {
    case 'F': drive( spd,  spd); break;
    case 'B': drive(-spd, -spd); break;
    case 'L': drive(-spd,  spd); break;
    case 'R': drive( spd, -spd); break;
    default:  drive(0, 0);       break;
  }
}

void pump(Stream &s, String &buf) {
  while (s.available()) {
    char ch = s.read();
    if (ch == '\n' || ch == '\r') { if (buf.length()) { handle(buf); buf = ""; } }
    else if (buf.length() < 72) buf += ch;
  }
}

// ------------------------------------------------ odometry
bool updateOdometry() {            // true if the wheels moved
  noInterrupts(); long l = ticksL, r = ticksR; interrupts();
  if (l == prevL && r == prevR) return false;
  float mPerTick = 3.14159265f * WHEEL_DIAM_M / COUNTS_PER_REV;
  float dl = (l - prevL) * mPerTick, dr = (r - prevR) * mPerTick;
  prevL = l; prevR = r;
  float dc = (dl + dr) / 2.0f, dth = (dr - dl) / TRACK_M;
  x += dc * cos(yaw + dth / 2.0f);
  y += dc * sin(yaw + dth / 2.0f);
  yaw += dth;
  while (yaw > 3.14159265f) yaw -= 6.2831853f;
  while (yaw < -3.14159265f) yaw += 6.2831853f;
  return true;
}

const char *resetName() {
  switch (esp_reset_reason()) {
    case ESP_RST_POWERON:  return "POWERON";
    case ESP_RST_BROWNOUT: return "BROWNOUT";
    case ESP_RST_SW:       return "SOFTWARE";
    case ESP_RST_PANIC:    return "CRASH";
    case ESP_RST_INT_WDT:
    case ESP_RST_TASK_WDT:
    case ESP_RST_WDT:      return "WATCHDOG";
    case ESP_RST_EXT:      return "RESET_PIN";
    default:               return "OTHER";
  }
}

// ------------------------------------------------ setup / loop
void setup() {
  setCpuFrequencyMhz(CPU_MHZ);     // before the serial ports start
  Serial.begin(115200);
#if HAVE_TWO_PORTS
  Serial0.begin(115200);
  PiSerial = &Serial0;
#endif
  if (PI_RX >= 0 && PI_TX >= 0) {
    Serial1.begin(115200, SERIAL_8N1, PI_RX, PI_TX);
    PiSerial = &Serial1;
  }
  pinMode(AIN1, OUTPUT); pinMode(AIN2, OUTPUT);
  pinMode(BIN1, OUTPUT); pinMode(BIN2, OUTPUT);
  if (STBY_PIN >= 0) { pinMode(STBY_PIN, OUTPUT); digitalWrite(STBY_PIN, HIGH); }
  pwmAttach(PWMA, 0);
  pwmAttach(PWMB, 1);
  pinMode(ENC_L_A, INPUT_PULLUP); pinMode(ENC_L_B, INPUT_PULLUP);
  pinMode(ENC_R_A, INPUT_PULLUP); pinMode(ENC_R_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENC_L_A), isrL, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_R_A), isrR, CHANGE);
  startupLight();                  // strip first, exactly like a plain NeoPixel sketch
  oledBegin();                     // OLED on SDA 21 / SCL 47
  tofBegin();                      // optional laser distance sensor on the same wires
  drive(0, 0);
  lastRamp = millis();
  if (US_TRIG >= 0) { pinMode(US_TRIG, OUTPUT); pinMode(US_ECHO, INPUT); }
  sendAll(String("OK ORBY ready reset=") + resetName());
  sendAll(info());
}

void loop() {
  pump(Serial, bufA);
  if (PiSerial) pump(*PiSerial, bufB);

  unsigned long now = millis();
  if ((tgtL || tgtR) && now - lastCmd > TIMEOUT_MS) drive(0, 0);
  applyRamp(now);
  if (!tgtL && !tgtR && now - lastMove > STANDBY_AFTER_MS) setStandby(true);

  bool moving = tgtL || tgtR || now - lastMove < 1000;
  if (now - lastTel >= (moving ? TEL_MOVING_MS : TEL_IDLE_MS)) {
    lastTel = now;
    if (updateOdometry()) lastMove = now;
    char line[64];
    snprintf(line, sizeof(line), "%.3f,%.3f,%.1f,%.2f", x, y, yaw * 57.2957795f, sonarM());
    sendAll(line);
  }
  tofPoll();
  readBattery(now);
  showLight(now);
  showFace(now);
  delay(LOOP_SLEEP_MS);
}
