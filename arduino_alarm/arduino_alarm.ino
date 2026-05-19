// AI Fire Detection System - Arduino Hardware Controller
// =======================================================
// Serial 9600 baud, line-delimited commands:
//   '1' = fire alarm  -> 4-pin fan max speed + WS2812B fire animation
//   '0' = safe/clear  -> fan off, solid green on LED ring
//
// 4-pin PC fan (typical colors)
// ---------------------------
//   RED    -> 12V supply (+)        (always connected while powered)
//   BLACK  -> GND                   (Arduino GND + 12V supply GND)
//   BLUE   -> FAN_PWM_PIN (pin 9)   speed control (~25 kHz PWM)
//   YELLOW -> tachometer (optional, leave unconnected for this project)
//
// WS2812B ring (12 LEDs)
// ----------------------
//   LED_DATA_PIN (pin 6) -> DIN (330 ohm series resistor recommended)
//   5V / GND -> use a solid 5V supply for the ring at full brightness
//
// If the fan does not spin: some boards need an open-collector driver on BLUE.
// See note at bottom of this file.
//
// Library: install "FastLED" from Arduino Library Manager

#include <FastLED.h>

// ─── Pin / device config ─────────────────────────────────
const int FAN_PWM_PIN = 9;       // BLUE wire — 25 kHz PWM (Timer1 on Uno)
const int LED_DATA_PIN = 6;      // WS2812B data in
const int NUM_LEDS = 12;
const int FAN_PWM_HZ = 25000;    // Intel 4-pin fan spec
const int FAN_ALARM_PWM = 255;   // logical "on"  -> max fan speed
const int FAN_SAFE_PWM = 0;      // logical "off" -> fan stopped

#define LED_TYPE WS2812B
#define COLOR_ORDER GRB

CRGB leds[NUM_LEDS];

bool isAlarmActive = false;
String serialBuffer = "";

unsigned long lastAnimMs = 0;
uint8_t animPhase = 0;

// Timer1 fast PWM on pin 9 (~25 kHz) for 4-pin fan BLUE wire
void setupFanPWM25kHz() {
  pinMode(FAN_PWM_PIN, OUTPUT);
  TCCR1A = _BV(COM1A1) | _BV(WGM11);
  TCCR1B = _BV(WGM13) | _BV(WGM12) | _BV(CS11);  // prescaler 8, TOP = ICR1
  ICR1 = (16000000UL / (8UL * FAN_PWM_HZ)) - 1;  // 79 @ 25 kHz
}

void setFanSpeed(uint8_t speed) {
  // Inverted PWM: many 4-pin fans spin when BLUE is held low (0% duty on pin).
  // speed 255 (alarm) -> OCR1A 0 = fan ON
  // speed 0   (safe)  -> OCR1A max = fan OFF
  OCR1A = map(speed, 0, 255, ICR1, 0);
}

// Steady green = system safe / alarm off
void showSafeGreen() {
  fill_solid(leds, NUM_LEDS, CRGB(0, 160, 0));
  FastLED.show();
}

void clearLeds() {
  fill_solid(leds, NUM_LEDS, CRGB::Black);
  FastLED.show();
}

void updateAlarmAnimation() {
  unsigned long now = millis();
  if (now - lastAnimMs < 45) {
    return;
  }
  lastAnimMs = now;

  fill_solid(leds, NUM_LEDS, CRGB::Black);
  for (int i = 0; i < NUM_LEDS; i++) {
    int dist = (animPhase + NUM_LEDS - i) % NUM_LEDS;
    if (dist < 5) {
      leds[i] = (dist < 2) ? CRGB(255, 35, 0) : CRGB(160, 15, 0);
    }
  }
  animPhase = (animPhase + 1) % NUM_LEDS;
  FastLED.show();
}

void startAlarm() {
  isAlarmActive = true;
  animPhase = 0;
  clearLeds();  // turn off green before fire animation
  setFanSpeed(FAN_ALARM_PWM);
  Serial.println("ACK:ALARM_ON");
}

void stopAlarm() {
  isAlarmActive = false;
  setFanSpeed(FAN_SAFE_PWM);
  showSafeGreen();
  Serial.println("ACK:ALARM_OFF");
}

void setup() {
  Serial.begin(9600);
  setupFanPWM25kHz();
  setFanSpeed(FAN_SAFE_PWM);

  FastLED.addLeds<LED_TYPE, LED_DATA_PIN, COLOR_ORDER>(leds, NUM_LEDS);
  FastLED.setBrightness(200);
  showSafeGreen();

  Serial.println("ARDUINO_READY");
}

void loop() {
  if (Serial.available() > 0) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') {
      if (serialBuffer.length() > 0) {
        char command = serialBuffer.charAt(0);
        serialBuffer = "";

        if (command == '1') {
          startAlarm();
        } else if (command == '0') {
          stopAlarm();
        }
      }
    } else {
      serialBuffer += ch;
    }
  }

  if (isAlarmActive) {
    setFanSpeed(FAN_ALARM_PWM);
    updateAlarmAnimation();
  }
}

// ─── Optional: open-collector driver if BLUE direct PWM does not work ──
// Some motherboards drive BLUE with open-drain. If your fan stays off:
//   Arduino pin 9 -> 1k -> NPN base (2N2222 / 2N7000)
//   NPN emitter -> GND
//   NPN collector -> fan BLUE
//   (Fan has internal pull-up on BLUE to 12V or 5V per Intel spec)
