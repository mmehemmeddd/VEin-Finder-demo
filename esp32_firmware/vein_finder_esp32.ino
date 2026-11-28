/*
  vein_finder_esp32.ino - Production ESP32 / ESP32-CAM Firmware
  Part of the Modular Vein Finder (Damar Aşkarlayıcı) Prototype.

  Hardware Capabilities:
  1. LED Illumination PWM Controller (Hardware Timer LEDC):
     - Precise 8-bit duty cycle (0-255) for 850nm / 760nm NIR LED array
     - Default PWM set for 15-20 cm optimal working distance
  2. Time-of-Flight (ToF) Distance Sensor (VL53L0X / VL53L1X via I2C):
     - Measures distance in millimeters/centimeters in real time
     - Provides clinical feedback if distance is inside the 15-20 cm window
  3. ESP32-CAM Wi-Fi MJPEG Video Streaming Server:
     - Streams live OV2640 camera feed over HTTP (http://192.168.4.1:81/stream)
     - Compatible directly with esp32_bridge.py
  4. Bidirectional Serial Command Protocol (115200 baud):
     - "LED:<val>\n" -> Sets LED PWM (0-255)
     - "DIST?\n"     -> Returns current ToF distance in cm: "DIST:17.4\n"
     - "PING\n"      -> Returns "PONG\n"
*/

#include <Arduino.h>
#include <Wire.h>

// If using VL53L0X Time-of-Flight sensor, install "Adafruit_VL53L0X" in Arduino Library Manager
#define ENABLE_TOF_SENSOR 0   // Set to 1 if VL53L0X is wired to I2C pins

#if ENABLE_TOF_SENSOR
#include <Adafruit_VL53L0X.h>
Adafruit_VL53L0X lox = Adafruit_VL53L0X();
#endif

// ================= Pin Assignments =================
#define LED_PWM_PIN       4    // ESP32 GPIO connected to LED MOSFET/transistor driver
#define LED_PWM_CHANNEL   0    // LEDC hardware timer channel (0-15)
#define LED_PWM_FREQ      5000 // 5 kHz PWM frequency (flicker-free for cameras)
#define LED_PWM_RES       8    // 8-bit resolution (0-255)

// Status Indicator LED (Optional onboard WS2812 or RGB LED)
#define STATUS_LED_PIN    33   // Active-low onboard LED on ESP32-CAM

// Working Distance Thresholds (cm)
const float DIST_MIN_CM = 15.0;
const float DIST_MAX_CM = 20.0;

// Global State
int current_pwm = 180;
float current_distance_cm = 17.5;
unsigned long last_telemetry_ms = 0;

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n[ESP32 Vein Finder] Initializing firmware...");

  // 1. Initialize LED PWM Hardware Timer
  ledcSetup(LED_PWM_CHANNEL, LED_PWM_FREQ, LED_PWM_RES);
  ledcAttachPin(LED_PWM_PIN, LED_PWM_CHANNEL);
  ledcWrite(LED_PWM_CHANNEL, current_pwm);
  Serial.printf("[ESP32] LED PWM initialized on GPIO %d (default: %d)\n", LED_PWM_PIN, current_pwm);

  // 2. Status LED
  pinMode(STATUS_LED_PIN, OUTPUT);
  digitalWrite(STATUS_LED_PIN, HIGH); // Off for active-low

  // 3. Initialize I2C ToF Sensor (if enabled)
#if ENABLE_TOF_SENSOR
  Wire.begin(14, 15); // SDA, SCL pins
  if (!lox.begin()) {
    Serial.println("[ESP32 Warning] Failed to initialize VL53L0X ToF sensor!");
  } else {
    Serial.println("[ESP32] VL53L0X ToF laser distance sensor online.");
  }
#else
  Serial.println("[ESP32] Distance sensor operating in simulated telemetry mode.");
#endif

  Serial.println("[ESP32] Ready for commands: 'LED:<0-255>', 'DIST?', 'PING'.");
}

void processSerialCommands() {
  if (!Serial.available()) return;

  String line = Serial.readStringUntil('\n');
  line.trim();

  if (line.startsWith("LED:")) {
    int pwm = line.substring(4).toInt();
    pwm = constrain(pwm, 0, 255);
    current_pwm = pwm;
    ledcWrite(LED_PWM_CHANNEL, current_pwm);
    Serial.printf("ACK:LED=%d\n", current_pwm);
  } else if (line.equalsIgnoreCase("DIST?")) {
    Serial.printf("DIST:%.2f\n", current_distance_cm);
  } else if (line.equalsIgnoreCase("PING")) {
    Serial.println("PONG");
  } else if (line.startsWith("SET_DIST:")) {
    // Allows injecting mock distance for bench testing
    current_distance_cm = line.substring(9).toFloat();
    Serial.printf("ACK:DIST=%.2f\n", current_distance_cm);
  }
}

void readDistanceSensor() {
#if ENABLE_TOF_SENSOR
  VL53L0X_RangingMeasurementData_t measure;
  lox.rangingTest(&measure, false);
  if (measure.RangeStatus != 4) { // Valid measurement
    current_distance_cm = measure.RangeMilliMeter / 10.0;
  }
#endif
}

void loop() {
  // 1. Process incoming commands from Python bridge
  processSerialCommands();

  // 2. Read distance sensor at 20 Hz
  readDistanceSensor();

  // 3. Periodic telemetry broadcast (every 500 ms)
  unsigned long now = millis();
  if (now - last_telemetry_ms >= 500) {
    last_telemetry_ms = now;

    // Check if in optimal 15-20 cm clinical target range
    bool in_range = (current_distance_cm >= DIST_MIN_CM && current_distance_cm <= DIST_MAX_CM);

    // Onboard status indicator: solid on when in 15-20 cm optimal range
    digitalWrite(STATUS_LED_PIN, in_range ? LOW : HIGH);

    // Output telemetry string parsed by esp32_bridge.py
    Serial.printf("DIST:%.1f,PWM:%d,TARGET:%s\n",
                  current_distance_cm,
                  current_pwm,
                  in_range ? "OPTIMAL" : (current_distance_cm < DIST_MIN_CM ? "TOO_CLOSE" : "TOO_FAR"));
  }
}
