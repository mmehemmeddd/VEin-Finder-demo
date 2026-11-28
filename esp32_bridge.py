"""
esp32_bridge.py - Hardware Control Interface & Camera Source Switcher
Part of the Modular Vein Finder (Damar Aşkarlayıcı) Prototype.

This module provides a unified abstraction layer connecting:
1. Video Stream Switcher:
   - SIMULATED: 15-20 cm procedural optical simulation engine
   - WEBCAM: Local USB / NIR modified webcam (via OpenCV)
   - ESP32_STREAM: ESP32-CAM HTTP/MJPEG network video feed (e.g. http://192.168.4.1/stream)
   - TEST_IMAGE: Static calibration/test image from file
2. Hardware Control Interface (ESP32):
   - Serial & HTTP hooks for LED illumination PWM brightness control (0-255)
   - Distance telemetry parser (e.g. from a VL53L0X Time-of-Flight sensor)
   - 15-20 cm optimal working distance monitor and range alerts.
"""

import time
import urllib.request
import numpy as np

# Optional imports for OpenCV and Serial communication
try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False

try:
    import serial
    SERIAL_AVAILABLE = True
except Exception:
    SERIAL_AVAILABLE = False

from simulation import OpticalSimulationEngine


class CameraSourceType:
    SIMULATED = "simulated"
    WEBCAM = "webcam"
    ESP32_STREAM = "esp32_stream"
    TEST_IMAGE = "test_image"


class ESP32HardwareInterface:
    """
    Manages serial and HTTP communications with the ESP32 microcontroller.
    Handles LED PWM brightness commands and reads ToF distance telemetry.
    """

    def __init__(self, port: str = None, baudrate: int = 115200, esp32_ip: str = "192.168.4.1"):
        self.port = port
        self.baudrate = baudrate
        self.esp32_ip = esp32_ip
        self.serial_conn = None
        self.is_connected = False
        self.last_pwm_sent = 180
        self.telemetry_distance_cm = 17.5  # Default in 15-20 cm clinical target range

        self._connect_serial()

    def _connect_serial(self):
        """Attempts connection to ESP32 via USB Serial."""
        if not SERIAL_AVAILABLE or self.port is None:
            self.is_connected = False
            return

        try:
            self.serial_conn = serial.Serial(self.port, self.baudrate, timeout=0.1)
            self.is_connected = True
            print(f"[ESP32Bridge] Connected to ESP32 on {self.port} @ {self.baudrate} baud.")
        except Exception as e:
            self.is_connected = False
            print(f"[ESP32Bridge] Serial connection failed ({e}). Operating in simulated hardware mode.")

    def send_led_pwm(self, pwm_val: int) -> bool:
        """
        Sends LED PWM brightness command (0-255) to the ESP32.
        Command syntax: "LED:<pwm>\\n"
        """
        pwm_val = int(np.clip(pwm_val, 0, 255))
        self.last_pwm_sent = pwm_val

        # 1. Serial interface
        if self.is_connected and self.serial_conn:
            try:
                cmd = f"LED:{pwm_val}\n".encode('ascii')
                self.serial_conn.write(cmd)
                return True
            except Exception as e:
                print(f"[ESP32Bridge] Serial write error: {e}")
                self.is_connected = False

        # 2. HTTP interface (ESP32 Web Server)
        if self.esp32_ip:
            try:
                url = f"http://{self.esp32_ip}/control?var=led_pwm&val={pwm_val}"
                req = urllib.request.Request(url, method='GET')
                # Non-blocking short timeout
                urllib.request.urlopen(req, timeout=0.08)
                return True
            except Exception:
                pass  # Gracefully ignore if offline

        return False

    def read_distance_telemetry(self) -> float:
        """
        Reads real-time distance from ESP32's Time-of-Flight sensor (e.g. VL53L0X).
        Returns distance in centimeters.
        """
        if self.is_connected and self.serial_conn:
            try:
                line = self.serial_conn.readline().decode('ascii', errors='ignore').strip()
                # Expected format: "DIST:17.8" or "{\"distance_cm\": 17.8}"
                if line.startswith("DIST:"):
                    self.telemetry_distance_cm = float(line.split(":")[1])
                elif "distance_cm" in line:
                    import json
                    data = json.loads(line)
                    self.telemetry_distance_cm = float(data.get("distance_cm", self.telemetry_distance_cm))
            except Exception:
                pass
        return self.telemetry_distance_cm

    def set_mock_distance(self, distance_cm: float):
        """Used in simulation mode to update virtual ToF telemetry."""
        self.telemetry_distance_cm = float(distance_cm)

    def close(self):
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
            self.is_connected = False


class ESP32Bridge:
    """
    Unified manager bridging camera feeds (Simulation, Webcam, ESP32-CAM)
    and hardware control (LED PWM, ToF Distance).
    """

    def __init__(self,
                 initial_source: str = CameraSourceType.SIMULATED,
                 camera_index: int = 0,
                 esp32_ip: str = "192.168.4.1",
                 serial_port: str = None):
        self.source_type = initial_source
        self.camera_index = camera_index
        self.esp32_ip = esp32_ip

        # Hardware bridge
        self.hardware = ESP32HardwareInterface(port=serial_port, esp32_ip=esp32_ip)

        # Simulation engine (default)
        self.simulator = OpticalSimulationEngine(width=640, height=480)

        # External camera capture
        self.cap = None
        self._last_frame = None

        # State
        self.simulated_distance_cm = 17.5
        self.led_pwm = 180

        # Initialize requested source
        self.set_source(self.source_type)

    def set_source(self, source_type: str, param=None):
        """
        Switches the video stream source between:
        - CameraSourceType.SIMULATED
        - CameraSourceType.WEBCAM (param: camera integer index)
        - CameraSourceType.ESP32_STREAM (param: stream URL)
        - CameraSourceType.TEST_IMAGE (param: file path)
        """
        self.source_type = source_type
        print(f"[ESP32Bridge] Switching camera source to: {source_type}")

        # Clean up existing hardware capture
        if self.cap is not None:
            if hasattr(self.cap, 'release'):
                self.cap.release()
            self.cap = None

        if source_type == CameraSourceType.WEBCAM:
            if not CV2_AVAILABLE:
                print("[ESP32Bridge] Warning: OpenCV (cv2) is required for webcam access. Reverting to SIMULATED.")
                self.source_type = CameraSourceType.SIMULATED
                return
            cam_idx = int(param) if param is not None else self.camera_index
            self.cap = cv2.VideoCapture(cam_idx)
            if not self.cap.isOpened():
                print(f"[ESP32Bridge] Failed to open webcam #{cam_idx}. Falling back to SIMULATED.")
                self.source_type = CameraSourceType.SIMULATED

        elif source_type == CameraSourceType.ESP32_STREAM:
            if not CV2_AVAILABLE:
                print("[ESP32Bridge] Warning: OpenCV is required for ESP32 MJPEG stream. Reverting to SIMULATED.")
                self.source_type = CameraSourceType.SIMULATED
                return
            stream_url = str(param) if param else f"http://{self.esp32_ip}:81/stream"
            print(f"[ESP32Bridge] Connecting to ESP32 stream: {stream_url}")
            self.cap = cv2.VideoCapture(stream_url)

    def get_frame(self) -> np.ndarray:
        """
        Retrieves the next video frame (640x480 uint8 BGR) from the active source.
        """
        if self.source_type == CameraSourceType.SIMULATED:
            frame = self.simulator.get_frame(
                distance_cm=self.simulated_distance_cm,
                led_pwm=self.led_pwm
            )
            self._last_frame = frame
            return frame

        elif self.source_type in (CameraSourceType.WEBCAM, CameraSourceType.ESP32_STREAM):
            if self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    if frame.shape[:2] != (480, 640):
                        if CV2_AVAILABLE:
                            frame = cv2.resize(frame, (640, 480))
                        else:
                            frame = frame[:480, :640]
                    self._last_frame = frame
                    return frame

            # If capture fails, fallback to last known frame or simulated view
            if self._last_frame is not None:
                return self._last_frame
            return self.simulator.get_frame(self.simulated_distance_cm, self.led_pwm)

        return self.simulator.get_frame(self.simulated_distance_cm, self.led_pwm)

    def set_led_pwm(self, pwm: int):
        """Sets LED brightness and forwards to ESP32 hardware."""
        self.led_pwm = int(np.clip(pwm, 0, 255))
        self.hardware.send_led_pwm(self.led_pwm)

    def set_distance_cm(self, distance_cm: float):
        """Sets the working distance (10-30 cm, focused at 15-20 cm)."""
        self.simulated_distance_cm = float(np.clip(distance_cm, 5.0, 40.0))
        self.hardware.set_mock_distance(self.simulated_distance_cm)

    def get_distance_cm(self) -> float:
        """Returns the current distance measurement in centimeters."""
        if self.hardware.is_connected:
            return self.hardware.read_distance_telemetry()
        return self.simulated_distance_cm

    def evaluate_distance_status(self) -> tuple:
        """
        Evaluates whether the current distance is in the optimal 15-20 cm range.
        
        Returns:
            (status_code, status_text, bgr_color)
            - status_code: 0 (OPTIMAL 15-20 cm), -1 (TOO CLOSE <15 cm), +1 (TOO FAR >20 cm)
        """
        dist = self.get_distance_cm()
        if 15.0 <= dist <= 20.0:
            return (0, f"Distance: {dist:.1f} cm [OPTIMAL 15-20 cm] - READY", (40, 220, 40))  # Green
        elif dist < 15.0:
            return (-1, f"Distance: {dist:.1f} cm [TOO CLOSE <15 cm] - GLARE RISK", (0, 140, 255))  # Orange
        else:
            return (1, f"Distance: {dist:.1f} cm [TOO FAR >20 cm] - LOW SIGNAL", (40, 40, 230))  # Red

    def regenerate_synthetic_anatomy(self, seed: int = None, zone: str = "cubital"):
        """Regenerates the procedural vascular anatomy in the simulator."""
        self.simulator.regenerate_anatomy(seed, zone=zone)

    def close(self):
        """Releases all hardware and capture resources."""
        if self.cap is not None:
            if hasattr(self.cap, 'release'):
                self.cap.release()
            self.cap = None
        self.hardware.close()
