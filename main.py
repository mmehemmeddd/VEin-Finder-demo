"""
main.py - Interactive Real-Time Vein Finder (Damar Aşkarlayıcı) System
Part of the Modular Vein Finder Prototype.

This module provides an interactive real-time control interface with sliders for:
1. LED Distance (10 - 30 cm, focused at 15 - 20 cm clinical target range)
2. LED Intensity / PWM (0 - 255)
3. CLAHE Clip Limit (Local contrast strength)
4. Vessel Emphasis Strength (Morphological filter scale)
5. View Mode Switcher:
   - Mode 0: Side-by-Side (Raw 15-20cm Camera View | Enhanced AR Vein Display)
   - Mode 1: AR Projector Overlay (Fluorescent green vein projection onto skin)
   - Mode 2: Clinical Inverted Grayscale (High-contrast veins on dark field)
   - Mode 3: False-Color Depth Heatmap (JET/thermal depth visualization)
   - Mode 4: Quad Diagnostic View (Raw, Normalized Field, CLAHE, AR Overlay)
6. Camera Source Switcher (Simulated 15-20cm LED feed, Webcam, ESP32-CAM stream).

Provides a dual GUI engine:
- High-performance OpenCV GUI (cv2.namedWindow + cv2.createTrackbar + cv2.imshow)
- Native Tkinter GUI fallback (auto-selected if OpenCV is restricted by security policy)
"""

import sys
import os
import time
import argparse
import numpy as np

# Import our custom modules
from simulation import OpticalSimulationEngine
from processor import VeinProcessor, VeinProcessorConfig, CV2_AVAILABLE
from esp32_bridge import ESP32Bridge, CameraSourceType

if CV2_AVAILABLE:
    import cv2


def draw_hud_banner(frame: np.ndarray, distance_cm: float, status_text: str, status_color: tuple,
                    fps: float, pwm: int, mode_name: str, backend_name: str) -> np.ndarray:
    """
    Renders an on-screen medical display (OSD/HUD) overlay showing:
    - Distance status gauge with 15-20 cm target indicator
    - Active processing backend, FPS, PWM level, and current mode.
    """
    h, w = frame.shape[:2]
    annotated = frame.copy()

    # Draw dark translucent top bar
    bar_height = 42
    bar_rect = np.zeros((bar_height, w, 3), dtype=np.uint8)
    annotated[0:bar_height, :] = (annotated[0:bar_height, :] * 0.35 + bar_rect * 0.65).astype(np.uint8)

    # In OpenCV, use cv2.putText
    if CV2_AVAILABLE:
        # Distance badge
        cv2.rectangle(annotated, (8, 6), (280, 36), (20, 20, 20), -1)
        cv2.rectangle(annotated, (8, 6), (280, 36), status_color, 2)
        cv2.putText(annotated, status_text, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, status_color, 1, cv2.LINE_AA)

        # Telemetry & Status
        info_str = f"PWM: {pwm} | {backend_name} | {fps:.1f} FPS | Mode: {mode_name}"
        cv2.putText(annotated, info_str, (295, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)

        # Bottom help footer
        footer_y = h - 10
        cv2.putText(annotated, "[Q] Cixis  [S] Sekil cek  [R] Yeni anatomiya  [M] Rejim | by Mahammad",
                    (10, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)

    return annotated


# =============================================================================
# 1. OpenCV GUI Implementation
# =============================================================================
class OpenCVVeinFinderApp:
    """Native OpenCV GUI using namedWindow and trackbars."""

    WINDOW_NAME = "Vein Finder (Damar Askarlayici) - 15-20 cm Prototype"
    MODE_NAMES = ["Side-by-Side", "AR Overlay", "Clinical Grayscale", "Heatmap", "Quad View"]

    def __init__(self, bridge: ESP32Bridge, processor: VeinProcessor, initial_dist: float = 17.5, initial_pwm: int = 180):
        self.bridge = bridge
        self.processor = processor
        self.distance_cm = initial_dist
        self.pwm = initial_pwm

        self.bridge.set_distance_cm(self.distance_cm)
        self.bridge.set_led_pwm(self.pwm)

    def _setup_trackbars(self):
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

        # Distance: 10 - 30 cm (represented as mm or direct cm)
        cv2.createTrackbar("Distance (cm)", self.WINDOW_NAME, int(self.distance_cm), 30, self._on_distance)
        cv2.setTrackbarMin("Distance (cm)", self.WINDOW_NAME, 10)

        # LED PWM: 0 - 255
        cv2.createTrackbar("LED Brightness", self.WINDOW_NAME, self.pwm, 255, self._on_pwm)

        # CLAHE Clip Limit: 1 - 10
        cv2.createTrackbar("CLAHE Clip", self.WINDOW_NAME, int(self.processor.config.clahe_clip_limit), 10, self._on_clahe)
        cv2.setTrackbarMin("CLAHE Clip", self.WINDOW_NAME, 1)

        # Vessel Emphasis: 1 - 15
        cv2.createTrackbar("Vessel Boost", self.WINDOW_NAME, self.processor.config.vessel_emphasis_strength, 15, self._on_vessel)
        cv2.setTrackbarMin("Vessel Boost", self.WINDOW_NAME, 1)

        # View Mode: 0 - 4
        cv2.createTrackbar("View Mode", self.WINDOW_NAME, self.processor.config.display_mode, 4, self._on_mode)

    def _on_distance(self, val):
        self.distance_cm = max(10.0, float(val))
        self.bridge.set_distance_cm(self.distance_cm)

    def _on_pwm(self, val):
        self.pwm = int(val)
        self.bridge.set_led_pwm(self.pwm)

    def _on_clahe(self, val):
        self.processor.config.clahe_clip_limit = max(1.0, float(val))

    def _on_vessel(self, val):
        self.processor.config.vessel_emphasis_strength = max(1, int(val))

    def _on_mode(self, val):
        self.processor.config.display_mode = int(val)

    def run(self):
        self._setup_trackbars()
        print("\n" + "=" * 65)
        print(" [Vein Finder System Running - OpenCV GUI]")
        print(" - Focused on 15-20 cm LED distance")
        print(" - Keys: [Q]/[ESC]: Quit | [S]: Save Frame | [R]: New Vein Anatomy")
        print("         [M]: Next View Mode | [C]: Toggle Camera Source")
        print("=" * 65 + "\n")

        fps = 30.0
        last_time = time.time()
        frame_count = 0

        while True:
            t0 = time.time()

            # 1. Capture frame from bridge (Simulated 15-20cm LED or real camera)
            raw_frame = self.bridge.get_frame()

            # 2. Process through vein detection pipeline
            results = self.processor.process(raw_frame)
            output_frame = results['output']

            # 3. Calculate FPS
            dt = time.time() - t0
            fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-4))

            # 4. Draw HUD / Telemetry
            _, status_text, status_color = self.bridge.evaluate_distance_status()
            mode_idx = self.processor.config.display_mode
            mode_name = self.MODE_NAMES[mode_idx] if mode_idx < len(self.MODE_NAMES) else f"Mode {mode_idx}"

            hud_frame = draw_hud_banner(
                output_frame,
                distance_cm=self.distance_cm,
                status_text=status_text,
                status_color=status_color,
                fps=fps,
                pwm=self.pwm,
                mode_name=mode_name,
                backend_name=results.get('backend', 'OpenCV')
            )

            # 5. Show image
            cv2.imshow(self.WINDOW_NAME, hud_frame)

            # 6. Handle keyboard interaction
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q'), ord('Q')):
                break
            elif key in (ord('s'), ord('S')):
                fname = f"vein_snapshot_{int(time.time())}.png"
                cv2.imwrite(fname, hud_frame)
                print(f"[Snapshot] Saved frame to {fname}")
            elif key in (ord('r'), ord('R')):
                self.bridge.regenerate_synthetic_anatomy()
                print("[Simulation] Regenerated synthetic vascular anatomy.")
            elif key in (ord('m'), ord('M')):
                new_mode = (self.processor.config.display_mode + 1) % 5
                self.processor.config.display_mode = new_mode
                cv2.setTrackbarPos("View Mode", self.WINDOW_NAME, new_mode)
            elif key in (ord('c'), ord('C')):
                # Cycle camera source
                if self.bridge.source_type == CameraSourceType.SIMULATED:
                    self.bridge.set_source(CameraSourceType.WEBCAM, 0)
                else:
                    self.bridge.set_source(CameraSourceType.SIMULATED)

        cv2.destroyAllWindows()
        self.bridge.close()


# =============================================================================
# 2. Tkinter GUI Implementation (Universal Fallback)
# =============================================================================
class TkinterVeinFinderApp:
    """
    Universal GUI implementation built with Python's standard tkinter library.
    Works 100% out of the box on all Windows versions with zero C-extension issues.
    Features real-time sliders and high-speed PPM canvas rendering directly from NumPy.
    """

    MODE_NAMES = [
        "Mode 0: Side-by-Side (Raw 15-20cm View | Enhanced Vein Map)",
        "Mode 1: AR Projector Overlay (Fluorescent Green on Skin)",
        "Mode 2: Clinical Inverted Grayscale (High Contrast)",
        "Mode 3: False-Color Depth Heatmap (JET)",
        "Mode 4: 2x2 Quad Diagnostic View"
    ]

    def __init__(self, bridge: ESP32Bridge, processor: VeinProcessor, initial_dist: float = 17.5, initial_pwm: int = 180):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.bridge = bridge
        self.processor = processor

        self.distance_cm = initial_dist
        self.pwm = initial_pwm

        self.bridge.set_distance_cm(self.distance_cm)
        self.bridge.set_led_pwm(self.pwm)

        self.root = tk.Tk()
        self.root.title("Vein Finder (Damar Aşkarlayıcı) - 15-20 cm Prototype")
        self.root.geometry("1100x780")
        self.root.configure(bg="#1a1c23")

        self.photo_image = None
        self.is_running = True
        self.last_fps_time = time.time()
        self.fps = 30.0

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        tk = self.tk
        ttk = self.ttk

        # Main Layout: Left Control Panel + Right Video Display
        main_frame = tk.Frame(self.root, bg="#1a1c23")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        # ---------------- Control Panel (Left) ----------------
        ctrl_frame = tk.LabelFrame(main_frame, text=" Optical & Detection Controls ",
                                   bg="#232733", fg="#4cd137", font=("Segoe UI", 11, "bold"),
                                   padx=14, pady=12)
        ctrl_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))

        # Working Distance Slider (10 - 30 cm)
        tk.Label(ctrl_frame, text="LED Distance (15-20 cm Optimal):",
                 bg="#232733", fg="#e0e0e0", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(4, 0))
        self.dist_val_label = tk.Label(ctrl_frame, text=f"{self.distance_cm:.1f} cm",
                                       bg="#232733", fg="#00d2d3", font=("Segoe UI", 10, "bold"))
        self.dist_val_label.pack(anchor=tk.W)

        self.dist_slider = tk.Scale(ctrl_frame, from_=10.0, to=30.0, resolution=0.5,
                                    orient=tk.HORIZONTAL, length=240, bg="#232733", fg="#ffffff",
                                    highlightthickness=0, command=self._on_distance_change)
        self.dist_slider.set(self.distance_cm)
        self.dist_slider.pack(fill=tk.X, pady=(0, 10))

        # Status badge for distance
        self.dist_badge = tk.Label(ctrl_frame, text="[OPTIMAL 15-20 cm] - READY",
                                   bg="#2e7d32", fg="#ffffff", font=("Segoe UI", 9, "bold"), padx=6, pady=3)
        self.dist_badge.pack(fill=tk.X, pady=(0, 14))

        # LED PWM Brightness (0 - 255)
        tk.Label(ctrl_frame, text="LED Brightness / PWM (0-255):",
                 bg="#232733", fg="#e0e0e0", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W)
        self.pwm_val_label = tk.Label(ctrl_frame, text=f"{self.pwm}",
                                      bg="#232733", fg="#fbc531", font=("Segoe UI", 10, "bold"))
        self.pwm_val_label.pack(anchor=tk.W)

        self.pwm_slider = tk.Scale(ctrl_frame, from_=0, to=255, orient=tk.HORIZONTAL, length=240,
                                   bg="#232733", fg="#ffffff", highlightthickness=0,
                                   command=self._on_pwm_change)
        self.pwm_slider.set(self.pwm)
        self.pwm_slider.pack(fill=tk.X, pady=(0, 14))

        # CLAHE Clip Limit
        tk.Label(ctrl_frame, text="CLAHE Contrast Strength (1-10):",
                 bg="#232733", fg="#e0e0e0", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W)
        self.clahe_slider = tk.Scale(ctrl_frame, from_=1.0, to=10.0, resolution=0.5,
                                     orient=tk.HORIZONTAL, length=240, bg="#232733", fg="#ffffff",
                                     highlightthickness=0, command=self._on_clahe_change)
        self.clahe_slider.set(self.processor.config.clahe_clip_limit)
        self.clahe_slider.pack(fill=tk.X, pady=(0, 14))

        # Vessel Emphasis
        tk.Label(ctrl_frame, text="Vessel Emphasis Boost (1-15):",
                 bg="#232733", fg="#e0e0e0", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W)
        self.vessel_slider = tk.Scale(ctrl_frame, from_=1, to=15, orient=tk.HORIZONTAL, length=240,
                                      bg="#232733", fg="#ffffff", highlightthickness=0,
                                      command=self._on_vessel_change)
        self.vessel_slider.set(self.processor.config.vessel_emphasis_strength)
        self.vessel_slider.pack(fill=tk.X, pady=(0, 14))

        # Display Mode Selector
        tk.Label(ctrl_frame, text="Display View Mode:",
                 bg="#232733", fg="#e0e0e0", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(4, 2))
        self.mode_var = tk.StringVar(value=self.MODE_NAMES[self.processor.config.display_mode])
        self.mode_dropdown = ttk.Combobox(ctrl_frame, textvariable=self.mode_var,
                                          values=self.MODE_NAMES, state="readonly", width=30)
        self.mode_dropdown.pack(fill=tk.X, pady=(0, 16))
        self.mode_dropdown.bind("<<ComboboxSelected>>", self._on_mode_change)

        # Action Buttons
        btn_frame = tk.Frame(ctrl_frame, bg="#232733")
        btn_frame.pack(fill=tk.X, pady=(6, 0))

        tk.Button(btn_frame, text="🎯 Dəriyə Tut (Yeni Damar Skan Et)", bg="#10b981", fg="#ffffff",
                  font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=8, pady=6,
                  command=self._on_regenerate).pack(fill=tk.X, pady=3)

        tk.Button(btn_frame, text="🌐 Veb Tətbiqi Aç (Brauzerdə Bax)", bg="#8854d0", fg="#ffffff",
                  font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=8, pady=5,
                  command=self._open_web_app).pack(fill=tk.X, pady=3)

        tk.Button(btn_frame, text="📷 Şəkil Çək (Yadda Saxla)", bg="#3867d6", fg="#ffffff",
                  font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=8, pady=5,
                  command=self._on_snapshot).pack(fill=tk.X, pady=3)

        # Telemetry info box
        self.telemetry_label = tk.Label(ctrl_frame, text="Sistem: Pure NumPy | FPS: --",
                                        bg="#1e272e", fg="#a4b0be", font=("Consolas", 8),
                                        padx=8, pady=5, relief=tk.SUNKEN)
        self.telemetry_label.pack(fill=tk.X, side=tk.BOTTOM, pady=(6, 0))

        # Description and Author box in Azerbaijani
        desc_box = tk.Frame(ctrl_frame, bg="#171923", padx=8, pady=8, highlightbackground="#383e4e", highlightthickness=1)
        desc_box.pack(fill=tk.X, side=tk.BOTTOM, pady=(10, 4))

        desc_lbl = tk.Label(
            desc_box,
            text="15–20 sm LED işıq mənbəyi ilə işləyən damar aşkarlayıcı prototipi. "
                 "Optik simulyasiya, real vaxt damar gücləndirilməsi və ESP32 inteqrasiyası.",
            bg="#171923", fg="#c8d6e5", font=("Segoe UI", 8),
            justify=tk.LEFT, wraplength=230
        )
        desc_lbl.pack(anchor=tk.W)

        author_lbl = tk.Label(
            desc_box,
            text="by Mahammad",
            bg="#171923", fg="#00d2d3",
            font=("Segoe UI", 9, "bold italic")
        )
        author_lbl.pack(anchor=tk.E, pady=(4, 0))

        # ---------------- Video Display (Right) ----------------
        display_frame = tk.Frame(main_frame, bg="#111317")
        display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(display_frame, bg="#0d0e12", highlightthickness=1,
                               highlightbackground="#34495e")
        self.canvas.pack(fill=tk.BOTH, expand=True)

    def _on_distance_change(self, val):
        self.distance_cm = float(val)
        self.dist_val_label.config(text=f"{self.distance_cm:.1f} cm")
        self.bridge.set_distance_cm(self.distance_cm)
        self._update_distance_badge()

    def _update_distance_badge(self):
        status_code, status_text, _ = self.bridge.evaluate_distance_status()
        if status_code == 0:
            self.dist_badge.config(text="[OPTIMAL 15-20 cm] - READY", bg="#2e7d32")
        elif status_code < 0:
            self.dist_badge.config(text="[TOO CLOSE <15 cm] - GLARE RISK", bg="#e67e22")
        else:
            self.dist_badge.config(text="[TOO FAR >20 cm] - LOW SIGNAL", bg="#c0392b")

    def _on_pwm_change(self, val):
        self.pwm = int(val)
        self.pwm_val_label.config(text=f"{self.pwm}")
        self.bridge.set_led_pwm(self.pwm)

    def _on_clahe_change(self, val):
        self.processor.config.clahe_clip_limit = float(val)

    def _on_vessel_change(self, val):
        self.processor.config.vessel_emphasis_strength = int(val)

    def _on_mode_change(self, event=None):
        sel = self.mode_dropdown.current()
        if sel >= 0:
            self.processor.config.display_mode = sel

    def _on_regenerate(self):
        # Triggers fresh unique vascular anatomy every time
        self.bridge.regenerate_synthetic_anatomy()
        print("[Simulation] Yeni fərqli damar anatomiyası generasiya olundu.")

    def _open_web_app(self):
        import webbrowser
        index_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
        webbrowser.open(f"file:///{index_file.replace(os.sep, '/')}")
        print("[Web App] Veb tətbiq brauzerdə açıldı.")

    def _on_snapshot(self):
        raw_frame = self.bridge.get_frame()
        res = self.processor.process(raw_frame)
        fname = f"vein_snapshot_{int(time.time())}.bmp"
        self._save_bmp(fname, res['output'])
        print(f"[Snapshot] Saved current frame to {fname}")

    def _save_bmp(self, filepath: str, bgr_array: np.ndarray):
        """Saves BGR numpy array as uncompressed 24-bit BMP without any dependencies."""
        import struct
        h, w, _ = bgr_array.shape
        row_bytes = (w * 3 + 3) & (~3)
        padding = row_bytes - w * 3
        image_size = row_bytes * h
        file_size = 54 + image_size
        bmp_header = struct.pack('<2sIHHI', b'BM', file_size, 0, 0, 54)
        dib_header = struct.pack('<IIIHHIIIIII', 40, w, h, 1, 24, 0, image_size, 2835, 2835, 0, 0)
        with open(filepath, 'wb') as f:
            f.write(bmp_header)
            f.write(dib_header)
            flipped = np.ascontiguousarray(bgr_array[::-1, :, :])
            if padding == 0:
                f.write(flipped.tobytes())
            else:
                pad_bytes = b'\x00' * padding
                for row in flipped:
                    f.write(row.tobytes())
                    f.write(pad_bytes)

    def _render_frame_to_canvas(self, bgr_img: np.ndarray):
        """Converts BGR NumPy array to Tkinter PhotoImage using fast PPM format."""
        h, w = bgr_img.shape[:2]
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()

        # Canvas bounds check
        if canvas_w < 10 or canvas_h < 10:
            canvas_w, canvas_h = 640, 480

        # Fit preserving aspect ratio
        scale = min(canvas_w / w, canvas_h / h, 1.0)
        disp_w = max(1, int(w * scale))
        disp_h = max(1, int(h * scale))

        # Downsample or resize if needed
        if scale < 0.95:
            step = int(1.0 / scale)
            bgr_disp = bgr_img[::step, ::step]
        else:
            bgr_disp = bgr_img

        dh, dw = bgr_disp.shape[:2]

        # Convert BGR to RGB
        rgb_disp = np.ascontiguousarray(bgr_disp[:, :, ::-1])

        # Pack into Netpbm P6 PPM format (supported natively by Tkinter PhotoImage)
        ppm_header = f"P6 {dw} {dh} 255\n".encode('ascii')
        ppm_data = ppm_header + rgb_disp.tobytes()

        # Update PhotoImage
        self.photo_image = self.tk.PhotoImage(data=ppm_data)
        self.canvas.delete("all")
        self.canvas.create_image(canvas_w // 2, canvas_h // 2, anchor=self.tk.CENTER, image=self.photo_image)

    def update_loop(self):
        """Main rendering loop."""
        if not self.is_running:
            return

        t0 = time.time()

        # 1. Capture and process frame
        raw_frame = self.bridge.get_frame()
        res = self.processor.process(raw_frame)
        output_frame = res.get('output', raw_frame)

        # 2. Render to Tkinter canvas
        self._render_frame_to_canvas(output_frame)

        # 3. Calculate FPS & update telemetry
        dt = time.time() - t0
        self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(dt, 1e-4))
        self.telemetry_label.config(text=f"Backend: {res.get('backend', 'NumPy')} | FPS: {self.fps:.1f}")

        # Schedule next frame (aiming for 30-40 FPS)
        self.root.after(20, self.update_loop)

    def run(self):
        print("\n" + "=" * 65)
        print(" [Vein Finder System Running - Tkinter Universal GUI]")
        print(" - Focused on 15-20 cm LED distance")
        print(" - Interactive Sliders: Distance, PWM, CLAHE, Vessel Boost")
        print("=" * 65 + "\n")
        self.root.after(100, self.update_loop)
        self.root.mainloop()

    def _on_close(self):
        self.is_running = False
        self.bridge.close()
        self.root.destroy()


# =============================================================================
# Main CLI Entry Point
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Modular Vein Finder (Damar Aşkarlayıcı) - 15-20 sm LED Prototipi | by Mahammad"
    )
    parser.add_argument("--distance", type=float, default=17.5,
                        help="Initial LED distance in cm (10-30 cm, default: 17.5 in 15-20cm target)")
    parser.add_argument("--pwm", type=int, default=180,
                        help="Initial LED brightness PWM (0-255, default: 180)")
    parser.add_argument("--mode", type=int, default=0,
                        help="Initial view mode (0: Side-by-Side, 1: AR Overlay, 2: Grayscale, 3: Heatmap, 4: Quad)")
    parser.add_argument("--source", type=str, default=CameraSourceType.SIMULATED,
                        choices=[CameraSourceType.SIMULATED, CameraSourceType.WEBCAM, CameraSourceType.ESP32_STREAM],
                        help="Camera feed source (default: simulated)")
    parser.add_argument("--gui", type=str, default="auto", choices=["auto", "cv2", "tkinter"],
                        help="GUI engine to use: auto, cv2, or tkinter (default: auto)")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run automated non-interactive pipeline benchmark and exit")
    args = parser.parse_args()

    # 1. Initialize Pipeline Config & Processor
    config = VeinProcessorConfig(
        clahe_clip_limit=3.5,
        clahe_tile_grid_size=8,
        denoise_strength=5,
        vessel_emphasis_strength=6,
        display_mode=args.mode
    )
    processor = VeinProcessor(config=config)

    # 2. Initialize ESP32 Bridge
    bridge = ESP32Bridge(
        initial_source=args.source,
        camera_index=0
    )
    bridge.set_distance_cm(args.distance)
    bridge.set_led_pwm(args.pwm)

    # Benchmark mode check
    if args.benchmark:
        print("[Benchmark] Running 50-frame pipeline benchmark...")
        t_start = time.time()
        for i in range(50):
            frame = bridge.get_frame()
            _ = processor.process(frame)
        total_dt = time.time() - t_start
        print(f"[Benchmark] 50 frames completed in {total_dt:.3f} s ({50.0/total_dt:.1f} FPS)")
        bridge.close()
        return

    # 3. Determine GUI Backend
    use_cv2_gui = False
    if args.gui == "cv2":
        use_cv2_gui = CV2_AVAILABLE
        if not CV2_AVAILABLE:
            print("[Warning] OpenCV cv2 GUI requested but cv2 is unavailable. Falling back to Tkinter.")
    elif args.gui == "tkinter":
        use_cv2_gui = False
    else:  # "auto"
        use_cv2_gui = CV2_AVAILABLE

    # 4. Launch Selected GUI
    if use_cv2_gui:
        try:
            app = OpenCVVeinFinderApp(bridge, processor, initial_dist=args.distance, initial_pwm=args.pwm)
            app.run()
        except Exception as e:
            print(f"[OpenCV GUI Error] {e}. Falling back to Tkinter GUI...")
            app = TkinterVeinFinderApp(bridge, processor, initial_dist=args.distance, initial_pwm=args.pwm)
            app.run()
    else:
        app = TkinterVeinFinderApp(bridge, processor, initial_dist=args.distance, initial_pwm=args.pwm)
        app.run()


if __name__ == "__main__":
    main()
