"""
simulation.py - 15-20 cm LED Illumination & Optical Tissue Simulation
Part of the Modular Vein Finder (Damar Aşkarlayıcı) Prototype.

This module simulates:
1. Realistic subcutaneous skin tissue with branching synthetic venous networks
   (varying vessel thickness, depth, tortuosity, and hemoglobin absorption).
2. An LED light source at configurable distances (10-30 cm, focused at 15-20 cm):
   - Inverse-square distance falloff & radial distance attenuation
   - Angular beam spread (cosine spotlight profile)
   - Hemoglobin light absorption (veins appearing darker than tissue)
   - Surface specular reflection / glare when LED is too bright or too close
   - Sensor shot/thermal noise.
"""

import math
import time
import random
import numpy as np


class SimpleRNG:
    """
    Fast, reliable random number generator using Python's built-in random module
    and vectorized NumPy math.
    Avoids C-extension pyd dependencies (like numpy.random._bounded_integers)
    that can be blocked by Windows Smart App Control policies.
    """

    def __init__(self, seed: int = 42):
        self._rnd = random.Random(seed)
        self._seed_counter = int(seed)

    def uniform(self, low: float, high: float) -> float:
        return self._rnd.uniform(low, high)

    def random(self) -> float:
        return self._rnd.random()

    def integers(self, low: int, high: int) -> int:
        return self._rnd.randint(low, high - 1)

    def choice(self, seq):
        return self._rnd.choice(seq)

    def normal(self, mean: float, std: float, shape=None):
        if shape is None:
            return self._rnd.gauss(mean, std)
        # Vectorized Box-Muller transform using LCG in pure NumPy
        h, w = shape
        self._seed_counter = int((self._seed_counter * 1103515245 + 12345) & 0xFFFFFFFF)
        idx = np.arange(h * w, dtype=np.uint32) + np.uint32(self._seed_counter)
        state1 = (idx * np.uint32(1664525) + np.uint32(1013904223))
        state2 = (state1 * np.uint32(1664525) + np.uint32(1013904223))
        u1 = np.clip((state1 >> 9).astype(np.float32) / 8388608.0, 1e-6, 1.0)
        u2 = (state2 >> 9).astype(np.float32) / 8388608.0
        standard_normal = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
        return (mean + std * standard_normal.reshape(shape)).astype(np.float32)


class TissueVesselModel:
    """
    Generates procedural synthetic skin tissue patches with branching blood vessels.
    Models vessel depth, diameter, tortuosity, and subsurface light scattering.
    """

    def __init__(self, width: int = 640, height: int = 480, seed: int = 42):
        self.width = width
        self.height = height
        self.seed = seed
        self.vessel_map = None       # 2D float array [0, 1] for ground-truth vein attenuation
        self.depth_map = None        # 2D float array for vessel depth (mm)
        self.tissue_texture = None   # 2D float array [0, 1] for skin baseline reflectance
        self.regenerate(seed)

    def regenerate(self, seed: int = None, zone: str = "cubital"):
        """
        Regenerate a new randomized anatomical vascular tree and skin texture.
        If seed is None, dynamically creates a unique vascular pattern every time.
        """
        if seed is not None:
            self.seed = seed
        else:
            self.seed = int(time.time() * 1000) % 1000000 + random.randint(1, 999999)
        rng = SimpleRNG(self.seed)

        # 1. Procedural epidermal & dermal skin reflectance texture (subsurface scattering base)
        # Low frequency mottled variations + high-frequency skin pore noise
        y_coords, x_coords = np.mgrid[0:self.height, 0:self.width].astype(np.float32)

        # Multi-scale sinusoidal/perlin-like mottled texture
        freq1 = 0.008
        freq2 = 0.025
        mottle = (
            np.sin(freq1 * x_coords + rng.uniform(0, 2 * np.pi)) * 0.5 +
            np.cos(freq1 * y_coords + rng.uniform(0, 2 * np.pi)) * 0.5 +
            np.sin(freq2 * (x_coords + y_coords) + rng.uniform(0, 2 * np.pi)) * 0.25
        )
        # Normalize mottle to mild range [-0.04, +0.04]
        mottle = (mottle - np.mean(mottle)) / (np.std(mottle) + 1e-6) * 0.035

        # Fine skin pore noise (Gaussian)
        pore_noise = rng.normal(0.0, 0.015, (self.height, self.width)).astype(np.float32)

        # Base NIR reflectance of skin tissue under 850nm LED (~0.72)
        base_reflectance = 0.72
        self.tissue_texture = np.clip(base_reflectance + mottle + pore_noise, 0.55, 0.90)

        # 2. Procedural Vascular Network (Branching Venous Tree)
        # We simulate main subcutaneous vein trunks (e.g. cephalic, basilic, median cubital)
        # with secondary and tertiary tributaries branching off.
        vein_canvas = np.zeros((self.height, self.width), dtype=np.float32)
        depth_canvas = np.zeros((self.height, self.width), dtype=np.float32)

        num_trunks = rng.integers(2, 4)
        for trunk_idx in range(num_trunks):
            # Start position near top or left
            if rng.random() > 0.3:
                start_x = rng.uniform(self.width * 0.2, self.width * 0.8)
                start_y = rng.uniform(0, 20)
                angle = rng.uniform(math.pi * 0.40, math.pi * 0.60)  # Downward
            else:
                start_x = rng.uniform(0, 20)
                start_y = rng.uniform(self.height * 0.2, self.height * 0.8)
                angle = rng.uniform(-math.pi * 0.15, math.pi * 0.25)  # Rightward

            trunk_radius = rng.uniform(5.5, 9.0)  # Main trunk width (pixels)
            trunk_depth = rng.uniform(0.6, 1.2)   # Depth in mm (superficial vs mid-dermis)
            self._grow_vessel(
                vein_canvas, depth_canvas, rng,
                start_x, start_y, angle,
                length=rng.integers(380, 520),
                radius=trunk_radius,
                depth=trunk_depth,
                branch_prob=0.035,
                max_generation=3
            )

        # 3. Apply depth-dependent subcutaneous light scattering
        # In human tissue, deeper vessels suffer from diffuse photon scattering,
        # making their appearance wider and less sharp than superficial veins.
        self.vessel_map = self._simulate_subsurface_scattering(vein_canvas, depth_canvas)
        self.depth_map = depth_canvas

    def _grow_vessel(self, canvas, depth_canvas, rng, x, y, angle, length, radius, depth, branch_prob, max_generation):
        """Simulates growth of a blood vessel with realistic curvature and branching."""
        curr_x = float(x)
        curr_y = float(y)
        curr_angle = float(angle)
        curr_radius = float(radius)
        step_len = 3.0
        steps = int(length / step_len)

        for step in range(steps):
            if curr_x < 0 or curr_x >= self.width or curr_y < 0 or curr_y >= self.height:
                break

            # Gentle curvature / tortuosity
            curr_angle += rng.normal(0.0, 0.08)

            # Draw vessel cross-section disc into canvas
            r_int = int(math.ceil(curr_radius * 1.5))
            ix, iy = int(round(curr_x)), int(round(curr_y))
            x_min, x_max = max(0, ix - r_int), min(self.width, ix + r_int + 1)
            y_min, y_max = max(0, iy - r_int), min(self.height, iy + r_int + 1)

            if x_max > x_min and y_max > y_min:
                sub_y, sub_x = np.ogrid[y_min:y_max, x_min:x_max]
                dist_sq = (sub_x - curr_x)**2 + (sub_y - curr_y)**2
                mask = dist_sq <= (curr_radius**2)

                # Cylindrical cross-section profile: sqrt(1 - (d/r)^2)
                profile = np.zeros_like(dist_sq, dtype=np.float32)
                valid_idx = dist_sq < curr_radius**2
                profile[valid_idx] = np.sqrt(1.0 - dist_sq[valid_idx] / (curr_radius**2 + 1e-6))

                # Accumulate vessel density
                canvas[y_min:y_max, x_min:x_max] = np.maximum(
                    canvas[y_min:y_max, x_min:x_max],
                    profile * 0.95
                )
                depth_canvas[y_min:y_max, x_min:x_max] = np.where(
                    mask,
                    depth,
                    depth_canvas[y_min:y_max, x_min:x_max]
                )

            # Advance along angle
            curr_x += math.cos(curr_angle) * step_len
            curr_y += math.sin(curr_angle) * step_len

            # Gradual tapering
            curr_radius = max(1.2, curr_radius - 0.006)

            # Branching probability
            if max_generation > 0 and rng.random() < branch_prob and step > 20:
                branch_side = rng.choice([-1, 1])
                branch_angle = curr_angle + branch_side * rng.uniform(math.pi * 0.20, math.pi * 0.45)
                branch_radius = curr_radius * rng.uniform(0.55, 0.75)
                branch_depth = depth + rng.uniform(0.2, 0.8)
                branch_len = length * rng.uniform(0.4, 0.7)
                self._grow_vessel(
                    canvas, depth_canvas, rng,
                    curr_x, curr_y, branch_angle,
                    branch_len, branch_radius, branch_depth,
                    branch_prob * 0.7, max_generation - 1
                )

    def _simulate_subsurface_scattering(self, vein_canvas, depth_canvas):
        """
        Simulates optical blur of deeper vessels caused by tissue scattering.
        Uses separable 1D Gaussian kernel convolution implemented in pure NumPy.
        """
        # Multi-scale scattering blur: superficial veins stay sharp, deep veins blur
        # We blend an unblurred map with blurred versions weighted by depth
        scattered = vein_canvas.copy()

        # Gaussian blur with pure NumPy (separable 1D conv)
        def gaussian_blur_np(img, sigma):
            if sigma <= 0.1:
                return img
            k_radius = int(math.ceil(sigma * 3.0))
            x = np.arange(-k_radius, k_radius + 1, dtype=np.float32)
            kernel = np.exp(-0.5 * (x / sigma) ** 2)
            kernel /= np.sum(kernel)

            # Horizontal pass
            pad_h = np.pad(img, ((0, 0), (k_radius, k_radius)), mode='reflect')
            temp = np.zeros_like(img, dtype=np.float32)
            for i, w in enumerate(kernel):
                temp += w * pad_h[:, i : i + img.shape[1]]

            # Vertical pass
            pad_v = np.pad(temp, ((k_radius, k_radius), (0, 0)), mode='reflect')
            out = np.zeros_like(img, dtype=np.float32)
            for i, w in enumerate(kernel):
                out += w * pad_v[i : i + img.shape[0], :]
            return out

        scattered_blur = gaussian_blur_np(vein_canvas, sigma=2.5)

        # Depth weighting: depth in [0.5, 2.5] mm
        d_factor = np.clip((depth_canvas - 0.5) / 1.8, 0.0, 1.0)
        final_vein = (1.0 - d_factor) * vein_canvas + d_factor * scattered_blur
        return np.clip(final_vein, 0.0, 1.0)


class LEDIlluminationModel:
    """
    Physical optical model of an LED light source positioned at 10-30 cm
    (optimized for 15-20 cm working distance for clinical vein detection).
    
    Models:
    - Inverse-square distance falloff
    - Cosine-powered beam divergence across the field of view
    - Hemoglobin absorption along synthetic vessels
    - Surface specular reflection / glare when LED is too bright or close
    - Sensor noise.
    """

    def __init__(self,
                 target_width_cm: float = 9.6,
                 target_height_cm: float = 7.2,
                 ref_distance_cm: float = 17.5,
                 beam_half_angle_deg: float = 45.0,
                 specular_gloss: float = 0.35):
        """
        Args:
            target_width_cm: Physical field of view width (approx 9.6 cm forearm skin).
            target_height_cm: Physical field of view height (approx 7.2 cm).
            ref_distance_cm: Reference working distance (17.5 cm, center of 15-20 cm).
            beam_half_angle_deg: LED beam half-intensity angle (divergence).
            specular_gloss: Surface oiliness/specular reflection coefficient.
        """
        self.target_width_cm = target_width_cm
        self.target_height_cm = target_height_cm
        self.ref_distance_cm = ref_distance_cm
        self.beam_half_angle_deg = beam_half_angle_deg
        self.specular_gloss = specular_gloss

        # Calculate cosine exponent for beam divergence: I(theta) = I_0 * cos^m(theta)
        cos_half = math.cos(math.radians(beam_half_angle_deg))
        self.beam_exponent = -math.log(2.0) / math.log(max(cos_half, 0.01))

    def compute_illumination_fields(self,
                                    width: int,
                                    height: int,
                                    distance_cm: float,
                                    led_pwm: int,
                                    led_offset_x_cm: float = 0.0,
                                    led_offset_y_cm: float = 0.0):
        """
        Computes 2D irradiance fields (diffuse beam profile + specular highlight)
        across the skin surface at the specified distance and LED PWM value.

        Returns:
            irradiance: 2D float32 array of diffuse irradiance
            specular: 2D float32 array of specular reflection highlight
        """
        # Ensure distance is in valid testing range [10, 30] cm
        d = max(5.0, float(distance_cm))
        norm_pwm = np.clip(led_pwm, 0, 255) / 255.0

        # Physical coordinates (x, y) on skin surface relative to center (0, 0)
        x = np.linspace(-self.target_width_cm / 2.0, self.target_width_cm / 2.0, width, dtype=np.float32)
        y = np.linspace(-self.target_height_cm / 2.0, self.target_height_cm / 2.0, height, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(x, y)

        # Distance from LED (at x_led, y_led, d) to each surface point (x, y, 0)
        dx = grid_x - led_offset_x_cm
        dy = grid_y - led_offset_y_cm
        r_sq = dx**2 + dy**2 + d**2
        r = np.sqrt(r_sq)

        # Cosine of incident angle: cos(theta) = d / r
        cos_theta = d / r

        # 1. Inverse-Square Law & Beam Angular Falloff:
        # Irradiance E ~ (I_0 / r^2) * cos(theta) * cos^m(theta)
        # We normalize relative to the reference distance (17.5 cm)
        dist_factor = (self.ref_distance_cm / r)**2
        beam_factor = np.power(cos_theta, self.beam_exponent + 1.0)
        irradiance = norm_pwm * dist_factor * beam_factor

        # 2. Specular Reflection / Glare:
        # Stratum corneum Fresnel reflection is high at small angles (center hotspot).
        # When LED is closer (<14 cm) or PWM is high (>200), glare becomes prominent.
        spec_exponent = 28.0  # Sharpness of specular highlight
        spec_beam = np.power(cos_theta, spec_exponent)
        specular = self.specular_gloss * norm_pwm * dist_factor * spec_beam

        return irradiance.astype(np.float32), specular.astype(np.float32)

    def render_raw_camera_frame(self,
                                tissue_model: TissueVesselModel,
                                distance_cm: float = 17.5,
                                led_pwm: int = 180,
                                noise_level: float = 2.0,
                                rng: np.random.Generator = None) -> np.ndarray:
        """
        Renders the raw simulated camera sensor view (uint8 BGR, 640x480).
        Accurately combines LED distance falloff, tissue reflectance,
        hemoglobin absorption along vessel paths, specular glare, and sensor noise.
        """
        if rng is None:
            rng = SimpleRNG()

        width = tissue_model.width
        height = tissue_model.height

        # Compute optical fields
        irradiance, specular = self.compute_illumination_fields(width, height, distance_cm, led_pwm)

        # Hemoglobin NIR Light Absorption:
        # Veins absorb near-infrared light (760-850 nm) due to deoxygenated hemoglobin.
        # Absorption reduces reflected intensity along the vessel paths.
        absorption_strength = 0.48  # Maximum optical density of main vessels
        vein_attenuation = 1.0 - (absorption_strength * tissue_model.vessel_map)

        # Total diffuse backscattered light
        diffuse_signal = irradiance * tissue_model.tissue_texture * vein_attenuation

        # Combine diffuse signal + specular glare
        # Sensor response scaled so that nominal PWM=180 at d=17.5cm gives ~160 DN (comfortable exposure)
        sensor_scale = 230.0
        total_signal = (diffuse_signal + specular) * sensor_scale

        # Realistic camera sensor shot & thermal noise
        shot_noise = rng.normal(0.0, noise_level, (height, width)).astype(np.float32)
        measured_signal = np.clip(total_signal + shot_noise, 0.0, 255.0).astype(np.uint8)

        # Convert to BGR format mimicking an NIR-filtered monochrome / slightly warm medical sensor
        # Under NIR illumination, cameras capture mostly monochrome with slight channel leakage
        b_channel = (measured_signal * 0.92).astype(np.uint8)
        g_channel = (measured_signal * 0.96).astype(np.uint8)
        r_channel = measured_signal  # Red/NIR highest response

        raw_bgr = np.dstack([b_channel, g_channel, r_channel])
        return raw_bgr


class OpticalSimulationEngine:
    """
    High-level facade connecting the procedural tissue model with the optical LED illuminator.
    Provides easy access to simulated camera frames and metadata.
    """

    def __init__(self, width: int = 640, height: int = 480):
        self.tissue_model = TissueVesselModel(width=width, height=height, seed=101)
        self.led_model = LEDIlluminationModel(ref_distance_cm=17.5, beam_half_angle_deg=45.0)
        self.rng = SimpleRNG(2026)

    def get_frame(self, distance_cm: float = 17.5, led_pwm: int = 180) -> np.ndarray:
        """Returns the simulated raw camera BGR frame for given distance and PWM."""
        return self.led_model.render_raw_camera_frame(
            self.tissue_model,
            distance_cm=distance_cm,
            led_pwm=led_pwm,
            rng=self.rng
        )

    def regenerate_anatomy(self, seed: int = None, zone: str = "cubital"):
        """Regenerates a new patient vascular anatomy. If seed is None, creates a fresh unique pattern."""
        self.tissue_model.regenerate(seed, zone=zone)

    def get_ground_truth_mask(self) -> np.ndarray:
        """Returns binary/confidence ground truth vein mask for evaluation."""
        return (self.tissue_model.vessel_map * 255).astype(np.uint8)
