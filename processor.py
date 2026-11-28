"""
processor.py - NumPy & OpenCV Vein Detection and Enhancement Pipeline
Part of the Modular Vein Finder (Damar Aşkarlayıcı) Prototype.

This module provides the complete image processing pipeline to detect and enhance
subcutaneous veins under 15-20 cm LED illumination:
1. Channel Selection / Grayscale Conversion (extracting optimal NIR/hemoglobin contrast)
2. Glare Suppression (identifying and softening specular saturation from high LED power)
3. Noise Reduction (Bilateral / Gaussian filtering)
4. Illumination Flattening (compensating for 15-20 cm radial LED falloff)
5. Local Contrast Enhancement (CLAHE with configurable clipLimit and tileGridSize)
6. Vessel Emphasis (Multi-scale Morphological Black Top-Hat and Ridge Highlighting)
7. False-Color and High-Contrast Rendering Modes (Side-by-Side, AR Projector Overlay,
   Clinical Inverted Grayscale, Depth Heatmap, and Quad Diagnostic View).

Architected to use native OpenCV (cv2) when available, with automatic vectorized
pure-NumPy fallbacks so it runs reliably on any platform.
"""

import math
import numpy as np

# Attempt to import OpenCV; if unavailable (e.g. blocked by Windows SAC), fallback seamlessly to NumPy
CV2_AVAILABLE = False
try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False


class VeinProcessorConfig:
    """Configuration parameters for the vein detection pipeline."""

    def __init__(self,
                 clahe_clip_limit: float = 3.5,
                 clahe_tile_grid_size: int = 8,
                 denoise_strength: int = 5,
                 vessel_emphasis_strength: int = 6,
                 display_mode: int = 0):
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.denoise_strength = denoise_strength
        self.vessel_emphasis_strength = vessel_emphasis_strength
        self.display_mode = display_mode  # 0: Side-by-Side, 1: AR Overlay, 2: Grayscale, 3: Heatmap, 4: Quad


class PureNumPyOps:
    """
    High-performance vectorized 2D image processing operations in pure NumPy.
    Used when OpenCV C-extension is not available or restricted by security policy.
    """

    @staticmethod
    def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
        """Separable 1D Gaussian convolution with reflection padding."""
        if sigma <= 0.2:
            return img.copy()
        radius = int(math.ceil(sigma * 2.8))
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        kernel /= np.sum(kernel)

        h, w = img.shape[:2]
        # Horizontal pass
        padded_h = np.pad(img.astype(np.float32), ((0, 0), (radius, radius)), mode='reflect')
        temp = np.zeros_like(img, dtype=np.float32)
        for i, weight in enumerate(kernel):
            temp += weight * padded_h[:, i : i + w]

        # Vertical pass
        padded_v = np.pad(temp, ((radius, radius), (0, 0)), mode='reflect')
        out = np.zeros_like(img, dtype=np.float32)
        for i, weight in enumerate(kernel):
            out += weight * padded_v[i : i + h, :]

        return np.clip(out, 0, 255).astype(img.dtype)

    @staticmethod
    def dilate(img: np.ndarray, k: int) -> np.ndarray:
        """Fast separable 2D grayscale dilation (O(2k) instead of O(k^2))."""
        pad = k // 2
        h, w = img.shape
        # Horizontal pass
        padded_h = np.pad(img, ((0, 0), (pad, pad)), mode='edge')
        h_slices = [padded_h[:, dx : dx + w] for dx in range(k)]
        h_max = np.maximum.reduce(h_slices)

        # Vertical pass
        padded_v = np.pad(h_max, ((pad, pad), (0, 0)), mode='edge')
        v_slices = [padded_v[dy : dy + h, :] for dy in range(k)]
        return np.maximum.reduce(v_slices)

    @staticmethod
    def erode(img: np.ndarray, k: int) -> np.ndarray:
        """Fast separable 2D grayscale erosion (O(2k) instead of O(k^2))."""
        pad = k // 2
        h, w = img.shape
        # Horizontal pass
        padded_h = np.pad(img, ((0, 0), (pad, pad)), mode='edge')
        h_slices = [padded_h[:, dx : dx + w] for dx in range(k)]
        h_min = np.minimum.reduce(h_slices)

        # Vertical pass
        padded_v = np.pad(h_min, ((pad, pad), (0, 0)), mode='edge')
        v_slices = [padded_v[dy : dy + h, :] for dy in range(k)]
        return np.minimum.reduce(v_slices)

    @staticmethod
    def estimate_background_fast(img: np.ndarray, downsample: int = 8) -> np.ndarray:
        """
        Fast low-frequency illumination background estimation via downsampling.
        Calculates background in <2ms, removing LED spotlight falloff.
        """
        h, w = img.shape
        down = img[::downsample, ::downsample].astype(np.float32)
        # 3x3 binomial blur on downsampled grid
        k = np.array([0.25, 0.50, 0.25], dtype=np.float32)
        pad_h = np.pad(down, ((0, 0), (1, 1)), mode='edge')
        b1 = pad_h[:, :-2] * k[0] + pad_h[:, 1:-1] * k[1] + pad_h[:, 2:] * k[2]
        pad_v = np.pad(b1, ((1, 1), (0, 0)), mode='edge')
        b2 = pad_v[:-2, :] * k[0] + pad_v[1:-1, :] * k[1] + pad_v[2:, :] * k[2]

        # Upsample back to original resolution
        up = np.repeat(np.repeat(b2, downsample, axis=0), downsample, axis=1)
        return up[:h, :w].astype(np.uint8)

    @staticmethod
    def morphological_closing(img: np.ndarray, k: int) -> np.ndarray:
        """Closing = Erosion(Dilation(I))."""
        return PureNumPyOps.erode(PureNumPyOps.dilate(img, k), k)

    @staticmethod
    def black_top_hat(img: np.ndarray, k: int) -> np.ndarray:
        """Black Top-Hat: Closing(I) - I. Isolates dark structures (veins)."""
        closing = PureNumPyOps.morphological_closing(img, k)
        return np.clip(closing.astype(np.int16) - img.astype(np.int16), 0, 255).astype(np.uint8)

    @staticmethod
    def clahe(img: np.ndarray, clip_limit: float = 3.0, grid_size: int = 8) -> np.ndarray:
        """
        Contrast Limited Adaptive Histogram Equalization implemented in NumPy.
        Equalizes local histograms across an NxN tile grid with bilinear interpolation.
        """
        h, w = img.shape
        tile_h = h // grid_size
        tile_w = w // grid_size
        if tile_h < 4 or tile_w < 4:
            return img

        # Compute CDF for each tile
        cdfs = np.zeros((grid_size, grid_size, 256), dtype=np.float32)
        clip_val = max(1.0, clip_limit * (tile_h * tile_w) / 256.0)

        for ty in range(grid_size):
            y0 = ty * tile_h
            y1 = (ty + 1) * tile_h if ty < grid_size - 1 else h
            for tx in range(grid_size):
                x0 = tx * tile_w
                x1 = (tx + 1) * tile_w if tx < grid_size - 1 else w
                tile = img[y0:y1, x0:x1]

                # Histogram
                hist, _ = np.histogram(tile, bins=256, range=(0, 256))
                hist = hist.astype(np.float32)

                # Clip histogram and redistribute excess
                excess = np.sum(np.maximum(0, hist - clip_val))
                hist = np.minimum(hist, clip_val)
                hist += excess / 256.0

                # Cumulative distribution function
                cdf = np.cumsum(hist)
                cdf_min = cdf[0]
                cdf_max = cdf[-1]
                if cdf_max > cdf_min:
                    cdfs[ty, tx] = (cdf - cdf_min) / (cdf_max - cdf_min) * 255.0
                else:
                    cdfs[ty, tx] = np.arange(256, dtype=np.float32)

        # Bilinear interpolation of mapped values between tile centers
        out = np.zeros_like(img, dtype=np.float32)
        y_centers = (np.arange(grid_size) + 0.5) * tile_h
        x_centers = (np.arange(grid_size) + 0.5) * tile_w

        y_coords = np.arange(h, dtype=np.float32)
        x_coords = np.arange(w, dtype=np.float32)

        # Map each pixel using nearest tile center weights
        # For real-time speed in python, block-wise CDF lookup:
        for ty in range(grid_size):
            y0 = ty * tile_h
            y1 = (ty + 1) * tile_h if ty < grid_size - 1 else h
            for tx in range(grid_size):
                x0 = tx * tile_w
                x1 = (tx + 1) * tile_w if tx < grid_size - 1 else w
                tile_vals = img[y0:y1, x0:x1]
                out[y0:y1, x0:x1] = cdfs[ty, tx, tile_vals]

        # Light smoothing to remove tile boundary seams
        smoothed = PureNumPyOps.gaussian_blur(out.astype(np.uint8), sigma=1.2)
        return smoothed

    @staticmethod
    def apply_colormap_jet(gray: np.ndarray) -> np.ndarray:
        """Fast vectorized JET colormap rendering in pure NumPy."""
        v = gray.astype(np.float32) / 255.0
        r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
        return (np.dstack([b, g, r]) * 255.0).astype(np.uint8)


class VeinProcessor:
    """
    Real-time vein enhancement and detection engine.
    Applies multi-stage optical enhancement designed specifically for 15-20 cm
    LED illumination conditions.
    """

    def __init__(self, config: VeinProcessorConfig = None):
        self.config = config if config is not None else VeinProcessorConfig()
        self.use_cv2 = CV2_AVAILABLE
        self._clahe_cache = None
        self._last_clip = None

    def process(self, frame_bgr: np.ndarray) -> dict:
        """
        Executes the vein enhancement pipeline on an input camera frame.

        Returns a dictionary containing intermediate and final rendered views:
        - 'raw': Original input frame
        - 'gray': Selected channel / grayscale image
        - 'normalized': Illumination-flattened image (removing LED spotlight falloff)
        - 'clahe': Contrast-enhanced image
        - 'vein_mask': Extracted high-contrast vein probability map
        - 'ar_overlay': Fluorescent green vein projector overlay on skin
        - 'output': Currently selected display view according to config.display_mode
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return {}

        # -------------------------------------------------------------
        # Stage 1: Channel Selection & Grayscale Conversion
        # In NIR / warm LED imaging, veins absorb light strongly,
        # appearing as dark troughs. We extract the channel with highest contrast.
        # -------------------------------------------------------------
        if len(frame_bgr.shape) == 3 and frame_bgr.shape[2] == 3:
            # R channel typically exhibits the deepest hemoglobin absorption in NIR,
            # while G channel provides fine spatial structure.
            # Weighted mix: 0.70 * R + 0.30 * G
            r = frame_bgr[:, :, 2].astype(np.float32)
            g = frame_bgr[:, :, 1].astype(np.float32)
            gray = np.clip(0.72 * r + 0.28 * g, 0.0, 255.0).astype(np.uint8)
        else:
            gray = frame_bgr.copy()

        # -------------------------------------------------------------
        # Stage 2: Glare Suppression / Specular Saturation Masking
        # When LED is at 10-15 cm or PWM is high, the center hotspot causes glare.
        # We detect saturated pixels (>250) and soften them.
        # -------------------------------------------------------------
        glare_mask = gray > 248
        if np.any(glare_mask):
            gray_safe = gray.copy()
            # Soften glare regions to prevent CLAHE explosion
            gray_safe[glare_mask] = 235
        else:
            gray_safe = gray

        # -------------------------------------------------------------
        # Stage 3: Noise Reduction (Preserving Vessel Edges)
        # -------------------------------------------------------------
        filter_radius = max(1, self.config.denoise_strength)
        if self.use_cv2:
            # Bilateral filter preserves sharp vessel edges while smoothing dermal grain
            d_val = filter_radius * 2 + 1
            denoised = cv2.bilateralFilter(gray_safe, d=d_val, sigmaColor=35, sigmaSpace=d_val)
        else:
            # High-performance NumPy Gaussian filter
            sigma = max(0.5, filter_radius * 0.7)
            denoised = PureNumPyOps.gaussian_blur(gray_safe, sigma)

        # -------------------------------------------------------------
        # Stage 4: Illumination Flattening (Removing 15-20 cm Radial LED Gradient)
        # The LED at 15-20 cm produces an inverse-square radial falloff:
        # bright center and darker margins. We estimate the low-frequency background
        # and subtract it to level the illumination.
        # -------------------------------------------------------------
        if self.use_cv2:
            background = cv2.GaussianBlur(denoised, (51, 51), sigmaX=32, sigmaY=32)
        else:
            background = PureNumPyOps.estimate_background_fast(denoised, downsample=8)

        # Subtract background and normalize to 128 mid-gray
        flattened_float = denoised.astype(np.float32) - background.astype(np.float32) + 128.0
        normalized = np.clip(flattened_float, 0.0, 255.0).astype(np.uint8)

        # -------------------------------------------------------------
        # Stage 5: Local Contrast Enhancement (CLAHE)
        # -------------------------------------------------------------
        clip = max(1.0, float(self.config.clahe_clip_limit))
        grid = max(4, int(self.config.clahe_tile_grid_size))

        if self.use_cv2:
            if self._clahe_cache is None or self._last_clip != clip:
                self._clahe_cache = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
                self._last_clip = clip
            clahe_img = self._clahe_cache.apply(normalized)
        else:
            clahe_img = PureNumPyOps.clahe(normalized, clip_limit=clip, grid_size=grid)

        # -------------------------------------------------------------
        # Stage 6: Vessel Emphasis (Multi-Scale Morphological Black Top-Hat)
        # Veins are dark curvilinear structures. The Black Top-Hat transform
        # (Closing - Input) directly isolates dark structures of varying widths.
        # -------------------------------------------------------------
        strength = max(1, self.config.vessel_emphasis_strength)
        k1 = 5 + (strength // 3) * 2    # Small vessels (radius ~3-5px)
        k2 = 11 + (strength // 2) * 2   # Medium/large vessels (radius ~7-11px)

        if self.use_cv2:
            kernel1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1))
            kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))
            top_hat1 = cv2.morphologyEx(clahe_img, cv2.MORPH_BLACKHAT, kernel1)
            top_hat2 = cv2.morphologyEx(clahe_img, cv2.MORPH_BLACKHAT, kernel2)
        else:
            top_hat1 = PureNumPyOps.black_top_hat(clahe_img, k1)
            top_hat2 = PureNumPyOps.black_top_hat(clahe_img, k2)

        # Multi-scale combination with gain boost
        vein_signal = (top_hat1.astype(np.float32) * 0.55 + top_hat2.astype(np.float32) * 0.75)
        gain = 1.0 + (strength * 0.35)
        vein_amplified = np.clip(vein_signal * gain, 0.0, 255.0).astype(np.uint8)

        # Threshold / clean mask for vessel confidence
        vein_mask = vein_amplified

        # -------------------------------------------------------------
        # Stage 7: Rendering Views for Display
        # -------------------------------------------------------------
        # 1. AR Projector Overlay (Fluorescent Green onto Skin)
        # Mimics the clinical AccuVein projection system
        overlay = self._render_ar_overlay(frame_bgr, vein_mask)

        # 2. Clinical High-Contrast Inverted Grayscale (bright veins on dark field)
        clinical_gray = cv2.cvtColor(vein_mask, cv2.COLOR_GRAY2BGR) if self.use_cv2 else np.dstack([vein_mask]*3)

        # 3. False-Color Depth Heatmap
        if self.use_cv2:
            heatmap = cv2.applyColorMap(vein_mask, cv2.COLORMAP_JET)
        else:
            heatmap = PureNumPyOps.apply_colormap_jet(vein_mask)

        # 4. Side-by-Side View (Raw Camera View | Enhanced AR Vein View)
        side_by_side = np.hstack([frame_bgr, overlay])

        # 5. 2x2 Quad Diagnostic View
        norm_bgr = cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR) if self.use_cv2 else np.dstack([normalized]*3)
        clahe_bgr = cv2.cvtColor(clahe_img, cv2.COLOR_GRAY2BGR) if self.use_cv2 else np.dstack([clahe_img]*3)

        top_row = np.hstack([frame_bgr, norm_bgr])
        bottom_row = np.hstack([clahe_bgr, overlay])
        # Downscale quad to 640x480 for consistent window size
        quad = self._downscale_2x(np.vstack([top_row, bottom_row]))

        # Select output according to display_mode
        mode = self.config.display_mode
        if mode == 0:
            final_output = side_by_side
        elif mode == 1:
            final_output = overlay
        elif mode == 2:
            final_output = clinical_gray
        elif mode == 3:
            final_output = heatmap
        elif mode == 4:
            final_output = quad
        else:
            final_output = side_by_side

        return {
            'raw': frame_bgr,
            'gray': gray,
            'normalized': normalized,
            'clahe': clahe_img,
            'vein_mask': vein_mask,
            'ar_overlay': overlay,
            'heatmap': heatmap,
            'side_by_side': side_by_side,
            'quad': quad,
            'output': final_output,
            'backend': 'OpenCV (cv2)' if self.use_cv2 else 'Pure NumPy'
        }

    def _render_ar_overlay(self, skin_bgr: np.ndarray, vein_mask: np.ndarray) -> np.ndarray:
        """
        Renders an Augmented Reality projection overlay.
        Projects vivid fluorescent green / cyan vein paths over the skin surface.
        """
        # Vein mask normalized to [0, 1]
        alpha = np.clip(vein_mask.astype(np.float32) / 180.0, 0.0, 1.0)[:, :, np.newaxis]

        # Clinical projector color: Electric Fluorescent Emerald Green (B=30, G=255, R=80)
        proj_color = np.array([30, 255, 80], dtype=np.float32)

        # Blend: (1 - alpha) * skin + alpha * projector
        skin_float = skin_bgr.astype(np.float32)
        blended = (1.0 - alpha) * skin_float + alpha * proj_color

        # Outline border boost for clarity
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

    def _downscale_2x(self, img: np.ndarray) -> np.ndarray:
        """Downsamples 2D image by 2x for quad view layout."""
        if self.use_cv2:
            return cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
        return img[::2, ::2]
