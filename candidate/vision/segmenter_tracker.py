"""High-FPS local segmentation, mask cleaning, spatial geometry extraction, and tracking."""

from __future__ import annotations

import math
import time
from typing import Any, Optional

import cv2
import numpy as np

from .grounder import AsyncGrounderWorker, GroundingResult, VisionGrounder


def extract_mask_geometry(
    mask: np.ndarray,
    frame_shape: tuple[int, ...],
    clean: bool = True,
) -> dict[str, Any]:
    """Compute exact spatial geometry directly from a binary segmentation mask.

    Returns centroid (px & normalized), tight bbox [x, y, w, h], principal-axis
    orientation_deg in [-90, 90), area_px, area_pct, and oriented box points.
    """
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if mask is None or mask.size == 0:
        return {
            "present": False,
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": [0, 0, 0, 0],
            "orientation_deg": None,
            "obb_points": [],
            "mask": np.zeros((h, w), dtype=np.uint8),
        }

    bin_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    if bin_mask.shape[:2] != (h, w):
        bin_mask = cv2.resize(bin_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    if clean and np.any(bin_mask):
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, k_open)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k_close)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_idx = 1 + int(np.argmax(areas))
            bin_mask = np.where(labels == best_idx, 255, 0).astype(np.uint8)

    area_px = int(np.count_nonzero(bin_mask))
    if area_px == 0:
        return {
            "present": False,
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": [0, 0, 0, 0],
            "orientation_deg": None,
            "obb_points": [],
            "mask": bin_mask,
        }

    bx, by, bw, bh = cv2.boundingRect(bin_mask)
    m = cv2.moments(bin_mask, binaryImage=True)
    if m["m00"] > 0:
        cx = float(m["m10"] / m["m00"])
        cy = float(m["m01"] / m["m00"])
        denom = float(m["mu20"] - m["mu02"])
        numer = float(2.0 * m["mu11"])
        if abs(denom) < 1e-9 and abs(numer) < 1e-9:
            angle_deg = 0.0
        else:
            angle_deg = 0.5 * math.degrees(math.atan2(numer, denom))
    else:
        cx = bx + bw * 0.5
        cy = by + bh * 0.5
        angle_deg = 0.0

    # Normalize principal-axis angle to [-90, 90)
    while angle_deg >= 90.0:
        angle_deg -= 180.0
    while angle_deg < -90.0:
        angle_deg += 180.0

    pts = cv2.findNonZero(bin_mask)
    obb_pts: list[list[int]] = []
    if pts is not None and len(pts) >= 5:
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        obb_pts = [[int(round(px)), int(round(py))] for px, py in box]

    return {
        "present": True,
        "area_px": area_px,
        "area_pct": round(100.0 * float(area_px) / float(max(1, h * w)), 4),
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / float(w), 5), round(cy / float(h), 5)],
        "bbox": [int(bx), int(by), int(bw), int(bh)],
        "orientation_deg": round(angle_deg, 2),
        "obb_points": obb_pts,
        "mask": bin_mask,
    }


def _normalized_ncc(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
    a = patch_a.astype(np.float32).ravel()
    b = patch_b.astype(np.float32).ravel()
    a -= a.mean()
    b -= b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(a, b) / denom)


class FastSegmenterTracker:
    """Fast local segmentation & appearance-verified tracker operating at >= 60 FPS on CPU."""

    def __init__(self, work_width: int = 640, miss_patience: int = 2) -> None:
        self.work_width = work_width
        self.miss_patience = miss_patience

        self._has_model = False
        self._ll_lut: Optional[np.ndarray] = None
        self._fg_lab_mean: Optional[np.ndarray] = None
        self._fg_lab_std: Optional[np.ndarray] = None
        self._bg_lab_mean: Optional[np.ndarray] = None
        self._bg_lab_std: Optional[np.ndarray] = None
        self._sat_weight: float = 0.65
        self._template_gray: Optional[np.ndarray] = None

        self._status: str = "REACQUIRING"
        self._miss_count: int = 0
        self._last_ts_ms: Optional[float] = None
        self._last_centroid: Optional[np.ndarray] = None  # working coords
        self._prev_centroid_orig: Optional[np.ndarray] = None  # original frame coords
        self._velocity: np.ndarray = np.zeros(2, dtype=np.float32)  # px / ms in work coords
        self._box_size: np.ndarray = np.array([64.0, 64.0], dtype=np.float32)
        self._expected_area: float = 2000.0
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _to_work(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        if w <= self.work_width:
            return frame, 1.0
        scale = float(self.work_width) / float(w)
        work = cv2.resize(frame, (self.work_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        return work, scale

    def update_from_grounding(self, frame: np.ndarray, grounding: GroundingResult) -> None:
        """Build or refresh local appearance model from a VLM/mock grounding result."""
        work, _ = self._to_work(frame)
        wh, ww = work.shape[:2]

        if not grounding.present:
            self._miss_count += 1
            if self._miss_count >= 1:
                self._status = "LOST"
                self._velocity[:] = 0.0
            return

        nx, ny, nw, nh = grounding.bbox_norm
        x0 = max(0, min(ww - 2, int(round(nx * ww))))
        y0 = max(0, min(wh - 2, int(round(ny * wh))))
        bw = max(8, min(ww - x0, int(round(nw * ww))))
        bh = max(8, min(wh - y0, int(round(nh * wh))))

        # Inner core (65%) for pure foreground statistics, outer ring for local background
        pad_x = max(1, int(bw * 0.18))
        pad_y = max(1, int(bh * 0.18))
        cx0 = min(ww - 2, x0 + pad_x)
        cy0 = min(wh - 2, y0 + pad_y)
        cx1 = max(cx0 + 2, x0 + bw - pad_x)
        cy1 = max(cy0 + 2, y0 + bh - pad_y)

        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2Lab).astype(np.float32)
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

        fg_hsv = hsv[cy0:cy1, cx0:cx1]
        fg_lab = lab[cy0:cy1, cx0:cx1]

        ring_x0 = max(0, x0 - int(bw * 0.5))
        ring_y0 = max(0, y0 - int(bh * 0.5))
        ring_x1 = min(ww, x0 + bw + int(bw * 0.5))
        ring_y1 = min(wh, y0 + bh + int(bh * 0.5))

        ring_mask = np.ones((ring_y1 - ring_y0, ring_x1 - ring_x0), dtype=bool)
        ex0 = max(0, (x0 - int(bw * 0.1)) - ring_x0)
        ey0 = max(0, (y0 - int(bh * 0.1)) - ring_y0)
        ex1 = min(ring_x1 - ring_x0, (x0 + bw + int(bw * 0.1)) - ring_x0)
        ey1 = min(ring_y1 - ring_y0, (y0 + bh + int(bh * 0.1)) - ring_y0)
        if ex1 > ex0 and ey1 > ey0:
            ring_mask[ey0:ey1, ex0:ex1] = False

        bg_hsv_all = hsv[ring_y0:ring_y1, ring_x0:ring_x1]
        bg_lab_all = lab[ring_y0:ring_y1, ring_x0:ring_x1]
        if np.any(ring_mask):
            bg_hsv_pix = bg_hsv_all[ring_mask]
            bg_lab_pix = bg_lab_all[ring_mask]
        else:
            bg_hsv_pix = bg_hsv_all.reshape(-1, 3)
            bg_lab_pix = bg_lab_all.reshape(-1, 3)

        # 2D Hue-Saturation foreground likelihood table (24 x 16) without uniform additive floor on fg
        h_bins, s_bins = 24, 16
        fg_h = np.clip((fg_hsv[:, :, 0].ravel().astype(np.int32) * h_bins) // 180, 0, h_bins - 1)
        fg_s = np.clip((fg_hsv[:, :, 1].ravel().astype(np.int32) * s_bins) // 256, 0, s_bins - 1)
        fg_hist = np.bincount(fg_h * s_bins + fg_s, minlength=h_bins * s_bins).reshape(h_bins, s_bins).astype(np.float32)
        fg_hist = cv2.GaussianBlur(fg_hist, (3, 3), 0.7)
        fg_hist = fg_hist / max(1e-6, float(fg_hist.sum()))

        bg_h = np.clip((bg_hsv_pix[:, 0].astype(np.int32) * h_bins) // 180, 0, h_bins - 1)
        bg_s = np.clip((bg_hsv_pix[:, 1].astype(np.int32) * s_bins) // 256, 0, s_bins - 1)
        bg_hist = np.bincount(bg_h * s_bins + bg_s, minlength=h_bins * s_bins).reshape(h_bins, s_bins).astype(np.float32)
        bg_hist = cv2.GaussianBlur(bg_hist, (3, 3), 0.7)
        bg_hist = (bg_hist + 0.25) / (float(bg_hist.sum()) + 0.25 * h_bins * s_bins)

        # Unseen colors have fg_hist == 0 -> ratio == 0 instead of 0.5
        ratio = fg_hist / (fg_hist + bg_hist + 1e-6)
        self._ll_lut = np.clip(ratio, 0.0, 1.0).astype(np.float32)

        fg_lab_pix = fg_lab.reshape(-1, 3)
        self._fg_lab_mean = np.median(fg_lab_pix, axis=0).astype(np.float32)
        self._fg_lab_std = np.maximum(np.std(fg_lab_pix, axis=0), np.array([14.0, 10.0, 10.0], dtype=np.float32))
        self._bg_lab_mean = np.median(bg_lab_pix, axis=0).astype(np.float32)
        self._bg_lab_std = np.maximum(np.std(bg_lab_pix, axis=0), np.array([18.0, 14.0, 14.0], dtype=np.float32))

        fg_sat_mean = float(np.mean(fg_hsv[:, :, 1]))
        self._sat_weight = float(np.clip((fg_sat_mean - 28.0) / 70.0, 0.25, 0.90))
        self._template_gray = cv2.resize(gray[y0:y0 + bh, x0:x0 + bw], (32, 32), interpolation=cv2.INTER_AREA)

        self._last_centroid = np.array([x0 + bw * 0.5, y0 + bh * 0.5], dtype=np.float32)
        self._box_size = np.array([float(bw), float(bh)], dtype=np.float32)
        self._expected_area = max(60.0, float(bw * bh) * 0.65)
        self._miss_count = 0
        self._has_model = True
        self._status = "TRACKING"

    def _compute_fg_score(self, hsv_roi: np.ndarray, lab_roi: np.ndarray) -> np.ndarray:
        h_idx = np.clip((hsv_roi[:, :, 0].astype(np.int32) * 24) // 180, 0, 23)
        s_idx = np.clip((hsv_roi[:, :, 1].astype(np.int32) * 16) // 256, 0, 15)
        p_hs = self._ll_lut[h_idx, s_idx]

        d_fg = np.sum(((lab_roi - self._fg_lab_mean) / self._fg_lab_std) ** 2, axis=2)
        d_bg = np.sum(((lab_roi - self._bg_lab_mean) / self._bg_lab_std) ** 2, axis=2)
        l_fg = np.exp(-0.32 * d_fg)
        l_bg = np.exp(-0.32 * d_bg)
        # Gate by foreground proximity so out-of-distribution colors score ~0
        p_lab = (l_fg / (l_fg + l_bg + 1e-6)) * np.exp(-0.12 * d_fg)

        return (self._sat_weight * p_hs + (1.0 - self._sat_weight) * p_lab).astype(np.float32)

    def _search_roi(
        self,
        hsv: np.ndarray,
        lab: np.ndarray,
        gray: np.ndarray,
        rx0: int,
        ry0: int,
        rx1: int,
        ry1: int,
        pred_cx: float,
        pred_cy: float,
        restrict_jump: bool,
    ) -> Optional[tuple[np.ndarray, float, float, float]]:
        hsv_roi = hsv[ry0:ry1, rx0:rx1]
        lab_roi = lab[ry0:ry1, rx0:rx1]
        gray_roi = gray[ry0:ry1, rx0:rx1]
        rh, rw = hsv_roi.shape[:2]
        if rh < 4 or rw < 4:
            return None

        fg_score = self._compute_fg_score(hsv_roi, lab_roi)
        if restrict_jump:
            yy, xx = np.mgrid[ry0:ry1, rx0:rx1]
            sigma = max(20.0, 0.9 * float(np.max(self._box_size)))
            spatial = np.exp(-0.5 * (((xx - pred_cx) ** 2 + (yy - pred_cy) ** 2) / (sigma ** 2)))
            combined = fg_score * (0.72 + 0.28 * spatial)
        else:
            combined = fg_score

        raw_bin = (combined > 0.56).astype(np.uint8) * 255
        clean_bin = cv2.morphologyEx(raw_bin, cv2.MORPH_OPEN, self._k_open)
        clean_bin = cv2.morphologyEx(clean_bin, cv2.MORPH_CLOSE, self._k_close)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(clean_bin, connectivity=8)
        min_area = max(25.0, 0.20 * self._expected_area)
        max_area = max(min_area + 50.0, 3.8 * self._expected_area)
        max_jump = max(65.0, 1.35 * float(np.max(self._box_size)))

        best_rank = -1.0
        best_tuple: Optional[tuple[np.ndarray, float, float, float]] = None

        for idx in range(1, num_labels):
            area = float(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            cx = float(rx0 + centroids[idx][0])
            cy = float(ry0 + centroids[idx][1])
            dist = math.hypot(cx - pred_cx, cy - pred_cy)
            if restrict_jump and dist > max_jump:
                continue

            bx = int(stats[idx, cv2.CC_STAT_LEFT])
            by = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            comp_mask = labels == idx
            mean_fg = float(np.mean(fg_score[comp_mask]))
            if mean_fg < 0.55:
                continue

            cand_patch = cv2.resize(gray_roi[by:by + bh, bx:bx + bw], (32, 32), interpolation=cv2.INTER_AREA)
            ncc = _normalized_ncc(cand_patch, self._template_gray)
            if ncc < 0.22 and mean_fg < 0.72:
                continue

            area_ratio = min(area / max(1.0, self._expected_area), self._expected_area / max(1.0, area))
            prox = 1.0 / (1.0 + dist / max(24.0, float(np.max(self._box_size))))
            rank = mean_fg * (0.45 + 0.55 * area_ratio) * (0.65 + 0.35 * max(0.0, ncc)) * (prox if restrict_jump else 1.0)
            if rank > best_rank:
                best_rank = rank
                best_tuple = (comp_mask, cx, cy, mean_fg)

        if best_tuple is None:
            return None

        comp_mask, cx, cy, mean_fg = best_tuple
        full_work_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        full_work_mask[ry0:ry1, rx0:rx1][comp_mask] = 255
        return full_work_mask, cx, cy, mean_fg

    def step(
        self,
        frame: np.ndarray,
        timestamp_ms: float,
        grounding: Optional[GroundingResult] = None,
    ) -> dict[str, Any]:
        """Process one frame and return status + mask-derived spatial geometry."""
        orig_h, orig_w = frame.shape[:2]
        if grounding is not None:
            self.update_from_grounding(frame, grounding)

        dt_ms = (
            max(1.0, float(timestamp_ms) - self._last_ts_ms)
            if self._last_ts_ms is not None
            else 33.3
        )
        self._last_ts_ms = float(timestamp_ms)

        if not self._has_model:
            self._status = "REACQUIRING"
            return self._empty_result((orig_h, orig_w))

        work, scale = self._to_work(frame)
        wh, ww = work.shape[:2]
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2Lab).astype(np.float32)
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

        # Predicted center in working coordinates
        pred_delta = np.clip(self._velocity * min(dt_ms, 100.0), -0.6 * self._box_size, 0.6 * self._box_size)
        pred_center = self._last_centroid + pred_delta
        pred_cx = float(np.clip(pred_center[0], 0.0, ww - 1.0))
        pred_cy = float(np.clip(pred_center[1], 0.0, wh - 1.0))

        bw, bh = float(self._box_size[0]), float(self._box_size[1])
        half_w = max(42.0, bw * 1.25)
        half_h = max(42.0, bh * 1.25)
        rx0 = max(0, int(pred_cx - half_w))
        ry0 = max(0, int(pred_cy - half_h))
        rx1 = min(ww, int(pred_cx + half_w))
        ry1 = min(wh, int(pred_cy + half_h))

        match = self._search_roi(hsv, lab, gray, rx0, ry0, rx1, ry1, pred_cx, pred_cy, restrict_jump=True)

        # If previously lost/reacquiring and local window missed, scan full working frame for clean re-entry
        if match is None and self._status in ("REACQUIRING", "LOST"):
            match = self._search_roi(hsv, lab, gray, 0, 0, ww, wh, pred_cx, pred_cy, restrict_jump=False)

        if match is None:
            self._miss_count += 1
            self._velocity *= 0.4
            if self._miss_count >= self.miss_patience:
                self._status = "LOST"
            else:
                self._status = "REACQUIRING"
            self._prev_centroid_orig = None
            return self._empty_result((orig_h, orig_w))

        work_mask, cx_w, cy_w, _ = match
        if self._miss_count > 0:
            self._velocity[:] = 0.0
        else:
            inst_vel = np.array([cx_w - self._last_centroid[0], cy_w - self._last_centroid[1]], dtype=np.float32) / dt_ms
            self._velocity = 0.6 * self._velocity + 0.4 * inst_vel

        self._last_centroid = np.array([cx_w, cy_w], dtype=np.float32)
        self._miss_count = 0
        self._status = "TRACKING"

        if scale < 1.0:
            orig_mask = cv2.resize(work_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        else:
            orig_mask = work_mask

        geom = extract_mask_geometry(orig_mask, (orig_h, orig_w), clean=False)
        if not geom["present"]:
            self._miss_count += 1
            self._status = "LOST" if self._miss_count >= self.miss_patience else "REACQUIRING"
            self._prev_centroid_orig = None
            return self._empty_result((orig_h, orig_w))

        wbx, wby, wbw, wbh = cv2.boundingRect(work_mask)
        self._box_size = 0.85 * self._box_size + 0.15 * np.array([float(wbw), float(wbh)], dtype=np.float32)
        self._expected_area = 0.90 * self._expected_area + 0.10 * float(np.count_nonzero(work_mask))

        # High-confidence slow template refresh (prevents learning background/occlusion)
        if wbw >= 8 and wbh >= 8:
            fresh_patch = cv2.resize(gray[wby:wby + wbh, wbx:wbx + wbw], (32, 32), interpolation=cv2.INTER_AREA)
            if _normalized_ncc(fresh_patch, self._template_gray) > 0.70:
                self._template_gray = cv2.addWeighted(self._template_gray, 0.92, fresh_patch, 0.08, 0)

        c_orig = np.array(geom["centroid_px"], dtype=np.float32)
        if self._prev_centroid_orig is not None:
            disp = c_orig - self._prev_centroid_orig
            disp_px = [round(float(disp[0]), 2), round(float(disp[1]), 2)]
            dt_s = dt_ms / 1000.0
            vel_px_s = [round(float(disp[0]) / dt_s, 2), round(float(disp[1]) / dt_s, 2)]
        else:
            disp_px = [0.0, 0.0]
            vel_px_s = [0.0, 0.0]
        self._prev_centroid_orig = c_orig

        geom["status"] = self._status
        geom["displacement_px"] = disp_px
        geom["velocity_px_s"] = vel_px_s
        return geom

    def _empty_result(self, frame_shape: tuple[int, int]) -> dict[str, Any]:
        h, w = frame_shape
        return {
            "present": False,
            "status": self._status,
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": [0, 0, 0, 0],
            "orientation_deg": None,
            "obb_points": [],
            "displacement_px": [0.0, 0.0],
            "velocity_px_s": [0.0, 0.0],
            "mask": np.zeros((h, w), dtype=np.uint8),
        }


class VisionPipeline:
    """End-to-end non-blocking prompt-driven segmentation and localization pipeline."""

    def __init__(
        self,
        mode: str = "auto",
        mock_json_path: Optional[str] = None,
        keyframe_interval_ms: float = 2000.0,
        reacquire_cooldown_ms: float = 450.0,
        work_width: int = 640,
        sync_first_frame: bool = False,
    ) -> None:
        self.grounder = VisionGrounder(mode=mode, mock_json_path=mock_json_path)
        self.worker = AsyncGrounderWorker(self.grounder)
        self.tracker = FastSegmenterTracker(work_width=work_width)
        self.keyframe_interval_ms = keyframe_interval_ms
        self.reacquire_cooldown_ms = reacquire_cooldown_ms
        self.sync_first_frame = sync_first_frame

        self._frame_idx = 0
        self._last_submit_ms: Optional[float] = None
        self._last_description: Optional[str] = None
        self._last_grounding_source: str = self.grounder.active_mode

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: float,
        description: str,
    ) -> dict[str, Any]:
        """Core frame-processing API shared by video files and live frame streams."""
        t0 = time.perf_counter()
        ts = float(timestamp_ms)

        if self._last_description is not None and description != self._last_description:
            self._last_submit_ms = None
        self._last_description = description

        new_grounding: Optional[GroundingResult] = None
        if self._frame_idx == 0 and self.sync_first_frame:
            new_grounding = self.grounder.ground(frame, ts, description)
            self._last_submit_ms = ts
            vlm_age_ms: Optional[float] = 0.0
        else:
            new_grounding, vlm_age_ms = self.worker.poll_latest(ts)

        if new_grounding is not None:
            self._last_grounding_source = new_grounding.source

        step_out = self.tracker.step(frame, ts, grounding=new_grounding)
        status = step_out["status"]

        # Schedule asynchronous background grounding without blocking frame processing
        should_submit = False
        if not self.worker.is_busy:
            if self._last_submit_ms is None:
                should_submit = True
            elif status in ("LOST", "REACQUIRING") and (ts - self._last_submit_ms) >= self.reacquire_cooldown_ms:
                should_submit = True
            elif (ts - self._last_submit_ms) >= self.keyframe_interval_ms:
                should_submit = True

        if should_submit and not (self._frame_idx == 0 and self.sync_first_frame):
            self.worker.submit(frame, ts, description)
            self._last_submit_ms = ts

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        fps_instant = round(1.0 / elapsed_s, 2)

        record = {
            "frame_idx": self._frame_idx,
            "timestamp_ms": round(ts, 2),
            "status": status,
            "centroid_px": step_out["centroid_px"],
            "centroid_norm": step_out["centroid_norm"],
            "bbox": step_out["bbox"],
            "orientation_deg": step_out["orientation_deg"],
            "area_px": step_out["area_px"],
            "area_pct": step_out["area_pct"],
            "displacement_px": step_out["displacement_px"],
            "velocity_px_s": step_out["velocity_px_s"],
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_age_ms,
            "grounder_source": self._last_grounding_source,
            "_mask": step_out["mask"],
            "_obb_points": step_out["obb_points"],
        }
        self._frame_idx += 1
        return record

    def close(self) -> None:
        self.worker.close()
