"""Pluggable asynchronous plain-English VLM/LLM grounder for Level 3."""

from __future__ import annotations

import base64
import json
import os
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import requests


GROUNDING_SYSTEM_PROMPT = (
    "You are a precise visual grounding engine for robotics localization. "
    "Given an image and a plain-English object description, locate the SINGLE best matching object. "
    "Respond ONLY with valid JSON matching this schema:\n"
    "{\n"
    '  "present": true | false,\n'
    '  "confidence": 0.0..1.0,\n'
    '  "bbox_norm": [x, y, w, h],\n'
    '  "target_point_norm": [cx, cy],\n'
    '  "color_hint": "short color word or empty string",\n'
    '  "label": "short matched object phrase"\n'
    "}\n"
    "Rules:\n"
    "- Coordinates are normalized to [0, 1] relative to image width and height, with (x, y) as top-left.\n"
    "- If the described object is absent or fully occluded, return present=false, confidence=0.0, "
    "bbox_norm=[0,0,0,0], target_point_norm=[0,0].\n"
    "- Output raw JSON only, no prose or markdown."
)


@dataclass
class GroundingResult:
    """Structured semantic grounding response."""

    present: bool
    confidence: float
    bbox_norm: list[float]
    target_point_norm: list[float]
    color_hint: str = ""
    label: str = ""
    source: str = "mock-local"
    timestamp_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_dotenv_if_present(search_paths: Optional[list[Path]] = None) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    if search_paths is None:
        here = Path(__file__).resolve().parent
        search_paths = [here / ".env", here.parent.parent / ".env"]

    for env_path in search_paths:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def _extract_json_block(text: str) -> dict[str, Any]:
    """Parse JSON from raw VLM output, stripping optional markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        brace_match = re.search(r"\{[\s\S]*\}", cleaned)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def _clamp_norm_box(box: Any) -> list[float]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return [0.0, 0.0, 0.0, 0.0]
    x, y, w, h = [float(v) for v in box]
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    w = max(0.0, min(1.0 - x, w))
    h = max(0.0, min(1.0 - y, h))
    return [round(x, 5), round(y, 5), round(w, 5), round(h, 5)]


def _parse_grounding_payload(
    payload: dict[str, Any], source: str, timestamp_ms: float
) -> GroundingResult:
    present = bool(payload.get("present", False))
    confidence = max(0.0, min(1.0, float(payload.get("confidence", 0.0))))
    bbox = _clamp_norm_box(payload.get("bbox_norm", [0, 0, 0, 0]))
    if bbox[2] <= 0.005 or bbox[3] <= 0.005:
        present = False
        bbox = [0.0, 0.0, 0.0, 0.0]

    pt_raw = payload.get("target_point_norm")
    if isinstance(pt_raw, (list, tuple)) and len(pt_raw) == 2 and present:
        pt = [max(0.0, min(1.0, float(pt_raw[0]))), max(0.0, min(1.0, float(pt_raw[1])))]
    elif present:
        pt = [round(bbox[0] + bbox[2] * 0.5, 5), round(bbox[1] + bbox[3] * 0.5, 5)]
    else:
        pt = [0.0, 0.0]

    return GroundingResult(
        present=present,
        confidence=confidence if present else 0.0,
        bbox_norm=bbox,
        target_point_norm=pt,
        color_hint=str(payload.get("color_hint", "")),
        label=str(payload.get("label", "")),
        source=source,
        timestamp_ms=timestamp_ms,
    )


def _encode_jpeg_b64(frame: np.ndarray, max_dim: int = 512, quality: int = 80) -> str:
    h, w = frame.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    resized = (
        cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else frame
    )
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame for VLM grounding.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _extract_color_hint(description: str) -> str:
    tokens = set(re.findall(r"[a-z]+", description.lower()))
    for color in (
        "red",
        "crimson",
        "maroon",
        "blue",
        "navy",
        "green",
        "yellow",
        "gold",
        "orange",
        "purple",
        "violet",
        "pink",
        "cyan",
        "teal",
        "silver",
        "gray",
        "grey",
        "white",
        "black",
        "dark",
    ):
        if color in tokens:
            return color
    return ""


def _color_mask_hsv(hsv: np.ndarray, color_hint: str) -> np.ndarray:
    """Compute a binary candidate mask in HSV for common English color terms."""
    if color_hint in ("red", "crimson", "maroon"):
        m1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([165, 70, 50]), np.array([180, 255, 255]))
        return cv2.bitwise_or(m1, m2)
    if color_hint in ("orange",):
        return cv2.inRange(hsv, np.array([10, 80, 60]), np.array([24, 255, 255]))
    if color_hint in ("yellow", "gold"):
        return cv2.inRange(hsv, np.array([22, 70, 60]), np.array([38, 255, 255]))
    if color_hint in ("green",):
        return cv2.inRange(hsv, np.array([38, 55, 45]), np.array([88, 255, 255]))
    if color_hint in ("cyan", "teal"):
        return cv2.inRange(hsv, np.array([82, 55, 45]), np.array([104, 255, 255]))
    if color_hint in ("blue", "navy"):
        return cv2.inRange(hsv, np.array([98, 60, 45]), np.array([135, 255, 255]))
    if color_hint in ("purple", "violet", "pink"):
        return cv2.inRange(hsv, np.array([130, 50, 45]), np.array([168, 255, 255]))
    if color_hint in ("white",):
        return cv2.inRange(hsv, np.array([0, 0, 190]), np.array([180, 45, 255]))
    if color_hint in ("silver", "gray", "grey"):
        return cv2.inRange(hsv, np.array([0, 0, 85]), np.array([180, 50, 210]))
    if color_hint in ("black", "dark"):
        return cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 80, 70]))
    return np.zeros(hsv.shape[:2], dtype=np.uint8)


def _spatial_score(cx_norm: float, cy_norm: float, description: str) -> float:
    tokens = set(re.findall(r"[a-z]+", description.lower()))
    score = 1.0
    if "left" in tokens:
        score *= max(0.15, 1.35 - cx_norm)
    elif "right" in tokens:
        score *= max(0.15, 0.35 + cx_norm)
    if "top" in tokens or "upper" in tokens:
        score *= max(0.15, 1.35 - cy_norm)
    elif "bottom" in tokens or "lower" in tokens:
        score *= max(0.15, 0.35 + cy_norm)
    if "center" in tokens or "middle" in tokens:
        dist = ((cx_norm - 0.5) ** 2 + (cy_norm - 0.5) ** 2) ** 0.5
        score *= max(0.2, 1.2 - dist)
    return score


class VisionGrounder:
    """Supports OpenAI-compatible VLM, Gemini REST, pasted JSON, and local offline mock grounding."""

    def __init__(
        self,
        mode: str = "auto",
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        api_format: Optional[str] = None,
        mock_json_path: Optional[str] = None,
        timeout_s: float = 15.0,
    ) -> None:
        load_dotenv_if_present()
        self.api_url = (api_url or os.environ.get("VISION_API_URL", "")).strip()
        self.api_key = (api_key or os.environ.get("VISION_API_KEY", "")).strip()
        self.model = (model or os.environ.get("VISION_MODEL", "")).strip()
        self.api_format = (api_format or os.environ.get("VISION_API_FORMAT", "auto")).strip().lower()
        self.timeout_s = timeout_s
        self.mock_json_data = self._load_mock_json(mock_json_path)

        requested_mode = mode.lower()
        if requested_mode not in ("auto", "live", "mock"):
            raise ValueError(f"Unsupported grounder mode: {mode}")
        if requested_mode == "auto":
            self.active_mode = "live" if (self.api_key and self.api_url) else "mock"
        elif requested_mode == "live":
            if not self.api_key or not self.api_url:
                raise ValueError(
                    "Live mode requires VISION_API_URL and VISION_API_KEY environment variables."
                )
            self.active_mode = "live"
        else:
            self.active_mode = "mock"

    @staticmethod
    def _load_mock_json(mock_json_path: Optional[str]) -> Optional[Any]:
        if not mock_json_path:
            return None
        path = Path(mock_json_path)
        if not path.is_file():
            raise FileNotFoundError(f"Mock grounding JSON not found: {mock_json_path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _detect_api_format(self) -> str:
        if self.api_format in ("openai", "gemini"):
            return self.api_format
        url_l = self.api_url.lower()
        model_l = self.model.lower()
        if "generativelanguage.googleapis.com" in url_l or ":generatecontent" in url_l or "gemini" in model_l:
            return "gemini"
        return "openai"

    def ground(self, frame: np.ndarray, timestamp_ms: float, description: str) -> GroundingResult:
        """Synchronously ground a frame (called from background thread or offline tests)."""
        if self.active_mode == "mock":
            return self._ground_mock(frame, timestamp_ms, description)
        try:
            fmt = self._detect_api_format()
            if fmt == "gemini":
                return self._ground_gemini(frame, timestamp_ms, description)
            return self._ground_openai(frame, timestamp_ms, description)
        except Exception as exc:
            return GroundingResult(
                present=False,
                confidence=0.0,
                bbox_norm=[0.0, 0.0, 0.0, 0.0],
                target_point_norm=[0.0, 0.0],
                source=f"live-error",
                timestamp_ms=timestamp_ms,
                error=str(exc),
            )

    def _ground_openai(self, frame: np.ndarray, timestamp_ms: float, description: str) -> GroundingResult:
        b64 = _encode_jpeg_b64(frame)
        model_name = self.model or "gpt-4o-mini"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f'Find object: "{description}"'},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
                        },
                    ],
                },
            ],
        }
        resp = requests.post(self.api_url, headers=headers, json=body, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        payload = _extract_json_block(content)
        return _parse_grounding_payload(payload, source="openai", timestamp_ms=timestamp_ms)

    def _ground_gemini(self, frame: np.ndarray, timestamp_ms: float, description: str) -> GroundingResult:
        b64 = _encode_jpeg_b64(frame)
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        body = {
            "systemInstruction": {"parts": [{"text": GROUNDING_SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": f'Find object: "{description}"'},
                        {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 256,
                "responseMimeType": "application/json",
            },
        }
        resp = requests.post(self.api_url, headers=headers, json=body, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts)
        payload = _extract_json_block(text)
        return _parse_grounding_payload(payload, source="gemini", timestamp_ms=timestamp_ms)

    def _ground_mock(self, frame: np.ndarray, timestamp_ms: float, description: str) -> GroundingResult:
        """Offline grounding using pasted mock JSON or prompt-aware HSV/salience analysis."""
        if self.mock_json_data is not None:
            if isinstance(self.mock_json_data, list) and self.mock_json_data:
                chosen = self.mock_json_data[0]
                for entry in self.mock_json_data:
                    if float(entry.get("timestamp_ms", 0.0)) <= timestamp_ms:
                        chosen = entry
                return _parse_grounding_payload(chosen, source="mock-json", timestamp_ms=timestamp_ms)
            if isinstance(self.mock_json_data, dict):
                return _parse_grounding_payload(
                    self.mock_json_data, source="mock-json", timestamp_ms=timestamp_ms
                )

        h, w = frame.shape[:2]
        frame_area = float(h * w)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        color_hint = _extract_color_hint(description)

        if color_hint:
            cand_mask = _color_mask_hsv(hsv, color_hint)
        else:
            # Generic salience fallback: pixels significantly different from border median color
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab).astype(np.float32)
            border = np.concatenate(
                [lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]], axis=0
            )
            bg_med = np.median(border, axis=0)
            dist = np.linalg.norm(lab - bg_med, axis=2)
            cand_mask = ((dist > 24.0) & (hsv[:, :, 1] > 35)).astype(np.uint8) * 255
            if np.count_nonzero(cand_mask) < frame_area * 0.002:
                cand_mask = (dist > 28.0).astype(np.uint8) * 255

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_OPEN, k_open)
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_CLOSE, k_close)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
        min_area = max(60.0, frame_area * 0.0015)
        max_area = frame_area * 0.55

        best_score = -1.0
        best_bbox = None
        best_pt = None
        for idx in range(1, num_labels):
            area = float(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            bx = int(stats[idx, cv2.CC_STAT_LEFT])
            by = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            cx_n = float(centroids[idx][0]) / w
            cy_n = float(centroids[idx][1]) / h
            fill_ratio = area / max(1.0, float(bw * bh))
            score = (area ** 0.5) * fill_ratio * _spatial_score(cx_n, cy_n, description)
            if score > best_score:
                best_score = score
                best_bbox = [
                    round(bx / w, 5),
                    round(by / h, 5),
                    round(bw / w, 5),
                    round(bh / h, 5),
                ]
                best_pt = [round(cx_n, 5), round(cy_n, 5)]

        if best_bbox is None:
            return GroundingResult(
                present=False,
                confidence=0.0,
                bbox_norm=[0.0, 0.0, 0.0, 0.0],
                target_point_norm=[0.0, 0.0],
                color_hint=color_hint,
                label="",
                source="mock-local",
                timestamp_ms=timestamp_ms,
            )

        return GroundingResult(
            present=True,
            confidence=0.92,
            bbox_norm=best_bbox,
            target_point_norm=best_pt,
            color_hint=color_hint,
            label=description,
            source="mock-local",
            timestamp_ms=timestamp_ms,
        )


class AsyncGrounderWorker:
    """Non-blocking background worker that keeps VLM/LLM latency off the frame loop."""

    def __init__(self, grounder: VisionGrounder) -> None:
        self.grounder = grounder
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._pending: Optional[tuple[np.ndarray, float, str]] = None
        self._in_flight = False
        self._latest_result: Optional[GroundingResult] = None
        self._has_unread_result = False
        self._last_sync_ts_ms: Optional[float] = None
        self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="vlm-grounder")
        self._thread.start()

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._in_flight or self._pending is not None

    def submit(self, frame: np.ndarray, timestamp_ms: float, description: str) -> bool:
        """Schedule latest frame for background grounding without blocking."""
        frame_copy = frame.copy()
        with self._lock:
            self._pending = (frame_copy, float(timestamp_ms), description)
        self._wake.set()
        return True

    def poll_latest(self, current_timestamp_ms: float) -> tuple[Optional[GroundingResult], Optional[float]]:
        """Return (new_result_if_unread, vlm_sync_age_ms) without blocking."""
        with self._lock:
            result = self._latest_result if self._has_unread_result else None
            self._has_unread_result = False
            age_ms = (
                round(max(0.0, float(current_timestamp_ms) - self._last_sync_ts_ms), 2)
                if self._last_sync_ts_ms is not None
                else None
            )
            return result, age_ms

    def _worker_loop(self) -> None:
        while True:
            self._wake.wait(timeout=0.05)
            with self._lock:
                if self._stop:
                    return
                item = self._pending
                self._pending = None
                self._wake.clear()
                if item is None:
                    continue
                self._in_flight = True

            frame_copy, ts_ms, description = item
            result = self.grounder.ground(frame_copy, ts_ms, description)
            with self._lock:
                self._in_flight = False
                if result.error is None:
                    self._latest_result = result
                    self._has_unread_result = True
                    self._last_sync_ts_ms = ts_ms

    def close(self) -> None:
        with self._lock:
            self._stop = True
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
