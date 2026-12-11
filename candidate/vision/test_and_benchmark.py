"""Automated verification suite and CPU FPS benchmark for Level 3 vision pipeline."""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

# Allow running both as `py -m candidate.vision.test_and_benchmark` and `py candidate/vision/test_and_benchmark.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from candidate.vision.runner import iter_live_frames, iter_video_frames, run_frame_stream
from candidate.vision.segmenter_tracker import VisionPipeline, extract_mask_geometry


def _draw_rotated_rect(shape: tuple[int, int], center: tuple[float, float], size: tuple[float, float], angle_deg: float) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    rect = ((center[0], center[1]), (size[0], size[1]), angle_deg)
    box = cv2.boxPoints(rect)
    cv2.fillPoly(mask, [np.int32(np.round(box))], 255)
    return mask


def test_mask_geometry() -> dict:
    """Verify morphological mask cleaning and exact geometry against synthetic rotated shapes."""
    shape = (480, 640)
    rng = np.random.default_rng(42)
    cases = [
        ((210.0, 175.0), (120.0, 44.0), 34.0),
        ((380.0, 260.0), (140.0, 50.0), -27.5),
        ((320.0, 240.0), (100.0, 38.0), 0.0),
    ]
    results = []
    for (cx_gt, cy_gt), (rw, rh), ang_gt in cases:
        clean_gt = _draw_rotated_rect(shape, (cx_gt, cy_gt), (rw, rh), ang_gt)
        area_gt = int(np.count_nonzero(clean_gt))

        # Inject isolated speckle noise and a tiny 2x2 pinhole to verify morphological cleaning
        noisy = clean_gt.copy()
        for _ in range(30):
            nx = int(rng.integers(10, 630))
            ny = int(rng.integers(10, 470))
            noisy[ny, nx] = 255
        noisy[int(cy_gt) - 1:int(cy_gt) + 1, int(cx_gt) - 1:int(cx_gt) + 1] = 0

        geom = extract_mask_geometry(noisy, shape, clean=True)
        assert geom["present"], "Mask geometry unexpectedly empty"
        cx_est, cy_est = geom["centroid_px"]
        centroid_err = math.hypot(cx_est - cx_gt, cy_est - cy_gt)
        area_rel_err = abs(geom["area_px"] - area_gt) / float(area_gt)

        # Compare principal axis modulo 180 degrees
        diff_deg = abs(geom["orientation_deg"] - ang_gt) % 180.0
        angle_err = min(diff_deg, 180.0 - diff_deg)

        assert centroid_err < 1.5, f"Centroid error too high: {centroid_err:.2f} px"
        assert area_rel_err < 0.02, f"Area relative error too high: {area_rel_err:.4f}"
        assert angle_err < 1.5, f"Orientation error too high: {angle_err:.2f} deg (got {geom['orientation_deg']} vs {ang_gt})"

        results.append(
            {
                "gt_angle_deg": ang_gt,
                "est_angle_deg": geom["orientation_deg"],
                "angle_err_deg": round(angle_err, 3),
                "centroid_err_px": round(centroid_err, 3),
                "area_rel_err_pct": round(area_rel_err * 100.0, 3),
            }
        )
    return {"passed": True, "cases": results}


def _make_workbench_bg(h: int = 480, w: int = 640) -> np.ndarray:
    y_grad = np.linspace(195, 225, h, dtype=np.float32)[:, None]
    x_grad = np.linspace(-10, 10, w, dtype=np.float32)[None, :]
    base = np.clip(y_grad + x_grad, 0, 255).astype(np.uint8)
    bg = cv2.merge([base, np.clip(base - 4, 0, 255).astype(np.uint8), np.clip(base - 8, 0, 255).astype(np.uint8)])
    for gx in range(40, w, 80):
        cv2.line(bg, (gx, 0), (gx, h), (185, 185, 185), 1)
    for gy in range(40, h, 80):
        cv2.line(bg, (0, gy), (w, gy), (185, 185, 185), 1)
    # Distractor 1: blue calibration block on right
    cv2.rectangle(bg, (490, 310), (575, 390), (205, 95, 35), -1)
    cv2.rectangle(bg, (490, 310), (575, 390), (140, 60, 20), 2)
    # Distractor 2: green marker on bottom left
    cv2.circle(bg, (95, 405), 24, (55, 165, 65), -1)
    return bg


def generate_sample_clip(video_path: Path, num_frames: int = 120, fps: float = 30.0) -> list[dict]:
    """Create a 640x480 test video with motion, rotation, absence/occlusion, and re-entry."""
    h, w = 480, 640
    bg_base = _make_workbench_bg(h, w)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
    rng = np.random.default_rng(7)
    gt_frames: list[dict] = []

    try:
        for i in range(num_frames):
            frame = bg_base.copy()
            # Deterministic mild camera noise
            noise = rng.integers(-4, 5, size=frame.shape, dtype=np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            # Target ("the red coffee mug") present in 0..44, absent in 45..74, re-enters 75..119
            if i < 45:
                t = i / 44.0
                cx = 115.0 + 170.0 * t
                cy = 200.0 + 45.0 * math.sin(t * math.pi)
                angle = -20.0 + 55.0 * t
                present = True
            elif i < 75:
                cx, cy, angle, present = None, None, None, False
            else:
                t = (i - 75) / 44.0
                cx = 410.0 - 150.0 * t
                cy = 175.0 + 50.0 * math.cos(t * math.pi)
                angle = 35.0 - 45.0 * t
                present = True

            if present:
                rect = ((cx, cy), (78.0, 52.0), angle)
                box = np.int32(np.round(cv2.boxPoints(rect)))
                cv2.fillPoly(frame, [box], (38, 42, 215))  # red coffee mug body
                cv2.polylines(frame, [box], True, (22, 25, 145), 2)
                # Mug handle on one end for realistic asymmetry
                hx = int(round(cx + 38.0 * math.cos(math.radians(angle))))
                hy = int(round(cy + 38.0 * math.sin(math.radians(angle))))
                cv2.circle(frame, (hx, hy), 10, (32, 36, 185), 4)

            writer.write(frame)
            gt_frames.append({"frame_idx": i, "present": present, "cx": cx, "cy": cy})
    finally:
        writer.release()

    return gt_frames


def test_end_to_end_and_live_dir(vision_dir: Path) -> dict:
    """Verify full video pipeline (TRACKING -> LOST/REACQUIRING -> TRACKING) and live dir mode."""
    sample_video = vision_dir / "sample_clip.mp4"
    out_dir = vision_dir / "out"
    gt_frames = generate_sample_clip(sample_video)

    frames, fps = iter_video_frames(str(sample_video))
    summary = run_frame_stream(
        frames=frames,
        prompt="the red coffee mug",
        out_dir=out_dir,
        fps_hint=fps,
        mode="mock",
        write_video=True,
        preview=False,
        sync_first_frame=True,
    )

    tracks_path = out_dir / "tracks.jsonl"
    annotated_path = out_dir / "annotated.mp4"
    assert tracks_path.is_file() and tracks_path.stat().st_size > 0
    assert annotated_path.is_file() and annotated_path.stat().st_size > 0

    rows = [json.loads(line) for line in tracks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == len(gt_frames)

    # Check initial tracking accuracy (frames 2..44)
    init_errors = []
    for r in rows[2:45]:
        assert r["status"] == "TRACKING", f"Expected TRACKING at frame {r['frame_idx']}, got {r['status']}"
        gt = gt_frames[r["frame_idx"]]
        err = math.hypot(r["centroid_px"][0] - gt["cx"], r["centroid_px"][1] - gt["cy"])
        init_errors.append(err)
    assert max(init_errors) < 18.0, f"Initial tracking centroid error too large: {max(init_errors):.2f}"

    # Check absence frames (48..74): must be LOST/REACQUIRING with zero mask hallucination
    for r in rows[48:75]:
        assert r["status"] in ("LOST", "REACQUIRING"), f"Hallucinated active track at absent frame {r['frame_idx']}"
        assert r["area_px"] == 0, f"Hallucinated mask area {r['area_px']} at absent frame {r['frame_idx']}"

    # Confirm LOST actually occurred during absence
    assert any(r["status"] == "LOST" for r in rows[45:75]), "Expected LOST status during absence"

    # Confirm clean re-acquisition after object re-enters (frames 85..119)
    reacq_rows = [r for r in rows[85:120] if r["status"] == "TRACKING"]
    assert len(reacq_rows) >= 25, f"Failed to re-acquire cleanly after object return (only {len(reacq_rows)}/35 frames)"
    reacq_errors = [
        math.hypot(r["centroid_px"][0] - gt_frames[r["frame_idx"]]["cx"], r["centroid_px"][1] - gt_frames[r["frame_idx"]]["cy"])
        for r in reacq_rows
    ]
    assert max(reacq_errors) < 20.0, f"Re-acquired centroid error too high: {max(reacq_errors):.2f}"

    # Also test --live frame_dir stream mode with 10 sample frames
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cap = cv2.VideoCapture(str(sample_video))
        for i in range(10):
            ok, fr = cap.read()
            if ok:
                cv2.imwrite(str(tmp_path / f"frame_{i:04d}.png"), fr)
        cap.release()

        live_frames, live_fps = iter_live_frames(str(tmp_path), poll_dir_timeout_s=0.15, max_frames=10)
        live_summary = run_frame_stream(
            frames=live_frames,
            prompt="the red coffee mug",
            out_dir=tmp_path / "live_out",
            fps_hint=live_fps,
            mode="mock",
            write_video=False,
            preview=False,
            sync_first_frame=True,
        )
        assert live_summary["frames_processed"] == 10

    return {
        "passed": True,
        "video_summary": summary,
        "max_init_err_px": round(max(init_errors), 2),
        "max_reacq_err_px": round(max(reacq_errors), 2),
        "live_dir_frames": 10,
    }


def benchmark_cpu_fps(num_frames: int = 240) -> dict:
    """Measure sustained CPU sampling rate and p95 latency of process_frame at 640x480."""
    bg_base = _make_workbench_bg(480, 640)
    frames = []
    for i in range(num_frames):
        fr = bg_base.copy()
        cx = 130.0 + (i * 1.5) % 340.0
        cy = 200.0 + 40.0 * math.sin(i * 0.08)
        rect = ((cx, cy), (76.0, 50.0), (i * 2.0) % 180.0 - 90.0)
        box = np.int32(np.round(cv2.boxPoints(rect)))
        cv2.fillPoly(fr, [box], (38, 42, 215))
        frames.append((fr, i * 33.333))

    pipeline = VisionPipeline(mode="mock", sync_first_frame=False)
    latencies_ms: list[float] = []
    try:
        # Warm-up 10 frames so async worker initializes
        for i in range(10):
            pipeline.process_frame(frames[i][0], frames[i][1], "the red coffee mug")
            time.sleep(0.005)

        for frame, ts_ms in frames:
            t0 = time.perf_counter()
            pipeline.process_frame(frame, ts_ms, "the red coffee mug")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        pipeline.close()

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    avg_fps = 1000.0 / max(1e-6, avg_ms)
    assert avg_fps >= 15.0, f"Sustained CPU FPS below 15 FPS requirement: {avg_fps:.2f}"
    return {
        "passed": True,
        "resolution": "640x480",
        "frames_benchmarked": num_frames,
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "sustained_fps": round(avg_fps, 2),
    }


def main() -> int:
    vision_dir = Path(__file__).resolve().parent
    geom_res = test_mask_geometry()
    e2e_res = test_end_to_end_and_live_dir(vision_dir)
    fps_res = benchmark_cpu_fps(240)

    report = {
        "mask_geometry_unit_test": geom_res,
        "end_to_end_tracking_test": e2e_res,
        "cpu_fps_benchmark": fps_res,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
