"""Unified CLI and streaming runner for Level 3 prompt-driven segmentation & localization."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

import cv2
import numpy as np

from .segmenter_tracker import VisionPipeline


STATUS_COLORS = {
    "TRACKING": (60, 210, 75),      # green (BGR)
    "REACQUIRING": (0, 185, 255),   # amber
    "LOST": (60, 60, 235),          # red
}

SERIALIZED_FIELDS = (
    "frame_idx",
    "timestamp_ms",
    "status",
    "centroid_px",
    "centroid_norm",
    "bbox",
    "orientation_deg",
    "area_px",
    "area_pct",
    "displacement_px",
    "velocity_px_s",
    "fps_instant",
    "vlm_sync_age_ms",
)


def render_overlay(frame: np.ndarray, result: dict) -> np.ndarray:
    """Draw semi-transparent mask, contour, OBB, centroid crosshair, orientation arrow, and HUD."""
    vis = frame.copy()
    status = result["status"]
    badge_color = STATUS_COLORS.get(status, (200, 200, 200))
    mask = result.get("_mask")

    if mask is not None and result["area_px"] > 0:
        overlay = vis.copy()
        fg_idx = mask > 0
        overlay[fg_idx] = (
            0.45 * overlay[fg_idx].astype(np.float32) + 0.55 * np.array([40, 220, 120], dtype=np.float32)
        ).astype(np.uint8)
        vis = overlay

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(vis, contours, -1, (0, 255, 160), 2)

        obb = result.get("_obb_points") or []
        if len(obb) == 4:
            pts = np.array(obb, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, (255, 210, 40), 1, cv2.LINE_AA)

        bx, by, bw, bh = result["bbox"]
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 255, 255), 1)

        if result["centroid_px"] is not None:
            cx, cy = [int(round(v)) for v in result["centroid_px"]]
            cv2.line(vis, (cx - 10, cy), (cx + 10, cy), (0, 255, 255), 2)
            cv2.line(vis, (cx, cy - 10), (cx, cy + 10), (0, 255, 255), 2)
            cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)

            if result["orientation_deg"] is not None:
                rad = math.radians(float(result["orientation_deg"]))
                arrow_len = max(28, int(0.45 * max(bw, bh)))
                ex = int(round(cx + arrow_len * math.cos(rad)))
                ey = int(round(cy + arrow_len * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 165, 255), 2, tipLength=0.25)

    # Top HUD bar
    cv2.rectangle(vis, (8, 8), (355, 78), (20, 22, 26), -1)
    cv2.rectangle(vis, (8, 8), (355, 78), badge_color, 1)
    cv2.putText(vis, f"STATUS: {status}", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, badge_color, 2, cv2.LINE_AA)

    age_str = f"{result['vlm_sync_age_ms']:.0f}ms" if result["vlm_sync_age_ms"] is not None else "pending"
    cv2.putText(
        vis,
        f"FPS: {result['fps_instant']:.1f}  |  VLM sync: {age_str}",
        (18, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    angle_str = f"{result['orientation_deg']:.1f}deg" if result["orientation_deg"] is not None else "n/a"
    cv2.putText(
        vis,
        f"Area: {result['area_px']}px ({result['area_pct']:.2f}%) | Angle: {angle_str}",
        (18, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (200, 210, 220),
        1,
        cv2.LINE_AA,
    )
    return vis


def iter_video_frames(video_path: str) -> tuple[Iterator[tuple[np.ndarray, float]], float]:
    """Yield (frame, timestamp_ms) from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0

    def _gen() -> Iterator[tuple[np.ndarray, float]]:
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                ts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                if ts_ms <= 0.0 and idx > 0:
                    ts_ms = idx * (1000.0 / fps)
                yield frame, ts_ms
                idx += 1
        finally:
            cap.release()

    return _gen(), fps


def iter_live_frames(
    source: str,
    poll_dir_timeout_s: float = 1.5,
    max_frames: Optional[int] = None,
) -> tuple[Iterator[tuple[np.ndarray, float]], float]:
    """Yield (frame, timestamp_ms) from camera index, directory of images, or stream URL."""
    dir_path = Path(source)
    if dir_path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

        def _dir_gen() -> Iterator[tuple[np.ndarray, float]]:
            seen: set[str] = set()
            t_start = time.perf_counter()
            idle_since = time.perf_counter()
            idx = 0
            while True:
                files = sorted(p for p in dir_path.iterdir() if p.suffix.lower() in exts)
                progressed = False
                for img_path in files:
                    if img_path.name in seen:
                        continue
                    frame = cv2.imread(str(img_path))
                    if frame is None:
                        continue
                    seen.add(img_path.name)
                    progressed = True
                    idle_since = time.perf_counter()
                    yield frame, (time.perf_counter() - t_start) * 1000.0
                    idx += 1
                    if max_frames is not None and idx >= max_frames:
                        return
                if not progressed:
                    if (time.perf_counter() - idle_since) >= poll_dir_timeout_s:
                        return
                    time.sleep(0.02)

        return _dir_gen(), 30.0

    cam_or_url: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cam_or_url)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open live source: {source}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0

    def _stream_gen() -> Iterator[tuple[np.ndarray, float]]:
        t0 = time.perf_counter()
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                yield frame, (time.perf_counter() - t0) * 1000.0
                idx += 1
                if max_frames is not None and idx >= max_frames:
                    break
        finally:
            cap.release()

    return _stream_gen(), fps


def run_frame_stream(
    frames: Iterable[tuple[np.ndarray, float]],
    prompt: str,
    out_dir: Path,
    fps_hint: float = 30.0,
    mode: str = "auto",
    mock_json_path: Optional[str] = None,
    write_video: bool = True,
    preview: bool = False,
    sync_first_frame: bool = False,
    on_result: Optional[Callable[[dict], None]] = None,
) -> dict:
    """Process any frame stream through VisionPipeline.process_frame and save outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    video_out_path = out_dir / "annotated.mp4"

    pipeline = VisionPipeline(
        mode=mode,
        mock_json_path=mock_json_path,
        sync_first_frame=sync_first_frame,
    )
    writer: Optional[cv2.VideoWriter] = None
    frame_times_ms: list[float] = []
    status_counts: dict[str, int] = {}
    total_frames = 0

    try:
        with tracks_path.open("w", encoding="utf-8") as jsonl_f:
            for frame, ts_ms in frames:
                t0 = time.perf_counter()
                res = pipeline.process_frame(frame, ts_ms, prompt)
                proc_ms = (time.perf_counter() - t0) * 1000.0
                frame_times_ms.append(proc_ms)
                total_frames += 1
                status_counts[res["status"]] = status_counts.get(res["status"], 0) + 1

                row = {k: res[k] for k in SERIALIZED_FIELDS}
                jsonl_f.write(json.dumps(row) + "\n")

                if write_video or preview:
                    vis = render_overlay(frame, res)
                    if write_video:
                        if writer is None:
                            h, w = vis.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(video_out_path), fourcc, fps_hint, (w, h))
                        writer.write(vis)
                    if preview:
                        try:
                            cv2.imshow("ATLAS Level 3 Vision", vis)
                            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                                break
                        except cv2.error:
                            preview = False

                if on_result is not None:
                    on_result(row)
    finally:
        pipeline.close()
        if writer is not None:
            writer.release()
        if preview:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    avg_ms = float(np.mean(frame_times_ms)) if frame_times_ms else 0.0
    p95_ms = float(np.percentile(frame_times_ms, 95)) if frame_times_ms else 0.0
    avg_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
    return {
        "frames_processed": total_frames,
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "avg_fps": round(avg_fps, 2),
        "status_counts": status_counts,
        "tracks_path": str(tracks_path),
        "annotated_video_path": str(video_out_path) if write_video else None,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Level 3 Live Prompt-Driven Object Segmentation & Localization Runner"
    )
    parser.add_argument("--prompt", required=True, help="Plain-English target object description")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--video", help="Path to input video file (.mp4, .avi, etc.)")
    src_group.add_argument("--live", help="Webcam index (e.g. 0), frame directory, or stream URL")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "out"),
        help="Output directory for tracks.jsonl and annotated.mp4",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "live", "mock"],
        default="auto",
        help="Grounding mode (auto uses live VLM if VISION_API_KEY is set, else mock)",
    )
    parser.add_argument("--mock-grounding", help="Optional path to pasted/mock VLM JSON response")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for --live")
    parser.add_argument("--preview", action="store_true", help="Show live OpenCV preview window")
    parser.add_argument("--no-video-out", action="store_true", help="Skip writing annotated.mp4")
    args = parser.parse_args(argv)

    if args.video:
        frames, fps = iter_video_frames(args.video)
    else:
        frames, fps = iter_live_frames(args.live, max_frames=args.max_frames)

    summary = run_frame_stream(
        frames=frames,
        prompt=args.prompt,
        out_dir=Path(args.out_dir),
        fps_hint=fps,
        mode=args.mode,
        mock_json_path=args.mock_grounding,
        write_video=not args.no_video_out,
        preview=args.preview,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
