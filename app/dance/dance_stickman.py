# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "imageio>=2.37.0",
#   "imageio-ffmpeg>=0.6.0",
#   "mediapipe>=0.10.33",
#   "numpy>=1.26.0",
#   "opencv-python>=4.13.0.88",
#   "yt-dlp>=2025.12.8",
# ]
# ///

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import mediapipe as mp
import numpy as np
import yt_dlp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


THIS_DIR = Path(__file__).resolve().parent
ASSETS_DIR = THIS_DIR / "assets"
OUTPUT_DIR = THIS_DIR / "output"
CONFIG_DIR = THIS_DIR / "configs"

# Wikimedia Commons 上的短舞步示例，CC BY 3.0，文件很小，适合做默认 demo。
# 页面: https://commons.wikimedia.org/wiki/File:Simple_step_demo.ogv
DEFAULT_VIDEO_URL = "https://upload.wikimedia.org/wikipedia/commons/7/7c/Simple_step_demo.ogv"
DEFAULT_VIDEO_PATH = ASSETS_DIR / "simple_step_demo.ogv"

# MediaPipe Tasks 的轻量人体姿态模型。
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
DEFAULT_MODEL_PATH = ASSETS_DIR / "pose_landmarker_lite.task"
DEFAULT_STICKMAN_CONFIG = CONFIG_DIR / "cute.json"

LANDMARK_INDEX = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}


@dataclass
class Point:
    x: float
    y: float
    z: float
    visibility: float
    world_x: float | None = None
    world_y: float | None = None
    world_z: float | None = None

    @property
    def is_visible(self) -> bool:
        return self.visibility >= 0.35

    def as_json(self) -> dict[str, float | bool]:
        return {
            "x": round(self.x, 6),
            "y": round(self.y, 6),
            "z": round(self.z, 6),
            "visibility": round(self.visibility, 6),
            "visible": self.is_visible,
            "world_x": None if self.world_x is None else round(self.world_x, 6),
            "world_y": None if self.world_y is None else round(self.world_y, 6),
            "world_z": None if self.world_z is None else round(self.world_z, 6),
        }


@dataclass
class StickmanConfig:
    name: str
    points: dict[str, dict]
    connections: list[tuple[str, str]]
    large_points: set[str]
    hidden_points: set[str]
    line_width: int
    point_radius: int
    large_point_radius: int

    @classmethod
    def from_path(cls, config_path: Path) -> "StickmanConfig":
        config = json.loads(config_path.read_text(encoding="utf-8"))
        return cls(
            name=config.get("name", config_path.stem),
            points=config["points"],
            connections=[tuple(item) for item in config["connections"]],
            large_points=set(config.get("large_points", [])),
            hidden_points=set(config.get("hidden_points", [])),
            line_width=int(config.get("line_width", 5)),
            point_radius=int(config.get("point_radius", 7)),
            large_point_radius=int(config.get("large_point_radius", 9)),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect a dancer's coarse pose and render a stickman dance video."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Local video path or URL. Default downloads a small Wikimedia dance-step demo.",
    )
    parser.add_argument("--fps", type=float, default=5.0, help="Output/sample frame rate.")
    parser.add_argument(
        "--start-seconds",
        type=float,
        default=0.0,
        help="Start processing at this time in the source video.",
    )
    parser.add_argument(
        "--end-seconds",
        type=float,
        default=None,
        help="Stop processing at this absolute time in the source video.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Process at most N seconds after --start-seconds. Useful for quick tests.",
    )
    parser.add_argument(
        "--stickman-config",
        type=Path,
        default=DEFAULT_STICKMAN_CONFIG,
        help="Stickman joint config JSON. Built-ins: app/dance/configs/cute.json or detailed.json.",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--stickman-name", default="stickman.mp4")
    parser.add_argument("--overlay-name", default="overlay.mp4")
    parser.add_argument("--side-by-side-name", default="side_by_side.mp4")
    parser.add_argument("--json-name", default="pose_points.json")
    parser.add_argument(
        "--no-carry-forward",
        action="store_true",
        help="If a frame has no pose, leave it blank instead of reusing the previous pose.",
    )
    return parser.parse_args()


def ensure_video(input_arg: str | None) -> Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    if input_arg is None:
        if not DEFAULT_VIDEO_PATH.exists():
            download_video(DEFAULT_VIDEO_URL, DEFAULT_VIDEO_PATH)
        return DEFAULT_VIDEO_PATH

    if input_arg.startswith("ytsearch") or is_youtube_url(input_arg):
        return download_with_ytdlp(input_arg)

    if input_arg.startswith(("http://", "https://")):
        suffix = Path(input_arg.split("?", 1)[0]).suffix or ".mp4"
        downloaded = ASSETS_DIR / f"downloaded_dance{suffix}"
        download_video(input_arg, downloaded)
        return downloaded

    video_path = Path(input_arg).expanduser().resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    return video_path


def is_youtube_url(value: str) -> bool:
    return "youtube.com/" in value or "youtu.be/" in value


def download_with_ytdlp(input_arg: str) -> Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    outtmpl = str(ASSETS_DIR / "%(title).80s-%(id)s.%(ext)s")
    options = {
        "format": "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/best[height<=720]/best",
        "merge_output_format": "mp4",
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": False,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(input_arg, download=True)
        if "entries" in info:
            info = next(entry for entry in info["entries"] if entry)
        downloaded = Path(ydl.prepare_filename(info))
        if downloaded.suffix != ".mp4":
            merged = downloaded.with_suffix(".mp4")
            if merged.exists():
                downloaded = merged
    if not downloaded.exists():
        raise FileNotFoundError(f"yt-dlp finished, but output was not found: {downloaded}")
    return downloaded


def ensure_pose_model() -> Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if not DEFAULT_MODEL_PATH.exists():
        download_video(DEFAULT_MODEL_URL, DEFAULT_MODEL_PATH)
    return DEFAULT_MODEL_PATH


def download_video(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading: {url}")
    print(f"target:      {target}")
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "mujoco-test-dance-stickman/0.1 (pose demo; contact: local)"
        },
    )
    with urllib.request.urlopen(request) as response, target.open("wb") as out_file:
        shutil.copyfileobj(response, out_file)


def landmark_point(
    landmarks: Iterable,
    world_landmarks: Iterable | None,
    index: int,
    width: int,
    height: int,
) -> Point:
    landmark = landmarks[index]
    world_landmark = world_landmarks[index] if world_landmarks else None
    return Point(
        x=float(np.clip(landmark.x, 0.0, 1.0) * width),
        y=float(np.clip(landmark.y, 0.0, 1.0) * height),
        z=float(landmark.z),
        visibility=float(getattr(landmark, "visibility", 1.0)),
        world_x=None if world_landmark is None else float(world_landmark.x),
        world_y=None if world_landmark is None else float(world_landmark.y),
        world_z=None if world_landmark is None else float(world_landmark.z),
    )


def midpoint(left: Point, right: Point) -> Point:
    return Point(
        x=(left.x + right.x) / 2.0,
        y=(left.y + right.y) / 2.0,
        z=(left.z + right.z) / 2.0,
        visibility=min(left.visibility, right.visibility),
        world_x=midpoint_optional(left.world_x, right.world_x),
        world_y=midpoint_optional(left.world_y, right.world_y),
        world_z=midpoint_optional(left.world_z, right.world_z),
    )


def midpoint_optional(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return (left + right) / 2.0


def point_from_definition(
    point_name: str,
    definition: dict,
    landmarks: Iterable,
    world_landmarks: Iterable | None,
    points: dict[str, Point],
    width: int,
    height: int,
) -> Point:
    if "landmark" in definition:
        landmark_name = definition["landmark"]
        if landmark_name not in LANDMARK_INDEX:
            raise KeyError(f"Unknown MediaPipe landmark for {point_name}: {landmark_name}")
        return landmark_point(
            landmarks,
            world_landmarks,
            LANDMARK_INDEX[landmark_name],
            width,
            height,
        )

    if "midpoint" in definition:
        left_name, right_name = definition["midpoint"]
        return midpoint(points[left_name], points[right_name])

    raise ValueError(f"Point {point_name} must define either 'landmark' or 'midpoint'")


def extract_keypoints(
    results,
    config: StickmanConfig,
    width: int,
    height: int,
) -> dict[str, Point] | None:
    if not results.pose_landmarks:
        return None

    # MediaPipe PoseLandmarker 使用 BlazePose 的 33 点索引。配置文件决定保留哪些点。
    landmarks = results.pose_landmarks[0]
    world_landmarks = results.pose_world_landmarks[0] if results.pose_world_landmarks else None
    points = {}
    for point_name, definition in config.points.items():
        points[point_name] = point_from_definition(
            point_name,
            definition,
            landmarks,
            world_landmarks,
            points,
            width,
            height,
        )
    return points


def connection_depth(points: dict[str, Point], start_name: str, end_name: str) -> float:
    return (points[start_name].z + points[end_name].z) / 2.0


def visible_connections(
    points: dict[str, Point],
    config: StickmanConfig,
) -> list[tuple[str, str, float]]:
    connections = []
    for start_name, end_name in config.connections:
        start = points[start_name]
        end = points[end_name]
        if start.is_visible and end.is_visible:
            connections.append((start_name, end_name, connection_depth(points, start_name, end_name)))
    return connections


def depth_color(depth: float, min_depth: float, max_depth: float) -> tuple[int, int, int]:
    if max_depth - min_depth < 1e-6:
        t = 0.5
    else:
        t = float(np.clip((depth - min_depth) / (max_depth - min_depth), 0.0, 1.0))

    # MediaPipe normalized z: smaller means closer to the camera.
    front = np.array([255, 150, 40], dtype=float)   # blue/orange in RGB, drawn last
    back = np.array([255, 220, 40], dtype=float)    # yellow, drawn first
    color = front * (1.0 - t) + back * t
    return tuple(int(channel) for channel in color)


def connection_depth_summary(
    points: dict[str, Point] | None,
    config: StickmanConfig,
) -> list[dict[str, float | str]]:
    if not points:
        return []

    connections = visible_connections(points, config)
    if not connections:
        return []

    depths = [depth for _, _, depth in connections]
    min_depth = min(depths)
    max_depth = max(depths)
    summary = []
    for start_name, end_name, depth in connections:
        if max_depth - min_depth < 1e-6:
            layer = "mid"
        else:
            normalized = (depth - min_depth) / (max_depth - min_depth)
            if normalized <= 0.33:
                layer = "front"
            elif normalized >= 0.66:
                layer = "back"
            else:
                layer = "mid"
        summary.append(
            {
                "start": start_name,
                "end": end_name,
                "mean_z": round(depth, 6),
                "layer": layer,
            }
        )
    return summary


def draw_stickman(
    width: int,
    height: int,
    points: dict[str, Point] | None,
    config: StickmanConfig,
) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    if not points:
        return canvas

    connections = visible_connections(points, config)
    if connections:
        min_depth = min(depth for _, _, depth in connections)
        max_depth = max(depth for _, _, depth in connections)
    else:
        min_depth = max_depth = 0.0

    # Larger z is farther back, so draw back limbs first and front limbs last.
    for start_name, end_name, depth in sorted(connections, key=lambda item: item[2], reverse=True):
        start = points[start_name]
        end = points[end_name]
        cv2.line(
            canvas,
            (round(start.x), round(start.y)),
            (round(end.x), round(end.y)),
            depth_color(depth, min_depth, max_depth),
            config.line_width,
            lineType=cv2.LINE_AA,
        )

    for name, point in points.items():
        if name in config.hidden_points:
            continue
        if point.is_visible:
            radius = config.large_point_radius if name in config.large_points else config.point_radius
            cv2.circle(
                canvas,
                (round(point.x), round(point.y)),
                radius,
                (255, 255, 255),
                -1,
                lineType=cv2.LINE_AA,
            )

    return canvas


def draw_pose_overlay(
    frame_rgb: np.ndarray,
    points: dict[str, Point] | None,
    config: StickmanConfig,
) -> np.ndarray:
    canvas = frame_rgb.copy()

    if not points:
        return canvas

    connections = visible_connections(points, config)
    if connections:
        min_depth = min(depth for _, _, depth in connections)
        max_depth = max(depth for _, _, depth in connections)
    else:
        min_depth = max_depth = 0.0

    # Larger z is farther back, so draw yellow/back first and blue/front last.
    for start_name, end_name, depth in sorted(connections, key=lambda item: item[2], reverse=True):
        start = points[start_name]
        end = points[end_name]
        cv2.line(
            canvas,
            (round(start.x), round(start.y)),
            (round(end.x), round(end.y)),
            depth_color(depth, min_depth, max_depth),
            config.line_width,
            lineType=cv2.LINE_AA,
        )

    for name, point in points.items():
        if name in config.hidden_points:
            continue
        if point.is_visible:
            radius = config.large_point_radius if name in config.large_points else config.point_radius
            cv2.circle(
                canvas,
                (round(point.x), round(point.y)),
                radius,
                (40, 255, 140),
                -1,
                lineType=cv2.LINE_AA,
            )

    return canvas


def points_to_json(
    points: dict[str, Point] | None,
    config: StickmanConfig,
) -> dict[str, dict] | None:
    if points is None:
        return None
    return {
        name: point.as_json()
        for name, point in points.items()
        if name not in config.hidden_points
    }


def process_video(
    video_path: Path,
    output_dir: Path,
    output_fps: float,
    start_seconds: float,
    end_seconds: float | None,
    max_seconds: float | None,
    stickman_config: StickmanConfig,
    stickman_name: str,
    overlay_name: str,
    side_by_side_name: str,
    json_name: str,
    carry_forward: bool,
) -> tuple[Path, Path, Path, Path]:
    if output_fps <= 0:
        raise ValueError("--fps must be positive")
    if start_seconds < 0:
        raise ValueError("--start-seconds must be non-negative")
    if end_seconds is not None and end_seconds <= start_seconds:
        raise ValueError("--end-seconds must be greater than --start-seconds")

    output_dir.mkdir(parents=True, exist_ok=True)
    stickman_path = output_dir / stickman_name
    overlay_path = output_dir / overlay_name
    side_by_side_path = output_dir / side_by_side_name
    json_path = output_dir / json_name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or output_fps
    source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sample_every = max(1, round(source_fps / output_fps))
    start_source_frame = max(0, int(start_seconds * source_fps))
    if end_seconds is not None:
        end_source_frame = int(end_seconds * source_fps)
    elif max_seconds is not None:
        end_source_frame = start_source_frame + int(max_seconds * source_fps)
    else:
        end_source_frame = source_frame_count or sys.maxsize

    if source_frame_count:
        end_source_frame = min(end_source_frame, source_frame_count)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_source_frame)

    print(f"input:       {video_path}")
    print(f"config:      {stickman_config.name}")
    print(f"source fps:  {source_fps:.2f}")
    print(f"output fps:  {output_fps:.2f}")
    print(f"clip:        {start_source_frame / source_fps:.2f}s to {end_source_frame / source_fps:.2f}s")
    print(f"resolution:  {width}x{height}")
    print(f"sampling:    every {sample_every} source frame(s)")

    pose_model_path = ensure_pose_model()

    pose_records = []
    last_points = None
    source_frame_index = start_source_frame - 1
    output_frame_index = 0

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    writer_options = {"fps": output_fps, "macro_block_size": 1}

    with (
        vision.PoseLandmarker.create_from_options(options) as pose_detector,
        imageio.get_writer(stickman_path, **writer_options) as stickman_writer,
        imageio.get_writer(overlay_path, **writer_options) as overlay_writer,
        imageio.get_writer(side_by_side_path, **writer_options) as side_by_side_writer,
    ):
        while True:
            ok, frame_bgr = cap.read()
            source_frame_index += 1
            if not ok or source_frame_index >= end_source_frame:
                break
            if (source_frame_index - start_source_frame) % sample_every != 0:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            timestamp_ms = round(source_frame_index / source_fps * 1000)
            results = pose_detector.detect_for_video(image, timestamp_ms)
            detected_points = extract_keypoints(results, stickman_config, width, height)

            if detected_points is not None:
                last_points = detected_points
                render_points = detected_points
                detected = True
            elif carry_forward:
                render_points = last_points
                detected = False
            else:
                render_points = None
                detected = False

            stickman_frame = draw_stickman(width, height, render_points, stickman_config)
            original_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            overlay_frame = draw_pose_overlay(original_rgb, render_points, stickman_config)
            side_by_side_frame = np.concatenate([overlay_frame, stickman_frame], axis=1)

            stickman_writer.append_data(stickman_frame)
            overlay_writer.append_data(overlay_frame)
            side_by_side_writer.append_data(side_by_side_frame)

            pose_records.append(
                {
                    "output_frame_index": output_frame_index,
                    "source_frame_index": source_frame_index,
                    "time_seconds": round(source_frame_index / source_fps, 6),
                    "stickman_config": stickman_config.name,
                    "detected": detected,
                    "carried_forward": detected_points is None and render_points is not None,
                    "points": points_to_json(render_points, stickman_config),
                    "connections": connection_depth_summary(render_points, stickman_config),
                }
            )
            output_frame_index += 1

    cap.release()

    if not pose_records:
        raise RuntimeError("No frames were processed. Check the video and --max-seconds.")

    json_path.write_text(json.dumps(pose_records, indent=2), encoding="utf-8")

    print(f"stickman:    {stickman_path}")
    print(f"overlay:     {overlay_path}")
    print(f"side by side:{side_by_side_path}")
    print(f"pose json:   {json_path}")
    print(f"frames:      {len(pose_records)}")
    return stickman_path, overlay_path, side_by_side_path, json_path


def main() -> None:
    args = parse_args()
    video_path = ensure_video(args.input)
    stickman_config = StickmanConfig.from_path(args.stickman_config)
    process_video(
        video_path=video_path,
        output_dir=args.output_dir,
        output_fps=args.fps,
        start_seconds=args.start_seconds,
        end_seconds=args.end_seconds,
        max_seconds=args.max_seconds,
        stickman_config=stickman_config,
        stickman_name=args.stickman_name,
        overlay_name=args.overlay_name,
        side_by_side_name=args.side_by_side_name,
        json_name=args.json_name,
        carry_forward=not args.no_carry_forward,
    )


if __name__ == "__main__":
    main()
