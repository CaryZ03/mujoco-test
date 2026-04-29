# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "huggingface_hub>=1.2.3",
#   "imageio>=2.37.0",
#   "imageio-ffmpeg>=0.6.0",
#   "joblib>=1.5.2",
#   "mujoco>=3.4.0",
#   "numpy>=1.26.0",
#   "opencv-python>=4.13.0.88",
# ]
# ///

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v2 as imageio
import joblib
import mujoco
import numpy as np
from huggingface_hub import hf_hub_download


THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
OUTPUT_DIR = THIS_DIR / "output_g1_motion"
DATA_DIR = THIS_DIR / "g1_data" / "openhe_g1_retargeted_motions"
CONFIG_DIR = THIS_DIR / "g1_configs"

DEFAULT_MJCF = (
    PROJECT_ROOT
    / "model"
    / "unitree_rl_gym"
    / "resources"
    / "robots"
    / "g1_description"
    / "g1_23dof.xml"
)
DEFAULT_CONFIG = CONFIG_DIR / "g1_shape.json"
DEFAULT_DATASET_REPO = "openhe/g1-retargeted-motions"
DEFAULT_DATASET_FILE = "lafan1_retargeted/dance1_subject1.pkl"


@dataclass
class SkeletonConfig:
    name: str
    points: dict[str, dict]
    connections: list[tuple[str, str]]
    large_points: set[str]
    line_width: int
    point_radius: int
    large_point_radius: int

    @classmethod
    def from_path(cls, path: Path) -> "SkeletonConfig":
        config = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            name=config.get("name", path.stem),
            points=config["points"],
            connections=[tuple(connection) for connection in config["connections"]],
            large_points=set(config.get("large_points", [])),
            line_width=int(config.get("line_width", 5)),
            point_radius=int(config.get("point_radius", 6)),
            large_point_radius=int(config.get("large_point_radius", 8)),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a front-view 2D stickman from real G1 retargeted joint data."
    )
    parser.add_argument("--motion", type=Path, default=None, help="Local .pkl retargeted motion file.")
    parser.add_argument("--motion-key", default=None, help="Sequence key inside the motion pickle.")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--skeleton-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--end-seconds", type=float, default=None)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--video-name", default="g1_stickman_front.mp4")
    parser.add_argument("--mujoco-front-video-name", default="g1_mujoco_front.mp4")
    parser.add_argument("--mujoco-oblique-video-name", default="g1_mujoco_oblique_top.mp4")
    parser.add_argument("--json-name", default="g1_stickman_3d.json")
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--render-distance", type=float, default=3.0)
    parser.add_argument("--front-azimuth", type=float, default=180.0)
    parser.add_argument("--front-elevation", type=float, default=-8.0)
    parser.add_argument("--oblique-azimuth", type=float, default=135.0)
    parser.add_argument("--oblique-elevation", type=float, default=-35.0)
    parser.add_argument(
        "--keep-world-position",
        action="store_true",
        help="Project absolute world y/z instead of centering each frame on the pelvis.",
    )
    return parser.parse_args()


def ensure_default_motion() -> Path:
    target = DATA_DIR / DEFAULT_DATASET_FILE
    if target.exists():
        return target

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=DEFAULT_DATASET_REPO,
        repo_type="dataset",
        filename=DEFAULT_DATASET_FILE,
        local_dir=DATA_DIR,
    )
    return Path(downloaded)


def load_motion(path: Path, motion_key: str | None) -> tuple[str, dict]:
    motion = joblib.load(path)
    if not isinstance(motion, dict):
        raise TypeError(f"Expected a dict in {path}, got {type(motion)!r}")

    if motion_key is None:
        motion_key = next(iter(motion))
    if motion_key not in motion:
        raise KeyError(f"Motion key not found: {motion_key}. Available: {list(motion)[:10]}")

    seq = motion[motion_key]
    required = ["root_trans_offset", "root_rot", "dof", "fps"]
    missing = [key for key in required if key not in seq]
    if missing:
        raise KeyError(f"Motion sequence is missing required keys: {missing}")
    return motion_key, seq


def load_model(mjcf_path: Path) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(mjcf_path))


def actuator_joint_names(model: mujoco.MjModel) -> list[str]:
    names = []
    for actuator_id in range(model.nu):
        joint_id = model.actuator_trnid[actuator_id, 0]
        names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id))
    return names


def xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = quat_xyzw
    return np.array([w, x, y, z], dtype=float)


def set_motion_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    root_pos: np.ndarray,
    root_rot_xyzw: np.ndarray,
    dof: np.ndarray,
) -> None:
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[0:3] = root_pos
    data.qpos[3:7] = xyzw_to_wxyz(root_rot_xyzw)
    data.qpos[7 : 7 + len(dof)] = dof
    mujoco.mj_forward(model, data)


def configure_camera(
    camera: mujoco.MjvCamera,
    lookat: np.ndarray,
    distance: float,
    azimuth: float,
    elevation: float,
) -> None:
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = lookat
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation


def render_mujoco_frame(
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: mujoco.MjvCamera,
    root_position: np.ndarray,
    distance: float,
    azimuth: float,
    elevation: float,
) -> np.ndarray:
    lookat = np.array([root_position[0], root_position[1], 0.75], dtype=float)
    configure_camera(
        camera,
        lookat=lookat,
        distance=distance,
        azimuth=azimuth,
        elevation=elevation,
    )
    renderer.update_scene(data, camera=camera)
    return renderer.render()


def point_position(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    definition: dict,
) -> np.ndarray:
    body_name = definition["body"]
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise KeyError(f"Body not found in MJCF: {body_name}")

    position = data.xpos[body_id].copy()
    if "offset" in definition:
        offset = np.array(definition["offset"], dtype=float)
        rotation = data.xmat[body_id].reshape(3, 3)
        position = position + rotation @ offset
    return position


def extract_points_3d(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: SkeletonConfig,
) -> dict[str, np.ndarray]:
    return {
        point_name: point_position(model, data, definition)
        for point_name, definition in config.points.items()
    }


def frame_indices(
    source_fps: float,
    target_fps: float,
    total_frames: int,
    start_seconds: float,
    end_seconds: float | None,
    max_seconds: float | None,
) -> list[int]:
    if target_fps <= 0:
        raise ValueError("--fps must be positive")
    if start_seconds < 0:
        raise ValueError("--start-seconds must be non-negative")

    start = max(0, int(start_seconds * source_fps))
    if end_seconds is not None:
        end = int(end_seconds * source_fps)
    elif max_seconds is not None:
        end = start + int(max_seconds * source_fps)
    else:
        end = total_frames
    end = min(end, total_frames)
    if end <= start:
        raise ValueError("Selected motion interval has no frames")

    step = max(1, round(source_fps / target_fps))
    return list(range(start, end, step))


def project_front_view(
    frames_points: list[dict[str, np.ndarray]],
    width: int,
    height: int,
    center_each_frame: bool,
) -> list[dict[str, tuple[int, int, float]]]:
    projected_frames = []
    all_yz = []

    for points in frames_points:
        pelvis = points.get("pelvis", np.zeros(3))
        for position in points.values():
            relative = position - pelvis if center_each_frame else position
            all_yz.append([relative[1], relative[2]])

    yz = np.array(all_yz)
    mins = yz.min(axis=0)
    maxs = yz.max(axis=0)
    center = (mins + maxs) / 2.0
    span = np.max(maxs - mins)
    scale = 0.82 * min(width, height) / max(span, 1e-6)

    for points in frames_points:
        pelvis = points.get("pelvis", np.zeros(3))
        projected = {}
        for name, position in points.items():
            relative = position - pelvis if center_each_frame else position
            y, z = relative[1], relative[2]
            px = int(round(width / 2.0 + (y - center[0]) * scale))
            py = int(round(height / 2.0 - (z - center[1]) * scale))
            projected[name] = (px, py, float(relative[0]))
        projected_frames.append(projected)
    return projected_frames


def depth_color(depth: float, min_depth: float, max_depth: float) -> tuple[int, int, int]:
    if max_depth - min_depth < 1e-6:
        t = 0.5
    else:
        t = float(np.clip((depth - min_depth) / (max_depth - min_depth), 0.0, 1.0))
    front = np.array([255, 150, 40], dtype=float)
    back = np.array([255, 220, 40], dtype=float)
    color = front * (1.0 - t) + back * t
    return tuple(int(channel) for channel in color)


def draw_frame(
    projected: dict[str, tuple[int, int, float]],
    config: SkeletonConfig,
    width: int,
    height: int,
) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if not projected:
        return canvas

    connections = []
    for start_name, end_name in config.connections:
        if start_name in projected and end_name in projected:
            depth = (projected[start_name][2] + projected[end_name][2]) / 2.0
            connections.append((start_name, end_name, depth))

    if connections:
        min_depth = min(depth for _, _, depth in connections)
        max_depth = max(depth for _, _, depth in connections)
    else:
        min_depth = max_depth = 0.0

    # Front view looks along robot/world x. Smaller x-depth is drawn as closer.
    for start_name, end_name, depth in sorted(connections, key=lambda item: item[2], reverse=True):
        start = projected[start_name]
        end = projected[end_name]
        cv2.line(
            canvas,
            (start[0], start[1]),
            (end[0], end[1]),
            depth_color(depth, min_depth, max_depth),
            config.line_width,
            lineType=cv2.LINE_AA,
        )

    for name, point in projected.items():
        radius = config.large_point_radius if name in config.large_points else config.point_radius
        cv2.circle(canvas, (point[0], point[1]), radius, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    return canvas


def points_json(points: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {
        name: {
            "x": round(float(position[0]), 6),
            "y": round(float(position[1]), 6),
            "z": round(float(position[2]), 6),
        }
        for name, position in points.items()
    }


def connection_json(
    points: dict[str, np.ndarray],
    config: SkeletonConfig,
) -> list[dict[str, float | str]]:
    depths = []
    for start_name, end_name in config.connections:
        if start_name in points and end_name in points:
            depths.append(float((points[start_name][0] + points[end_name][0]) / 2.0))

    if not depths:
        return []
    min_depth = min(depths)
    max_depth = max(depths)
    records = []
    for start_name, end_name in config.connections:
        if start_name not in points or end_name not in points:
            continue
        depth = float((points[start_name][0] + points[end_name][0]) / 2.0)
        if max_depth - min_depth < 1e-6:
            layer = "mid"
        else:
            t = (depth - min_depth) / (max_depth - min_depth)
            layer = "front" if t <= 0.33 else "back" if t >= 0.66 else "mid"
        records.append({"start": start_name, "end": end_name, "mean_x_depth": round(depth, 6), "layer": layer})
    return records


def render_motion(args: argparse.Namespace) -> tuple[Path, Path]:
    motion_path = args.motion if args.motion is not None else ensure_default_motion()
    motion_key, seq = load_motion(motion_path, args.motion_key)
    config = SkeletonConfig.from_path(args.skeleton_config)
    model = load_model(args.mjcf)
    data = mujoco.MjData(model)

    dof = np.asarray(seq["dof"], dtype=float)
    root_pos = np.asarray(seq["root_trans_offset"], dtype=float)
    root_rot = np.asarray(seq["root_rot"], dtype=float)
    source_fps = float(seq["fps"])

    if dof.shape[1] != model.nu:
        raise ValueError(f"Motion has {dof.shape[1]} dofs, but {args.mjcf} has {model.nu} actuators")

    indices = frame_indices(
        source_fps=source_fps,
        target_fps=args.fps,
        total_frames=dof.shape[0],
        start_seconds=args.start_seconds,
        end_seconds=args.end_seconds,
        max_seconds=args.max_seconds,
    )

    print(f"motion:      {motion_path}")
    print(f"motion key:  {motion_key}")
    print(f"mjcf:        {args.mjcf}")
    print(f"config:      {config.name}")
    print(f"source fps:  {source_fps:.2f}")
    print(f"output fps:  {args.fps:.2f}")
    print(f"frames:      {len(indices)}")
    print(f"joints:      {actuator_joint_names(model)}")

    frames_points = []
    for frame_index in indices:
        set_motion_frame(model, data, root_pos[frame_index], root_rot[frame_index], dof[frame_index])
        frames_points.append(extract_points_3d(model, data, config))

    width = 900
    height = 900
    projected = project_front_view(
        frames_points,
        width=width,
        height=height,
        center_each_frame=not args.keep_world_position,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    video_path = args.output_dir / args.video_name
    mujoco_front_video_path = args.output_dir / args.mujoco_front_video_name
    mujoco_oblique_video_path = args.output_dir / args.mujoco_oblique_video_name
    json_path = args.output_dir / args.json_name

    writer_options = {"fps": args.fps, "macro_block_size": 1}
    renderer = mujoco.Renderer(model, height=args.render_height, width=args.render_width)
    front_camera = mujoco.MjvCamera()
    oblique_camera = mujoco.MjvCamera()

    with (
        imageio.get_writer(video_path, **writer_options) as writer,
        imageio.get_writer(mujoco_front_video_path, **writer_options) as mujoco_front_writer,
        imageio.get_writer(mujoco_oblique_video_path, **writer_options) as mujoco_oblique_writer,
    ):
        for frame_index, projected_frame in zip(indices, projected):
            set_motion_frame(model, data, root_pos[frame_index], root_rot[frame_index], dof[frame_index])
            writer.append_data(draw_frame(projected_frame, config, width, height))
            mujoco_front_writer.append_data(
                render_mujoco_frame(
                    renderer,
                    model,
                    data,
                    front_camera,
                    root_pos[frame_index],
                    distance=args.render_distance,
                    azimuth=args.front_azimuth,
                    elevation=args.front_elevation,
                )
            )
            mujoco_oblique_writer.append_data(
                render_mujoco_frame(
                    renderer,
                    model,
                    data,
                    oblique_camera,
                    root_pos[frame_index],
                    distance=args.render_distance,
                    azimuth=args.oblique_azimuth,
                    elevation=args.oblique_elevation,
                )
            )
    renderer.close()

    records = []
    for output_index, (frame_index, points) in enumerate(zip(indices, frames_points)):
        records.append(
            {
                "output_frame_index": output_index,
                "source_frame_index": frame_index,
                "time_seconds": round(frame_index / source_fps, 6),
                "skeleton_config": config.name,
                "root_pos": [round(float(value), 6) for value in root_pos[frame_index]],
                "root_rot_xyzw": [round(float(value), 6) for value in root_rot[frame_index]],
                "dof": [round(float(value), 6) for value in dof[frame_index]],
                "points_3d": points_json(points),
                "connections": connection_json(points, config),
            }
        )

    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"stickman:    {video_path}")
    print(f"mujoco front:{mujoco_front_video_path}")
    print(f"mujoco top:  {mujoco_oblique_video_path}")
    print(f"3d json:     {json_path}")
    return video_path, json_path


def main() -> None:
    args = parse_args()
    render_motion(args)


if __name__ == "__main__":
    main()
