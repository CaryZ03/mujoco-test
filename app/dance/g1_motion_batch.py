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
import re
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from huggingface_hub import hf_hub_download

from g1_motion_stickman import (
    DEFAULT_MJCF,
    SkeletonConfig,
    actuator_joint_names,
    connection_json,
    draw_frame,
    extract_points_3d,
    frame_indices,
    load_model,
    load_motion,
    points_json,
    project_front_view,
    render_mujoco_frame,
    set_motion_frame,
)


THIS_DIR = Path(__file__).resolve().parent
DATA_DIR = THIS_DIR / "g1_data" / "openhe_g1_retargeted_motions"
OUTPUT_ROOT = THIS_DIR / "output_g1_motions"
DATASET_REPO = "openhe/g1-retargeted-motions"

CONFIGS = {
    "full": THIS_DIR / "g1_configs" / "g1_full.json",
    "shape": THIS_DIR / "g1_configs" / "g1_shape.json",
    "minimal": THIS_DIR / "g1_configs" / "g1_minimal.json",
}

DEFAULT_MOTIONS = [
    "lafan1_retargeted/dance1_subject1.pkl",
    "lafan1_retargeted/dance2_subject1.pkl",
    "kungfu_retargeted/Charleston_dance.pkl",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render grouped G1 MuJoCo videos and all stickman configs per motion."
    )
    parser.add_argument("--motion", action="append", default=None, help="HF dataset file or local .pkl path.")
    parser.add_argument("--motion-key", default=None, help="Sequence key inside each motion pickle.")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--end-seconds", type=float, default=None)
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


def slugify_motion_name(path: str | Path) -> str:
    stem = Path(path).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("_")
    return stem or "g1_motion"


def ensure_motion(motion: str) -> Path:
    local = Path(motion).expanduser()
    if local.exists():
        return local.resolve()

    target = DATA_DIR / motion
    if target.exists():
        return target

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        filename=motion,
        local_dir=DATA_DIR,
    )
    return Path(downloaded)


def record_json(
    indices: list[int],
    source_fps: float,
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    dof: np.ndarray,
    frames_points: list[dict[str, np.ndarray]],
    config: SkeletonConfig,
) -> list[dict]:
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
    return records


def render_motion_once(
    motion_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    configs = {name: SkeletonConfig.from_path(path) for name, path in CONFIGS.items()}
    motion_key, seq = load_motion(motion_path, args.motion_key)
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

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Motion: {motion_path}")
    print(f"=== Motion key: {motion_key}")
    print(f"=== Output: {output_dir}")
    print(f"=== Source fps: {source_fps:.2f}, output fps: {args.fps:.2f}, frames: {len(indices)}")
    print(f"=== Stickman configs: {', '.join(configs)}")
    print(f"=== Joints: {actuator_joint_names(model)}")

    frames_by_config: dict[str, list[dict[str, np.ndarray]]] = {name: [] for name in configs}
    writer_options = {"fps": args.fps, "macro_block_size": 1}
    renderer = mujoco.Renderer(model, height=args.render_height, width=args.render_width)
    front_camera = mujoco.MjvCamera()
    oblique_camera = mujoco.MjvCamera()
    mujoco_front_video_path = output_dir / "g1_mujoco_front.mp4"
    mujoco_oblique_video_path = output_dir / "g1_mujoco_oblique_top.mp4"

    with (
        imageio.get_writer(mujoco_front_video_path, **writer_options) as front_writer,
        imageio.get_writer(mujoco_oblique_video_path, **writer_options) as oblique_writer,
    ):
        for frame_index in indices:
            set_motion_frame(model, data, root_pos[frame_index], root_rot[frame_index], dof[frame_index])
            for config_name, config in configs.items():
                frames_by_config[config_name].append(extract_points_3d(model, data, config))

            front_writer.append_data(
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
            oblique_writer.append_data(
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

    width = 900
    height = 900
    for config_name, config in configs.items():
        frames_points = frames_by_config[config_name]
        projected = project_front_view(
            frames_points,
            width=width,
            height=height,
            center_each_frame=not args.keep_world_position,
        )

        video_path = output_dir / f"stickman_3d_{config_name}.mp4"
        json_path = output_dir / f"stickman_3d_{config_name}.json"
        with imageio.get_writer(video_path, **writer_options) as writer:
            for projected_frame in projected:
                writer.append_data(draw_frame(projected_frame, config, width, height))

        records = record_json(indices, source_fps, root_pos, root_rot, dof, frames_points, config)
        json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"stickman {config_name}: {video_path}")
        print(f"json {config_name}:     {json_path}")

    print(f"mujoco front:       {mujoco_front_video_path}")
    print(f"mujoco oblique top: {mujoco_oblique_video_path}")


def main() -> None:
    args = parse_args()
    motions = args.motion or DEFAULT_MOTIONS

    for motion in motions:
        motion_path = ensure_motion(motion)
        output_dir = args.output_root / slugify_motion_name(motion_path)
        render_motion_once(motion_path, output_dir, args)


if __name__ == "__main__":
    main()
