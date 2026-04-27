from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import select
import sys
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

import glfw
import imageio.v3 as iio
import mujoco
import numpy as np

try:
    import termios
    import tty
except ImportError:  # pragma: no cover
    termios = None
    tty = None


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SCENE_PATH = SCRIPT_DIR / "scene.xml"
DEFAULT_CAPTURE_DIR = SCRIPT_DIR / "captures"

WINDOW_TITLE = "MuJoCo Box Control Demo"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 900

DEFAULT_VIEWER_CAMERA = "overview_cam"
DEFAULT_CONTROLLED_BODY = "controlled_box"
DEFAULT_MOVE_STEP = 0.06
DEFAULT_ROTATE_STEP = 0.14
DEFAULT_CAPTURE_INTERVAL = 1.0
RENDER_WIDTH = 640
RENDER_HEIGHT = 480
VIEWER_DT = 1.0 / 60.0

MOVEMENT_KEYS = {
    glfw.KEY_W: ("y", 1.0),
    glfw.KEY_S: ("y", -1.0),
    glfw.KEY_A: ("x", -1.0),
    glfw.KEY_D: ("x", 1.0),
    glfw.KEY_Q: ("yaw", 1.0),
    glfw.KEY_E: ("yaw", -1.0),
}

TERMINAL_KEYS = {"w", "a", "s", "d", "q", "e", "x", "v"}


@dataclass(frozen=True)
class RunConfig:
    scene_path: str
    capture_dir: str
    viewer_cameras: tuple[str, ...]
    initial_viewer_camera: str | None
    capture_cameras: tuple[str, ...]
    controlled_bodies: tuple[str, ...]
    initial_controlled_body: str | None
    controlled_geom: str | None
    x_joint: str | None
    y_joint: str | None
    yaw_joint: str | None
    move_step: float
    rotate_step: float
    position_limit: float | None
    capture_interval: float
    simulate: bool


@dataclass
class ControlledTarget:
    body_name: str
    geom_name: str
    x_adr: int
    y_adr: int
    yaw_adr: int
    x_dof_adr: int
    y_dof_adr: int
    yaw_dof_adr: int
    geom_id: int
    pose: dict[str, float]


def joint_qpos_adr(model: mujoco.MjModel, joint_name: str) -> int:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id == -1:
        raise ValueError(f"Joint not found: {joint_name}")
    return model.jnt_qposadr[joint_id]


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def maybe_clamp(value: float, limit: float | None) -> float:
    if limit is None:
        return value
    return clamp(value, -limit, limit)


def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def apply_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    x_adr: int,
    y_adr: int,
    yaw_adr: int,
    target_pose: dict[str, float],
    position_limit: float | None,
) -> None:
    data.qpos[x_adr] = maybe_clamp(target_pose["x"], position_limit)
    data.qpos[y_adr] = maybe_clamp(target_pose["y"], position_limit)
    data.qpos[yaw_adr] = wrap_to_pi(target_pose["yaw"])
    mujoco.mj_forward(model, data)


def body_id(model: mujoco.MjModel, body_name: str) -> int:
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body == -1:
        raise ValueError(f"Body not found: {body_name}")
    return body


def geom_id(model: mujoco.MjModel, geom_name: str) -> int:
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if geom == -1:
        raise ValueError(f"Geom not found: {geom_name}")
    return geom


def infer_joint_names(model: mujoco.MjModel, controlled_body: str) -> tuple[str, str, str]:
    controlled_body_id = body_id(model, controlled_body)
    x_joint = None
    y_joint = None
    yaw_joint = None

    for joint_id in range(model.njnt):
        if int(model.jnt_bodyid[joint_id]) != controlled_body_id:
            continue

        joint_type = int(model.jnt_type[joint_id])
        axis = model.jnt_axis[joint_id]
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if joint_name is None:
            continue

        if joint_type == mujoco.mjtJoint.mjJNT_SLIDE.value:
            if abs(float(axis[0])) > 0.9 and x_joint is None:
                x_joint = joint_name
            elif abs(float(axis[1])) > 0.9 and y_joint is None:
                y_joint = joint_name
        elif joint_type == mujoco.mjtJoint.mjJNT_HINGE.value:
            if abs(float(axis[2])) > 0.9 and yaw_joint is None:
                yaw_joint = joint_name

    if not (x_joint and y_joint and yaw_joint):
        raise ValueError(
            "Failed to infer control joints from body "
            f"{controlled_body!r}. Pass --x-joint/--y-joint/--yaw-joint explicitly."
        )

    return x_joint, y_joint, yaw_joint


def infer_geom_name(model: mujoco.MjModel, controlled_body: str) -> str:
    controlled_body_id = body_id(model, controlled_body)
    for geom_index in range(model.ngeom):
        if int(model.geom_bodyid[geom_index]) != controlled_body_id:
            continue
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_index)
        if geom_name is not None:
            return geom_name

    raise ValueError(
        "Failed to infer a geom from body "
        f"{controlled_body!r}. Pass --controlled-geom explicitly."
    )


def build_control_target(model: mujoco.MjModel, data: mujoco.MjData, body_name: str, config: RunConfig) -> ControlledTarget:
    use_explicit_names = any([config.controlled_geom, config.x_joint, config.y_joint, config.yaw_joint])
    if len(config.controlled_bodies) > 1 and use_explicit_names:
        raise ValueError(
            "Explicit joint/geom overrides are only supported when controlling a single body. "
            "For multi-body mode, rely on automatic inference from each body."
        )

    if use_explicit_names:
        if not (config.x_joint and config.y_joint and config.yaw_joint):
            raise ValueError(
                "When using explicit control names, --x-joint, --y-joint, and --yaw-joint must all be provided."
            )
        x_joint = config.x_joint
        y_joint = config.y_joint
        yaw_joint = config.yaw_joint
        controlled_geom = config.controlled_geom or infer_geom_name(model, body_name)
    else:
        x_joint, y_joint, yaw_joint = infer_joint_names(model, body_name)
        controlled_geom = infer_geom_name(model, body_name)

    x_adr = joint_qpos_adr(model, x_joint)
    y_adr = joint_qpos_adr(model, y_joint)
    yaw_adr = joint_qpos_adr(model, yaw_joint)
    x_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, x_joint)
    y_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, y_joint)
    yaw_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, yaw_joint)

    return ControlledTarget(
        body_name=body_name,
        geom_name=controlled_geom,
        x_adr=x_adr,
        y_adr=y_adr,
        yaw_adr=yaw_adr,
        x_dof_adr=int(model.jnt_dofadr[x_joint_id]),
        y_dof_adr=int(model.jnt_dofadr[y_joint_id]),
        yaw_dof_adr=int(model.jnt_dofadr[yaw_joint_id]),
        geom_id=geom_id(model, controlled_geom),
        pose={
            "x": float(data.qpos[x_adr]),
            "y": float(data.qpos[y_adr]),
            "yaw": float(data.qpos[yaw_adr]),
        },
    )


def camera_id(model: mujoco.MjModel, camera_name: str) -> int:
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam == -1:
        raise ValueError(f"Camera not found: {camera_name}")
    return cam


def fixed_camera(model: mujoco.MjModel, camera_name: str) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = camera_id(model, camera_name)
    return camera


def has_control_collision(data: mujoco.MjData, controlled_geom_id: int) -> bool:
    for idx in range(data.ncon):
        contact = data.contact[idx]
        if contact.geom1 == controlled_geom_id or contact.geom2 == controlled_geom_id:
            return True
    return False


def try_apply_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    x_adr: int,
    y_adr: int,
    yaw_adr: int,
    controlled_geom_id: int,
    previous_pose: dict[str, float],
    candidate_pose: dict[str, float],
    position_limit: float | None,
) -> bool:
    apply_pose(model, data, x_adr, y_adr, yaw_adr, candidate_pose, position_limit)
    if has_control_collision(data, controlled_geom_id):
        apply_pose(model, data, x_adr, y_adr, yaw_adr, previous_pose, position_limit)
        candidate_pose["x"] = previous_pose["x"]
        candidate_pose["y"] = previous_pose["y"]
        candidate_pose["yaw"] = previous_pose["yaw"]
        return False
    return True


def pose_summary(target_pose: dict[str, float]) -> str:
    return (
        f"x={target_pose['x']:+.2f} "
        f"y={target_pose['y']:+.2f} "
        f"yaw={math.degrees(target_pose['yaw']):+.1f}deg"
    )


def update_pose_from_char(target_pose: dict[str, float], key: str, config: RunConfig) -> bool:
    if key == "w":
        target_pose["y"] += config.move_step
    elif key == "s":
        target_pose["y"] -= config.move_step
    elif key == "a":
        target_pose["x"] -= config.move_step
    elif key == "d":
        target_pose["x"] += config.move_step
    elif key == "q":
        target_pose["yaw"] += config.rotate_step
    elif key == "e":
        target_pose["yaw"] -= config.rotate_step
    else:
        return False

    target_pose["x"] = maybe_clamp(target_pose["x"], config.position_limit)
    target_pose["y"] = maybe_clamp(target_pose["y"], config.position_limit)
    target_pose["yaw"] = wrap_to_pi(target_pose["yaw"])
    return True


def choose_initial_target_index(config: RunConfig) -> int:
    if config.initial_controlled_body is None:
        return 0

    try:
        return config.controlled_bodies.index(config.initial_controlled_body)
    except ValueError as exc:
        raise ValueError(
            f"--initial-controlled-body {config.initial_controlled_body!r} is not in "
            f"--controlled-body {config.controlled_bodies!r}"
        ) from exc


def choose_initial_viewer_camera_index(config: RunConfig) -> int:
    if config.initial_viewer_camera is None:
        return 0

    try:
        return config.viewer_cameras.index(config.initial_viewer_camera)
    except ValueError as exc:
        raise ValueError(
            f"--initial-viewer-camera {config.initial_viewer_camera!r} is not in "
            f"--viewer-camera {config.viewer_cameras!r}"
        ) from exc


def sync_target_pose_from_data(data: mujoco.MjData, target: ControlledTarget) -> None:
    target.pose["x"] = float(data.qpos[target.x_adr])
    target.pose["y"] = float(data.qpos[target.y_adr])
    target.pose["yaw"] = float(data.qpos[target.yaw_adr])


def drain_terminal_commands(
    connection: Connection,
    target_pose: dict[str, float],
    config: RunConfig,
) -> tuple[bool, bool, bool, bool]:
    updated = False
    should_exit = False
    switch_target_requested = False
    switch_camera_requested = False

    while connection.poll():
        message = connection.recv()
        if message == "shutdown":
            should_exit = True
            continue

        if message == "switch_target":
            switch_target_requested = True
            continue

        if message == "switch_camera":
            switch_camera_requested = True
            continue

        if isinstance(message, tuple) and message[0] == "key":
            key = str(message[1]).lower()
            if key == "x":
                should_exit = True
                continue
            updated = update_pose_from_char(target_pose, key, config) or updated

    return updated, should_exit, switch_target_requested, switch_camera_requested


def poll_window_keys(window: glfw._GLFWwindow, target_pose: dict[str, float], config: RunConfig) -> bool:
    updated = False

    for glfw_key, (axis, direction) in MOVEMENT_KEYS.items():
        state = glfw.get_key(window, glfw_key)
        if state != glfw.PRESS:
            continue

        delta = config.move_step if axis != "yaw" else config.rotate_step
        target_pose[axis] += direction * delta
        updated = True

    if not updated:
        return False

    target_pose["x"] = maybe_clamp(target_pose["x"], config.position_limit)
    target_pose["y"] = maybe_clamp(target_pose["y"], config.position_limit)
    target_pose["yaw"] = wrap_to_pi(target_pose["yaw"])
    return True


def render_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: mujoco.MjvCamera,
    scene_option: mujoco.MjvOption,
    scene: mujoco.MjvScene,
) -> None:
    mujoco.mjv_updateScene(
        model,
        data,
        scene_option,
        None,
        camera,
        mujoco.mjtCatBit.mjCAT_ALL.value,
        scene,
    )


def save_camera_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scene_option: mujoco.MjvOption,
    context: mujoco.MjrContext,
    scene: mujoco.MjvScene,
    frame_index: int,
    camera_name: str,
    capture_dir: Path,
) -> Path:
    capture_camera = fixed_camera(model, camera_name)
    render_scene(model, data, capture_camera, scene_option, scene)

    offscreen_rect = mujoco.MjrRect(0, 0, RENDER_WIDTH, RENDER_HEIGHT)
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context)
    mujoco.mjr_render(offscreen_rect, scene, context)

    rgb = np.empty((RENDER_HEIGHT, RENDER_WIDTH, 3), dtype=np.uint8)
    mujoco.mjr_readPixels(rgb, None, offscreen_rect, context)
    rgb = np.flipud(rgb)

    safe_camera_name = camera_name.replace("/", "_")
    output_path = capture_dir / f"frame_{frame_index:04d}_{safe_camera_name}.png"
    iio.imwrite(output_path, rgb)
    return output_path


def render_process_main(connection: Connection, config: RunConfig) -> None:
    capture_dir = Path(config.capture_dir)
    capture_dir.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(config.scene_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    controlled_targets = [
        build_control_target(model, data, body_name, config) for body_name in config.controlled_bodies
    ]
    active_index = choose_initial_target_index(config)
    active_target = controlled_targets[active_index]
    viewer_camera_index = choose_initial_viewer_camera_index(config)
    should_exit = False

    for target in controlled_targets:
        apply_pose(model, data, target.x_adr, target.y_adr, target.yaw_adr, target.pose, config.position_limit)

    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    window = glfw.create_window(WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window")

    glfw.make_context_current(window)
    glfw.swap_interval(1)
    glfw.set_input_mode(window, glfw.STICKY_KEYS, glfw.TRUE)
    switch_target_requested = {"value": False}
    switch_camera_requested = {"value": False}

    def key_callback(window_handle: glfw._GLFWwindow, key: int, scancode: int, action: int, mods: int) -> None:
        del window_handle, scancode, mods
        if action not in {glfw.PRESS, glfw.REPEAT}:
            return
        if key in {glfw.KEY_ESCAPE, glfw.KEY_X}:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_TAB and action == glfw.PRESS:
            switch_target_requested["value"] = True
        elif key == glfw.KEY_V and action == glfw.PRESS:
            switch_camera_requested["value"] = True

    glfw.set_key_callback(window, key_callback)

    scene_option = mujoco.MjvOption()
    scene = mujoco.MjvScene(model, maxgeom=1000)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    mujoco.mjv_defaultOption(scene_option)

    viewer_cameras = [fixed_camera(model, name) for name in config.viewer_cameras]

    connection.send(("status", "ready"))
    connection.send(
        (
            "config",
            f"scene={config.scene_path} viewer_cameras={','.join(config.viewer_cameras)} "
            f"capture_cameras={','.join(config.capture_cameras)} "
            f"controlled_bodies={','.join(config.controlled_bodies)} "
            f"active_body={active_target.body_name} simulate={config.simulate}",
        )
    )
    connection.send(("active", active_target.body_name))
    connection.send(("viewer_camera", config.viewer_cameras[viewer_camera_index]))

    try:
        next_capture_time = time.monotonic() + config.capture_interval
        frame_index = 0
        last_report = pose_summary(active_target.pose)
        physics_steps_per_frame = max(1, round(VIEWER_DT / float(model.opt.timestep)))

        while not glfw.window_should_close(window) and not should_exit:
            loop_start = time.monotonic()
            glfw.poll_events()

            active_target = controlled_targets[active_index]
            previous_pose = dict(active_target.pose)
            terminal_updated, should_exit, terminal_switch_target, terminal_switch_camera = drain_terminal_commands(
                connection, active_target.pose, config
            )
            window_updated = poll_window_keys(window, active_target.pose, config)

            if terminal_switch_target or switch_target_requested["value"]:
                active_index = (active_index + 1) % len(controlled_targets)
                active_target = controlled_targets[active_index]
                switch_target_requested["value"] = False
                last_report = pose_summary(active_target.pose)
                connection.send(("active", active_target.body_name))

            if terminal_switch_camera or switch_camera_requested["value"]:
                viewer_camera_index = (viewer_camera_index + 1) % len(viewer_cameras)
                switch_camera_requested["value"] = False
                connection.send(("viewer_camera", config.viewer_cameras[viewer_camera_index]))

            if terminal_updated or window_updated:
                if config.simulate:
                    apply_pose(
                        model,
                        data,
                        active_target.x_adr,
                        active_target.y_adr,
                        active_target.yaw_adr,
                        active_target.pose,
                        config.position_limit,
                    )
                    data.qvel[active_target.x_dof_adr] = 0.0
                    data.qvel[active_target.y_dof_adr] = 0.0
                    data.qvel[active_target.yaw_dof_adr] = 0.0
                else:
                    moved = try_apply_pose(
                        model,
                        data,
                        active_target.x_adr,
                        active_target.y_adr,
                        active_target.yaw_adr,
                        active_target.geom_id,
                        previous_pose,
                        active_target.pose,
                        config.position_limit,
                    )
                    current_report = pose_summary(active_target.pose)
                    if moved and current_report != last_report:
                        connection.send(("pose", f"{active_target.body_name} {current_report}"))
                        last_report = current_report

            if config.simulate:
                for _ in range(physics_steps_per_frame):
                    active_target = controlled_targets[active_index]
                    apply_pose(
                        model,
                        data,
                        active_target.x_adr,
                        active_target.y_adr,
                        active_target.yaw_adr,
                        active_target.pose,
                        config.position_limit,
                    )
                    data.qvel[active_target.x_dof_adr] = 0.0
                    data.qvel[active_target.y_dof_adr] = 0.0
                    data.qvel[active_target.yaw_dof_adr] = 0.0
                    mujoco.mj_step(model, data)

                for target in controlled_targets:
                    sync_target_pose_from_data(data, target)

                active_target = controlled_targets[active_index]
                current_report = pose_summary(active_target.pose)
                if current_report != last_report:
                    connection.send(("pose", f"{active_target.body_name} {current_report}"))
                    last_report = current_report

            render_scene(model, data, viewer_cameras[viewer_camera_index], scene_option, scene)

            framebuffer_width, framebuffer_height = glfw.get_framebuffer_size(window)
            viewport = mujoco.MjrRect(0, 0, framebuffer_width, framebuffer_height)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, context)
            mujoco.mjr_render(viewport, scene, context)

            now = time.monotonic()
            if now >= next_capture_time:
                for camera_name in config.capture_cameras:
                    saved_path = save_camera_frame(
                        model,
                        data,
                        scene_option,
                        context,
                        scene,
                        frame_index,
                        camera_name,
                        capture_dir,
                    )
                    connection.send(("capture", str(saved_path)))

                frame_index += 1
                while next_capture_time <= now:
                    next_capture_time += config.capture_interval

            glfw.swap_buffers(window)

            sleep_time = VIEWER_DT - (time.monotonic() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        connection.send(("status", "stopped"))
        context.free()
        glfw.destroy_window(window)
        glfw.terminate()
        connection.close()


def relay_child_messages(connection: Connection) -> None:
    while connection.poll():
        message = connection.recv()
        if not isinstance(message, tuple):
            continue

        kind = message[0]
        if kind == "pose":
            print(f"[move] {message[1]}")
        elif kind == "capture":
            print(f"[capture] saved {message[1]}")
        elif kind == "config":
            print(f"[config] {message[1]}")
        elif kind == "active":
            print(f"[active] now controlling {message[1]}")
        elif kind == "viewer_camera":
            print(f"[camera] viewer switched to {message[1]}")
        elif kind == "status" and message[1] == "ready":
            print("渲染窗口已启动。你可以直接点窗口按键，或者留在终端按键控制。")


def terminal_input_loop(connection: Connection, render_process: mp.Process) -> None:
    print("控制方式:")
    print("  1. 点击渲染窗口后，直接按 W/A/S/D/Q/E")
    print("  2. 或者保持终端焦点，在终端直接按 W/A/S/D/Q/E")
    print("  Tab 切换当前控制物体")
    print("  V 切换 viewer 相机")
    print("  X 退出，Ctrl-C 也可退出")

    stdin = sys.stdin
    raw_mode_enabled = stdin.isatty() and termios is not None and tty is not None
    original_attrs = None

    try:
        if raw_mode_enabled:
            original_attrs = termios.tcgetattr(stdin.fileno())
            tty.setcbreak(stdin.fileno())

        while render_process.is_alive():
            relay_child_messages(connection)

            if raw_mode_enabled:
                ready, _, _ = select.select([stdin], [], [], 0.05)
                if not ready:
                    continue
                chars = stdin.read(1)
            else:
                chars = stdin.readline()
                if chars == "":
                    break

            for ch in chars:
                if ch == "\t":
                    connection.send("switch_target")
                    continue
                if ch.lower() == "v":
                    connection.send("switch_camera")
                    continue
                key = ch.lower()
                if key not in TERMINAL_KEYS:
                    continue
                connection.send(("key", key))
                if key == "x":
                    return
    finally:
        if raw_mode_enabled and original_attrs is not None:
            termios.tcsetattr(stdin.fileno(), termios.TCSADRAIN, original_attrs)


def parse_named_list(raw_values: list[str] | None, default_value: str) -> tuple[str, ...]:
    if not raw_values:
        return (default_value,)

    values: list[str] = []
    for raw_value in raw_values:
        for item in raw_value.split(","):
            value = item.strip()
            if value:
                values.append(value)

    return tuple(values) if values else (default_value,)


def parse_controlled_bodies(raw_values: list[str] | None) -> tuple[str, ...]:
    return parse_named_list(raw_values, DEFAULT_CONTROLLED_BODY)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive MuJoCo object controller with multi-camera capture.")
    parser.add_argument("--scene", default=str(DEFAULT_SCENE_PATH), help="Path to the MuJoCo XML scene.")
    parser.add_argument(
        "--viewer-camera",
        action="append",
        dest="viewer_cameras",
        help="Camera shown in the viewer window. Repeat the flag or pass a comma-separated list to enable runtime switching.",
    )
    parser.add_argument(
        "--initial-viewer-camera",
        help="Viewer camera selected first when multiple viewer cameras are provided. Defaults to the first one.",
    )
    parser.add_argument(
        "--capture-camera",
        action="append",
        dest="capture_cameras",
        help="Camera used for image capture. Repeat the flag or pass a comma-separated list.",
    )
    parser.add_argument("--capture-dir", default=str(DEFAULT_CAPTURE_DIR), help="Directory for captured images.")
    parser.add_argument(
        "--controlled-body",
        action="append",
        dest="controlled_bodies",
        help="Body to control. Repeat the flag or pass a comma-separated list to enable Tab switching.",
    )
    parser.add_argument(
        "--initial-controlled-body",
        help="Body selected first when multiple controlled bodies are provided. Defaults to the first one.",
    )
    parser.add_argument("--controlled-geom", help="Geom used for collision tests.")
    parser.add_argument("--x-joint", help="Slide joint used for x movement.")
    parser.add_argument("--y-joint", help="Slide joint used for y movement.")
    parser.add_argument("--yaw-joint", help="Hinge joint used for yaw rotation.")
    parser.add_argument("--move-step", type=float, default=DEFAULT_MOVE_STEP, help="Translation step per input.")
    parser.add_argument("--rotate-step", type=float, default=DEFAULT_ROTATE_STEP, help="Rotation step per input in radians.")
    parser.add_argument(
        "--position-limit",
        type=float,
        default=None,
        help="Optional absolute clamp limit applied to x/y joint positions.",
    )
    parser.add_argument(
        "--capture-interval",
        type=float,
        default=DEFAULT_CAPTURE_INTERVAL,
        help="Seconds between capture batches.",
    )
    parser.add_argument(
        "--simulate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable physics stepping so bodies fall and collide dynamically.",
    )
    return parser


def parse_args() -> RunConfig:
    args = build_parser().parse_args()
    scene_path = str(Path(args.scene).expanduser().resolve())
    capture_dir = str(Path(args.capture_dir).expanduser().resolve())
    viewer_cameras = parse_named_list(args.viewer_cameras, DEFAULT_VIEWER_CAMERA)
    capture_cameras = parse_named_list(args.capture_cameras, viewer_cameras[0])
    controlled_bodies = parse_controlled_bodies(args.controlled_bodies)

    return RunConfig(
        scene_path=scene_path,
        capture_dir=capture_dir,
        viewer_cameras=viewer_cameras,
        initial_viewer_camera=args.initial_viewer_camera,
        capture_cameras=capture_cameras,
        controlled_bodies=controlled_bodies,
        initial_controlled_body=args.initial_controlled_body,
        controlled_geom=args.controlled_geom,
        x_joint=args.x_joint,
        y_joint=args.y_joint,
        yaw_joint=args.yaw_joint,
        move_step=args.move_step,
        rotate_step=args.rotate_step,
        position_limit=args.position_limit,
        capture_interval=args.capture_interval,
        simulate=args.simulate,
    )


def main() -> None:
    config = parse_args()
    Path(config.capture_dir).mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    render_process = ctx.Process(target=render_process_main, args=(child_conn, config), daemon=True)
    render_process.start()
    child_conn.close()

    try:
        terminal_input_loop(parent_conn, render_process)
    except KeyboardInterrupt:
        print("\n收到 Ctrl-C，准备退出。")
    finally:
        if render_process.is_alive():
            try:
                parent_conn.send("shutdown")
            except (BrokenPipeError, EOFError):
                pass

        deadline = time.monotonic() + 2.0
        while render_process.is_alive() and time.monotonic() < deadline:
            relay_child_messages(parent_conn)
            time.sleep(0.05)

        if render_process.is_alive():
            render_process.terminate()
        render_process.join(timeout=1.0)
        parent_conn.close()


if __name__ == "__main__":
    main()
