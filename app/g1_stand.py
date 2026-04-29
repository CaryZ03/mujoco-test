from __future__ import annotations

"""
Unitree G1 standing demo.

运行方式:
    uv run python app/g1_stand.py
    uv run python app/g1_stand.py --headless --seconds 5

这个脚本只修改运行时加载到内存里的 MuJoCo XML，不会改 model/ 里的原始模型文件。

核心思路:
1. 读取 Unitree G1 的 MJCF 模型。
2. 默认删除 floating_base_joint，让骨盆固定在空中。这相当于给机器人一个
   “训练支架”，可以先专注观察关节和模型，而不是一上来处理完整的动态平衡。
3. 设置一个轻微屈膝的站立目标姿态。
4. 每一个仿真步都用 PD 控制器给各关节施加力矩，让关节回到目标角度。

为什么要固定骨盆:
G1 原始模型的 actuator 是 torque motor，也就是“给力矩”，不是“自动到某个角度”
的位置伺服。真正自由站立需要状态估计、足底接触、质心控制、姿态控制，通常还会
接强化学习策略或全身控制器。这里先固定骨盆，是为了得到一个稳定的入门示例。

为什么上半身可能会看起来乱动:
如果使用 --free-base，机器人没有完整平衡控制器，身体会摔倒，手臂和腰部会被重力、
碰撞和惯性带着甩动。即使默认固定骨盆，手臂也只是被下方的 PD 控制“拉回目标角度”，
不是高级动作控制；如果你把手臂增益调得太小，或者切到自由基座，手臂就会明显晃动。
"""

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


# 项目根目录。因为脚本放在 app/ 下，所以 parents[1] 就是仓库根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 默认使用 Unitree RL Gym 里提供的 G1 29DOF 最新 rev_1_0 MJCF。
# 这个文件包含机器人 body、joint、geom、actuator、sensor 等定义。
DEFAULT_G1_XML = (
    PROJECT_ROOT
    / "model"
    / "unitree_rl_gym"
    / "resources"
    / "robots"
    / "g1_description"
    / "g1_29dof_rev_1_0.xml"
)

# 默认固定骨盆时的高度。这个值让脚底和地面形成接触，同时避免严重穿模。
# 原始 XML 里 pelvis 高度是 0.793，这里略微降低，让脚底 contact 更稳定。
STANDING_PELVIS_Z = 0.7885

# 每个关节的目标站立角度，单位是弧度。
# 下半身是轻微屈膝站姿：髋关节前倾、膝盖微弯、踝关节补偿。
# 上半身设置成比较自然的手臂下垂/微弯姿态，避免所有关节都在 0 时过于僵硬。
STAND_POSE = {
    "left_hip_pitch_joint": -0.05,
    "left_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.10,
    "left_ankle_pitch_joint": -0.05,
    "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.05,
    "right_hip_roll_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.10,
    "right_ankle_pitch_joint": -0.05,
    "right_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": 0.20,
    "left_shoulder_roll_joint": 0.15,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 0.35,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
    "right_shoulder_pitch_joint": 0.20,
    "right_shoulder_roll_joint": -0.15,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 0.35,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}


@dataclass
class StandController:
    """一个简单的 torque-PD 站立控制器。

    MuJoCo 模型里的 G1 actuator 是 motor，控制量 data.ctrl 表示关节力矩。
    所以这里不能像位置电机那样只写一个目标角度，而是每个仿真步都计算:

        torque = kp * (target_position - current_position)
                 - kd * current_velocity
                 + gravity_compensation

    kp 越大，越用力拉回目标角度；kd 越大，对速度的阻尼越强。
    """

    # 每个 actuator 对应的 qpos 下标。用于读取当前关节角度。
    qposadr: np.ndarray

    # 每个 actuator 对应的 qvel 下标。用于读取当前关节速度。
    dofadr: np.ndarray

    # 每个关节在 MJCF 中定义的力矩上下限，避免控制器输出超过模型限制。
    torque_low: np.ndarray
    torque_high: np.ndarray

    # 当前想保持的目标关节角度，也就是 STAND_POSE 设置后的 qpos。
    target_qpos: np.ndarray

    # 每个关节的 PD 增益。
    kp: np.ndarray
    kd: np.ndarray

    @classmethod
    def from_model(cls, model: mujoco.MjModel, data: mujoco.MjData) -> "StandController":
        """从 MuJoCo model/data 中建立 actuator 到 joint 的映射。"""
        qposadr = []
        dofadr = []
        torque_low = []
        torque_high = []
        kp = []
        kd = []

        for actuator_id in range(model.nu):
            # actuator_trnid[a, 0] 是这个 actuator 绑定的 joint id。
            joint_id = model.actuator_trnid[actuator_id, 0]
            joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            qposadr.append(model.jnt_qposadr[joint_id])
            dofadr.append(model.jnt_dofadr[joint_id])

            # 读取 XML 里 actuatorfrcrange 定义的关节力矩范围。
            low, high = model.jnt_actfrcrange[joint_id]
            torque_low.append(low)
            torque_high.append(high)

            # 不同部位质量和用途不同，所以给不同的 kp/kd。
            joint_kp, joint_kd = gains_for_joint(joint_name or "")
            kp.append(joint_kp)
            kd.append(joint_kd)

        qposadr_array = np.array(qposadr, dtype=int)
        return cls(
            qposadr=qposadr_array,
            dofadr=np.array(dofadr, dtype=int),
            torque_low=np.array(torque_low, dtype=float),
            torque_high=np.array(torque_high, dtype=float),
            target_qpos=data.qpos[qposadr_array].copy(),
            kp=np.array(kp, dtype=float),
            kd=np.array(kd, dtype=float),
        )

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """计算这一帧的力矩并写入 data.ctrl。"""
        position_error = self.target_qpos - data.qpos[self.qposadr]
        velocity = data.qvel[self.dofadr]
        torque = self.kp * position_error - self.kd * velocity

        # qfrc_bias contributes gravity/Coriolis compensation for the actuated DOFs.
        # qfrc_bias 是 MuJoCo 计算出的偏置力，里面包含重力、科氏力等项。
        # 加上它以后，关节更像是在“抗住重力”后再做 PD 回正。
        torque += data.qfrc_bias[self.dofadr]

        # 最后把力矩夹到模型允许范围内，防止出现不真实的大力矩。
        data.ctrl[:] = np.clip(torque, self.torque_low, self.torque_high)


def gains_for_joint(joint_name: str) -> tuple[float, float]:
    """根据关节名称给一组保守的 PD 增益。

    下半身要承重，所以 hip/knee/ankle 增益更高。
    上半身不承担站立主要支撑，所以增益较低；这也是手臂在自由基座下更容易晃动的原因。
    如果你希望手臂更“硬”，可以适当增大 shoulder/elbow/wrist 的 kp/kd。
    """
    if "hip" in joint_name or "knee" in joint_name:
        return 180.0, 12.0
    if "ankle" in joint_name:
        return 90.0, 7.0
    if "waist" in joint_name:
        return 80.0, 6.0
    if "shoulder" in joint_name or "elbow" in joint_name:
        return 35.0, 3.0
    return 12.0, 1.2


def load_g1_model(xml_path: Path, fixed_base: bool) -> mujoco.MjModel:
    """加载 G1 MJCF，并根据需要在内存中改成固定骨盆版本。"""
    xml_path = xml_path.resolve()
    xml = xml_path.read_text(encoding="utf-8")
    meshdir = (xml_path.parent / "meshes").resolve()

    # 原始 XML 的 meshdir 是相对路径。用 from_xml_string 加载时，相对路径可能失效，
    # 所以这里把 meshdir 改成绝对路径。
    xml = re.sub(r'meshdir="meshes/?"', f'meshdir="{meshdir}"', xml)

    if fixed_base:
        # 把 root body 的高度改成适合站在地面上的高度。
        xml = re.sub(
            r'<body name="pelvis" pos="0 0 0\.793">',
            f'<body name="pelvis" pos="0 0 {STANDING_PELVIS_Z}">',
            xml,
        )

        # 删除自由基座关节。删除后 pelvis 就变成固定在 world 上的 body。
        # 这不是完整自由站立，而是一个稳定观察/入门用的“固定骨盆站立”示例。
        xml = re.sub(r'\s*<joint name="floating_base_joint"[^>]*/>', "", xml)

    return mujoco.MjModel.from_xml_string(xml)


def set_named_pose(model: mujoco.MjModel, data: mujoco.MjData, pose: dict[str, float]) -> None:
    """按照关节名字设置初始姿态。"""
    mujoco.mj_resetData(model, data)

    # 如果使用 --free-base，模型仍然有 7 个 free joint qpos:
    # x, y, z, qw, qx, qy, qz。这里把 z 放到站立高度附近。
    if model.nq > model.nu and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
        data.qpos[2] = STANDING_PELVIS_Z

    for joint_name, angle in pose.items():
        # 根据 joint 名字查 id，再用 jnt_qposadr 找到它在 data.qpos 里的位置。
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            continue
        data.qpos[model.jnt_qposadr[joint_id]] = angle

    # 手动改完 qpos 后，需要 mj_forward 更新 body 位置、接触、传感器等派生量。
    mujoco.mj_forward(model, data)


def pelvis_status(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, float]:
    """返回骨盆高度和相对竖直方向的倾角，用于 headless 日志。"""
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    quat = data.xquat[pelvis_id]

    # quat 是 wxyz。这里计算 pelvis 的本地 z 轴和世界 z 轴的夹角。
    upright_cos = 1.0 - 2.0 * (quat[1] * quat[1] + quat[2] * quat[2])
    tilt_deg = float(np.degrees(np.arccos(np.clip(upright_cos, -1.0, 1.0))))
    return float(data.xpos[pelvis_id, 2]), tilt_deg


def simulate(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: StandController,
    seconds: float,
    viewer: mujoco.viewer.Handle | None,
    realtime: float,
) -> None:
    """主仿真循环。

    有 viewer 时实时同步画面；headless 时每秒打印一次状态。
    每一帧都必须调用 controller.apply，否则 torque motor 不会自动保持姿态。
    """
    start_wall = time.time()
    next_report = 0.0

    while data.time < seconds:
        if viewer is not None and not viewer.is_running():
            break

        controller.apply(model, data)
        mujoco.mj_step(model, data)

        if viewer is not None:
            # viewer.sync() 把当前 MuJoCo data 同步到可视化窗口。
            viewer.sync()

            # MuJoCo 仿真可以跑得很快。这里按 realtime 参数主动 sleep，
            # 让画面速度接近真实时间。
            target_wall = start_wall + data.time / max(realtime, 1e-6)
            sleep_time = target_wall - time.time()
            if sleep_time > 0:
                time.sleep(sleep_time)
        elif data.time >= next_report:
            height, tilt = pelvis_status(model, data)
            print(
                f"t={data.time:5.2f}s  pelvis_z={height:.3f}m  "
                f"tilt={tilt:.2f}deg  contacts={data.ncon}"
            )
            next_report += 1.0


def parse_args() -> argparse.Namespace:
    """命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Run a Unitree G1 standing demo in MuJoCo with gravity enabled."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_G1_XML)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--free-base",
        action="store_true",
        help="Keep the floating base from the source model. The default fixes the pelvis for a stable first standing demo.",
    )
    parser.add_argument("--realtime", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # fixed_base=True 是默认值：删掉 floating_base_joint，固定骨盆。
    # 如果传 --free-base，则保持原始自由基座。此时机器人通常会摔倒，
    # 因为这里没有完整平衡控制器。
    model = load_g1_model(args.model, fixed_base=not args.free_base)
    data = mujoco.MjData(model)

    # 设置初始站姿，并把这个姿态记录为 PD 控制目标。
    set_named_pose(model, data, STAND_POSE)
    controller = StandController.from_model(model, data)

    print(f"model: {args.model}")
    print(f"gravity: {model.opt.gravity}")
    print(f"base: {'free' if args.free_base else 'fixed standing support'}")

    if args.headless:
        simulate(model, data, controller, args.seconds, viewer=None, realtime=args.realtime)
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            # 设置一个比较容易观察整机的默认相机。
            viewer.cam.lookat[:] = [0.2, 0.0, 0.75]
            viewer.cam.distance = 2.2
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -15

            # 先跑 args.seconds 秒，之后继续保持窗口打开。
            simulate(model, data, controller, args.seconds, viewer, args.realtime)
            while viewer.is_running():
                controller.apply(model, data)
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(model.opt.timestep)

    height, tilt = pelvis_status(model, data)
    print(
        f"final: t={data.time:.2f}s  pelvis_z={height:.3f}m  "
        f"tilt={tilt:.2f}deg  contacts={data.ncon}"
    )


if __name__ == "__main__":
    main()
