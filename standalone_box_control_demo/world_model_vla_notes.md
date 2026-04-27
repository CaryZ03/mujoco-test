# World Model / VLA Notes

这个文档总结当前 `standalone_box_control_demo` 原型已经具备什么，以及如果目标是做一个更完整的 world model / VLA 系统，下一步还缺哪些关键能力。

## 你现在已经有的能力

- 可加载任意 MuJoCo XML 场景
- 可指定 viewer 相机和多个拍照相机
- 可指定一个或多个可控物体，并在运行时切换控制目标
- 可选开启物理仿真
- 可稳定拿到多相机 RGB 图像输出
- 可进行基础交互控制与碰撞环境测试

这已经很接近一个“最小可用交互世界”的骨架了。

## 还缺的关键部分

## 1. 标准化 Observation 接口

你现在有图像，但还缺统一的 observation 包。

建议把每个时间步的输出整理成固定结构，例如：

- `timestamp`
- `active_object`
- `viewer_camera`
- `images[camera_name]`
- `qpos`
- `qvel`
- `object_poses`
- `contacts`
- `task_state`

如果后面要训练 world model，这种结构化记录会比“只存图片”有用得多。

## 2. 标准化 Action 接口

你现在的动作本质上还是键盘输入。对 VLA 来说，最终需要的是程序化 action API。

建议定义统一动作格式，例如：

- `{"target": "control_ball_red", "dx": 0.05, "dy": 0.0, "dyaw": 0.0}`
- `{"target": "control_ball_blue", "camera": "top_cam"}`

然后键盘控制只是这个 action API 的一种前端，而不是系统本体。

## 3. Reset / Episode 管理

world model 和 VLA 训练都很依赖 episode 边界。

建议加入：

- `reset(scene_seed, object_seed)`
- `step(action)`
- `get_observation()`
- `is_terminal()`
- `get_reward()` 或 `get_success()`

这样你的系统就更像一个规范环境，而不只是交互脚本。

## 4. 物体级状态导出

如果目标是“理解世界”，模型通常不仅看图，还会受益于对象级监督。

建议导出：

- 每个 body / geom 的 3D 位姿
- 线速度、角速度
- 当前被控对象 ID
- 相机位姿和内参

这会让你后面做 imitation、状态估计、latent world model 时轻松很多。

## 5. 多模态相机输出

你现在主要是 RGB。

MuJoCo 的 camera 定义里其实还支持记录输出类型元数据，例如：

- `rgb`
- `depth`
- `distance`
- `normal`
- `segmentation`

建议后续至少补：

- 深度图
- segmentation mask

这样对于 object-centric 表征、3D 重建、抓取规划都很有帮助。

## 6. Contact / Force / Proprioception 观测

如果以后想做更像机器人系统的 VLA，只看图像通常不够。

建议逐步补这些观测：

- 接触事件
- 接触力
- 加速度
- 速度
- 被控物体的局部 proprioception

MuJoCo 支持通过 `sensor` 元素挂载 touch、accelerometer 等传感器，这会让你的系统更接近真实机器人数据栈。

## 7. 数据记录与回放

你现在能拍图，但还缺“可训练数据集”。

建议每一步保存：

- observation
- action
- reward / success
- done
- random seed
- scene file
- 相机名
- 控制对象名

最好落成单个 episode 文件夹或 parquet/jsonl + image 文件结构。

## 8. 任务定义层

目前系统更像“可操作 world”，还不是“任务环境”。

建议明确几类任务：

- 推动某个球到指定区域
- 追踪指定物体
- 从多球中选择目标并操作
- 多视角观察后执行动作

没有任务层，VLA 很难学到真正的“语言到动作”映射。

## 9. 语言层接口

如果目标是 VLA，还需要把语言输入接进来。

建议定义：

- 任务文本
- 当前目标对象文本描述
- 可选历史对话

例如：

- “把蓝色球推到左边”
- “切换到顶部相机观察红球，再移动绿球”

这样你就能把感知、语言、动作真正串起来。

## 10. 随机化与泛化

如果以后要训练 world model，不建议只固定一个场景。

建议逐步加入：

- 球颜色随机化
- 初始位置随机化
- 相机位置轻微随机化
- 光照随机化
- 球数量随机化

这会显著提高模型泛化能力。

## 11. 评估指标

没有评估，你很难知道系统是否真的在进步。

建议定义：

- 图像预测误差
- 下一个状态预测误差
- 成功率
- 到达目标时间
- 相机切换策略质量

## 12. 软件结构建议

如果你继续往系统化方向做，建议把当前脚本拆成几层：

- `scene_loader`
- `camera_manager`
- `control_manager`
- `simulation_loop`
- `observation_builder`
- `dataset_logger`
- `task_api`

这样后面加 model、policy、planner 时不会把所有逻辑堆在一个脚本里。

## 最建议优先补的 5 件事

优先级上，我最建议你先做：

1. 统一的 `reset/step/observation` 环境接口
2. 多相机 RGB + depth + segmentation 输出
3. 物体级状态导出与日志记录
4. 程序化 action API，弱化键盘依赖
5. 任务定义与 success 判定

如果这 5 件补齐，你这个项目就会从“交互 demo”升级成“可训练 world model / VLA 原型平台”。

## 参考资料

- MuJoCo Python 文档：`mj_step`、viewer、状态访问
  https://mujoco.readthedocs.io/en/latest/python.html
- MuJoCo XML camera 参考：camera 模式、输出类型、相机参数
  https://mujoco.readthedocs.io/en/latest/XMLreference.html#body-camera
- MuJoCo XML sensor 参考：touch、accelerometer 等
  https://mujoco.readthedocs.io/en/latest/XMLreference.html#sensor-touch
  https://mujoco.readthedocs.io/en/latest/XMLreference.html#sensor-accelerometer
- MuJoCo computation 文档：接触建模与约束
  https://mujoco.readthedocs.io/en/latest/computation/index.html
