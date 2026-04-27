# Standalone Box Control Demo

这个目录是一个独立的 MuJoCo 示例，包含：

- 一个带碰撞迷宫的场景
- 一个位于场景斜上方、俯视整个区域的固定相机
- 一个可用键盘控制、会被迷宫墙体挡住的红色方块
- 一个每隔 1 秒自动抓拍固定相机画面的脚本

## 目录结构

- `scene.xml`: MuJoCo 场景定义
- `run.py`: 启动两个进程
- 一个渲染进程负责 GLFW + MuJoCo 窗口
- 一个终端进程负责读取按键并通过本地 Pipe 发送控制命令
- `captures/`: 运行时保存图片的位置

## 运行方式

如果你已经把依赖装到了当前项目环境里，可以直接运行：

```bash
python standalone_box_control_demo/run.py
```

如果你已经 `cd standalone_box_control_demo`，那就运行：

```bash
python run.py
```

现在 `run.py` 也支持显式指定场景、viewer 相机、拍照相机和被控制物体，例如：

```bash
python run.py \
  --scene ./scene.xml \
  --viewer-camera overview_cam \
  --capture-camera overview_cam \
  --capture-camera overview_cam,top_cam \
  --controlled-body controlled_box
```

如果你要开启仿真，让物体下落、互相碰撞并持续演化：

```bash
python run.py \
  --scene ./spherical_ball_arena_scene.xml \
  --viewer-camera diag_cam \
  --capture-camera diag_cam \
  --capture-camera top_cam \
  --controlled-body control_ball_red \
  --controlled-body control_ball_green \
  --controlled-body control_ball_blue \
  --simulate
```

如果你想在启动时传入多个可控物体，并在运行时按 `Tab` 切换：

```bash
python run.py \
  --scene ./scene.xml \
  --viewer-camera overview_cam \
  --viewer-camera top_cam \
  --capture-camera overview_cam \
  --controlled-body controlled_box \
  --controlled-body controlled_box_blue
```

默认会先控制第一个；如果你想指定默认控制谁：

```bash
python run.py \
  --scene ./scene.xml \
  --controlled-body controlled_box \
  --controlled-body controlled_box_blue \
  --initial-controlled-body controlled_box_blue
```

如果你同时传了多个 viewer 相机，运行时按 `V` 可以切换当前 viewer 使用的相机；拍照相机仍然由 `--capture-camera` 决定。

当前示例场景里有两个可控物块：

- `controlled_box`: 左下角红色方块
- `controlled_box_blue`: 左上角蓝色方块

例如要控制蓝色方块：

```bash
python run.py \
  --scene ./scene.xml \
  --viewer-camera overview_cam \
  --capture-camera overview_cam \
  --controlled-body controlled_box_blue
```

如果某个物体的 joint/geom 名字不规则，也可以显式指定：

```bash
python run.py \
  --scene ./scene.xml \
  --controlled-body controlled_box \
  --controlled-geom box_geom \
  --x-joint box_x \
  --y-joint box_y \
  --yaw-joint box_yaw
```

不要在 macOS 上用 `mjpython` 启动这个脚本。
原因是渲染进程会自己创建 GLFW/NSWindow，而这件事必须发生在普通 Python 进程自己的主线程里。

## 控制说明

- 你可以点击渲染窗口后直接按 `W / A / S / D / Q / E`
- 如果窗口输入仍然不稳定，也可以保持终端焦点，在终端里直接按 `W / A / S / D / Q / E`
- `Tab` 切换当前控制的物体
- `V` 切换当前 viewer 相机
- `X` 退出
- 在窗口里按 `ESC` 也可以退出

这版脚本的目的就是把“窗口输入”和“终端输入”分开。
如果窗口没有拿到键盘事件，终端输入通道仍然可以稳定控制方块。

## 迷宫说明

- 红色方块从左下角绿色起点出发
- 黄色区域是目标位置
- 外墙和迷宫内墙都有碰撞
- 控制逻辑会在每次移动后检测接触，一旦撞墙就回退到上一个合法位置
- 当前迷宫是宽通道蛇形结构，一定存在从起点到终点的通路
