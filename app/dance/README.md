# Dance And G1 Stickman Tools

This directory contains two related pipelines:

- `dance_stickman.py`: detect a human pose from a normal video with MediaPipe, then render 2D stickman videos.
- `g1_motion_stickman.py` / `g1_motion_batch.py`: replay real retargeted Unitree G1 joint data in MuJoCo, compute 3D stickman points with robot forward kinematics, then render front-view 2D videos.

Use `uv run ...` for all commands. The scripts declare their Python dependencies inline.

## Video Pose Stickman

Run the default demo video:

```bash
uv run app/dance/dance_stickman.py --fps 5
```

Default input:

- Wikimedia Commons `Simple step demo.ogv`
- https://commons.wikimedia.org/wiki/File:Simple_step_demo.ogv

Default output directory:

```text
app/dance/output/
```

Outputs:

- `stickman.mp4`: clean stickman video
- `overlay.mp4`: original video with joints and bones drawn on top
- `side_by_side.mp4`: annotated original on the left, stickman on the right
- `pose_points.json`: per-frame 2D points, MediaPipe `z`, optional world coordinates, and connection depth layers

Choose a 2D stickman config:

```bash
# Cute simplified stickman, default style
uv run app/dance/dance_stickman.py \
  --stickman-config app/dance/configs/cute.json

# Detailed style with shoulders, hips, ankles, heels, and toes
uv run app/dance/dance_stickman.py \
  --stickman-config app/dance/configs/detailed.json
```

Useful options:

```bash
# Process only the first 3 seconds
uv run app/dance/dance_stickman.py --fps 5 --max-seconds 3

# Process a specific time window
uv run app/dance/dance_stickman.py \
  --input /path/to/dance.mp4 \
  --fps 5 \
  --start-seconds 8 \
  --end-seconds 20
```

YouTube examples:

```bash
# Macarena quick test
uv run app/dance/dance_stickman.py \
  --input "https://www.youtube.com/watch?v=rVBHH5DwYFA" \
  --fps 5 \
  --max-seconds 5 \
  --output-dir app/dance/output_macarena_test

# Macarena detailed skeleton, seconds 8-20
uv run app/dance/dance_stickman.py \
  --input "https://www.youtube.com/watch?v=rVBHH5DwYFA" \
  --fps 5 \
  --start-seconds 8 \
  --end-seconds 20 \
  --stickman-config app/dance/configs/detailed.json \
  --output-dir app/dance/output_macarena_8_20_detailed

# Use yt-dlp search and take the first result
uv run app/dance/dance_stickman.py \
  --input "ytsearch1:Macarena dance tutorial full body" \
  --fps 5 \
  --max-seconds 10 \
  --output-dir app/dance/output_macarena_search
```

Depth coloring for video pose stickmen:

- Yellow bones are farther back.
- Blue bones are closer to the camera.
- `left_foot` / `right_foot` are heel points.
- `left_toe` / `right_toe` are toe points connected from the ankle.

## G1 Motion Stickman

This path does not use MediaPipe or image recognition. It uses robot motion data and the G1 MuJoCo model:

- Dataset: https://huggingface.co/datasets/openhe/g1-retargeted-motions
- Default motion file: `lafan1_retargeted/dance1_subject1.pkl`
- Motion fields used: `root_trans_offset`, `root_rot`, `dof`, `fps`
- Robot model: `model/unitree_rl_gym/resources/robots/g1_description/g1_23dof.xml`

Pipeline:

```text
retargeted G1 root pose + joint DOFs
  -> MuJoCo qpos
  -> MuJoCo forward kinematics
  -> 3D stickman points
  -> front-view 2D stickman video
```

Front-view convention:

- The 2D stickman front view projects the 3D robot onto the world/robot `y-z` plane.
- MuJoCo front render uses camera azimuth `180`.
- MuJoCo azimuth `90` is a side view, not the front.
- Oblique top render uses azimuth `135`, elevation `-35`.

### Single G1 Motion

Render one skeleton style:

```bash
uv run app/dance/g1_motion_stickman.py \
  --skeleton-config app/dance/g1_configs/g1_shape.json \
  --fps 10 \
  --max-seconds 20 \
  --output-dir app/dance/output_g1_motion_shape
```

Built-in G1 skeleton configs:

- `app/dance/g1_configs/g1_full.json`: full visible G1 body-chain skeleton, 31 points
- `app/dance/g1_configs/g1_shape.json`: readable G1 shape, 19 points
- `app/dance/g1_configs/g1_minimal.json`: minimal motion silhouette, 7 points

Default single-motion filenames:

- `g1_stickman_front.mp4`
- `g1_mujoco_front.mp4`
- `g1_mujoco_oblique_top.mp4`
- `g1_stickman_3d.json`

You can override names:

```bash
uv run app/dance/g1_motion_stickman.py \
  --skeleton-config app/dance/g1_configs/g1_minimal.json \
  --video-name stickman_3d_minimal.mp4 \
  --json-name stickman_3d_minimal.json \
  --output-dir app/dance/output_custom_g1
```

### Grouped Batch Rendering

Recommended command:

```bash
uv run app/dance/g1_motion_batch.py --fps 10 --max-seconds 20
```

For each source motion, the batch script loads the motion and G1 MuJoCo model once, runs forward kinematics once per output frame, records the two MuJoCo videos once, and writes all `full` / `shape` / `minimal` stickman videos and JSON files from the same frame data.

This creates one directory per source motion under:

```text
app/dance/output_g1_motions/
```

Each motion directory contains:

- `g1_mujoco_front.mp4`
- `g1_mujoco_oblique_top.mp4`
- `stickman_3d_full.mp4`
- `stickman_3d_full.json`
- `stickman_3d_shape.mp4`
- `stickman_3d_shape.json`
- `stickman_3d_minimal.mp4`
- `stickman_3d_minimal.json`

Default batch motions:

- `lafan1_retargeted/dance1_subject1.pkl`
- `lafan1_retargeted/dance2_subject1.pkl`
- `kungfu_retargeted/Charleston_dance.pkl`

Render a specific Hugging Face dataset motion:

```bash
uv run app/dance/g1_motion_batch.py \
  --motion lafan1_retargeted/dance2_subject2.pkl \
  --fps 10 \
  --max-seconds 20
```

Render a local `.pkl` motion file:

```bash
uv run app/dance/g1_motion_batch.py \
  --motion /path/to/local_g1_motion.pkl \
  --fps 10 \
  --max-seconds 20
```

## Current Generated Examples

Generated grouped G1 outputs:

```text
app/dance/output_g1_motions/dance1_subject1/
app/dance/output_g1_motions/dance2_subject1/
app/dance/output_g1_motions/Charleston_dance/
```

Each directory currently has 200 frames at 10 fps for every video, plus full/shape/minimal 3D JSON files.
