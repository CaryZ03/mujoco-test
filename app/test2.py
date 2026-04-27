import mujoco.viewer
import time
 
def main():
    model = mujoco.MjModel.from_xml_path('model/universal_robots_ur5e/scene.xml')
    data = mujoco.MjData(model)
    data.ctrl[:6] = [-1.57, -1.34, 2.65, -1.3, 1.55, 0]
    data.ctrl[:6] = [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0]
 
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.02) # 让动画速度变慢，不然更新太快看不清机械臂的运动过程
 
if __name__ == "__main__":
    main()
