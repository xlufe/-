"""左臂"招财猫"招手动作。

以当前姿态为基准，通过关节 5（腕俯仰）往复摆动、关节 6（腕回转）小幅配合，
模拟招财猫招手。其他关节保持不动，结束后回到起始姿态。

用法:
    .venv/bin/python scripts/wave_cat.py              # 默认招手 3 次
    .venv/bin/python scripts/wave_cat.py --times 5    # 招手 5 次
"""

import argparse
import time

from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e

try:
    from scripts._config import get_robot1_ip, get_robot_port
except ImportError:
    from _config import get_robot1_ip, get_robot_port

LEFT_ARM_IP = get_robot1_ip()
PORT = get_robot_port()


def main():
    parser = argparse.ArgumentParser(description="左臂招财猫招手动作")
    parser.add_argument("--times", type=int, default=3, help="招手次数（默认 3）")
    parser.add_argument("--velocity", type=int, default=15, help="速度百分比（默认 15）")
    args = parser.parse_args()

    arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    arm.rm_create_robot_arm(LEFT_ARM_IP, PORT)
    code, state = arm.rm_get_current_arm_state()
    if code != 0:
        raise SystemExit(f"读取状态失败 code={code}")

    start = list(state["joint"])
    hi = arm.rm_algo_get_joint_max_limit()
    lo = arm.rm_algo_get_joint_min_limit()
    print(f"起始关节: {[round(v, 1) for v in start]}", flush=True)

    def go(joints, tag):
        for i, (v, low, high) in enumerate(zip(joints, lo, hi)):
            if not (low <= v <= high):
                raise ValueError(f"{tag}: 关节{i+1} {v:.1f}° 超出限位 [{low:.0f},{high:.0f}]")
        ret = arm.rm_movej(list(joints), v=args.velocity, r=0, connect=0, block=1)
        time.sleep(0.2)
        print(f"  {tag}: 返回={ret} J3={joints[2]:.1f}° J5={joints[4]:.1f}°", flush=True)
        return ret

    try:
        # 上抬（招财猫高位）：腕部上扬 + 肘部抬起，关节6 固定
        up = list(start)
        up[2] += 20.0    # 关节3 肘部上抬
        up[4] += 55.0    # 关节5 腕部上扬
        # 下压（招财猫低位）：腕部下压 + 肘部下沉
        down = list(start)
        down[2] -= 15.0  # 关节3 肘部下沉
        down[4] -= 25.0  # 关节5 腕部下压

        for i in range(args.times):
            print(f"第 {i+1}/{args.times} 次上下招财", flush=True)
            go(up, "上抬")
            time.sleep(0.2)
            go(down, "下压")
            time.sleep(0.2)

        # 回到起始姿态
        go(start, "归位")
        print("招财猫动作完成", flush=True)
    except KeyboardInterrupt:
        print("\n中断，回退原位", flush=True)
        go(start, "归位")
    finally:
        print("结束")


if __name__ == "__main__":
    main()
