"""左臂仅关节 2 左右往复摆动，其余关节锁定不动。

用法:
    .venv/bin/python scripts/joint2_swing.py               # 默认 3 次，幅度 ±20°
    .venv/bin/python scripts/joint2_swing.py --times 5 --amp 25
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
    parser = argparse.ArgumentParser(description="左臂关节2左右摆动")
    parser.add_argument("--times", type=int, default=3, help="往复次数（默认 3）")
    parser.add_argument("--amp", type=float, default=20.0, help="单侧幅度（度，默认 20）")
    parser.add_argument("--velocity", type=int, default=12, help="速度百分比（默认 12）")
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
        if not (lo[1] <= joints[1] <= hi[1]):
            raise ValueError(f"{tag}: 关节2 {joints[1]:.1f}° 超出限位 [{lo[1]:.0f},{hi[1]:.0f}]")
        ret = arm.rm_movej(list(joints), v=args.velocity, r=0, connect=0, block=1)
        time.sleep(0.4)
        print(f"  {tag}: 返回={ret} J2={joints[1]:.1f}°", flush=True)
        return ret

    left = list(start); left[1] -= args.amp
    right = list(start); right[1] += args.amp

    try:
        for i in range(args.times):
            print(f"第 {i+1}/{args.times} 次", flush=True)
            go(left, "左摆")
            go(right, "右摆")
        go(start, "归位")
        print("完成", flush=True)
    except KeyboardInterrupt:
        print("\n中断，回退原位", flush=True)
        go(start, "归位")
    finally:
        print("结束")


if __name__ == "__main__":
    main()
