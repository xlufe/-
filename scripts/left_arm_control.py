"""左臂 (192.168.3.19 / robot1) 关节角与位姿控制工具。

用法:
    # 关节空间：直接给 6 个关节角（度）
    .venv/bin/python scripts/left_arm_control.py --joints -93.8 -88.9 -13.1 -164.6 -14.7 83.1

    # 位姿空间：给 6 个位姿 [x,y,z,rx,ry,rz]（米，弧度）
    .venv/bin/python scripts/left_arm_control.py --pose -0.0526 -0.6256 0.2081 1.532 -0.143 -0.127

    # 安全演示：关节1 微调 +5 度后回到原位
    .venv/bin/python scripts/left_arm_control.py --demo

    # 只查看当前状态
    .venv/bin/python scripts/left_arm_control.py --status

速度默认 10%，block=1 阻塞等待到位。会先校验关节限位，超限拒绝执行。
"""

import argparse
import math
import time

from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e

try:
    from scripts._config import get_robot1_ip, get_robot_port
except ImportError:
    from _config import get_robot1_ip, get_robot_port

LEFT_ARM_IP = get_robot1_ip()
PORT = get_robot_port()


def connect():
    arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    arm.rm_create_robot_arm(LEFT_ARM_IP, PORT)
    return arm


def read_state(arm):
    code, state = arm.rm_get_current_arm_state()
    if code != 0:
        raise RuntimeError(f"读取状态失败，code={code}")
    return state


def check_limits(arm, joints):
    hi = arm.rm_algo_get_joint_max_limit()
    lo = arm.rm_algo_get_joint_min_limit()
    for i, (v, low, high) in enumerate(zip(joints, lo, hi)):
        if not (low <= v <= high):
            raise ValueError(f"关节{i+1} 目标 {v:.1f}° 超出限位 [{low:.0f}, {high:.0f}]")


def move_joints(arm, target, v=10, r=0, connect_flag=0, block=1):
    check_limits(arm, target)
    ret = arm.rm_movej(list(target), v=v, r=r, connect=connect_flag, block=block)
    time.sleep(0.4)
    return ret


def move_pose(arm, target, v=10, r=0, connect_flag=0, block=1):
    ret = arm.rm_movej_p(list(target), v=v, r=r, connect=connect_flag, block=block)
    time.sleep(0.4)
    return ret


def show(arm, tag):
    s = read_state(arm)
    j = s["joint"]
    hi = arm.rm_algo_get_joint_max_limit()
    lo = arm.rm_algo_get_joint_min_limit()
    margins = [min(v - low, high - v) for v, low, high in zip(j, lo, hi)]
    print(f"[{tag}] 关节(度): {[round(v, 2) for v in j]}")
    print(f"[{tag}] 位姿     : {[round(float(v), 4) for v in s['pose']]}")
    print(f"[{tag}] 最小限位余量: {min(margins):.1f}° (关节{margins.index(min(margins))+1})")
    return s


def main():
    parser = argparse.ArgumentParser(description="左臂关节/位姿控制")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--joints", type=float, nargs=6, metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
                       help="6 个目标关节角（度）")
    group.add_argument("--pose", type=float, nargs=6, metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                       help="6 个目标位姿（米/弧度）")
    group.add_argument("--demo", action="store_true", help="安全演示：关节1 +5° 后回退")
    group.add_argument("--status", action="store_true", help="只查看当前状态")
    parser.add_argument("--velocity", type=int, default=10, help="速度百分比 1~100（默认 10）")
    args = parser.parse_args()

    arm = connect()
    try:
        show(arm, "起始")
        if args.status:
            return
        if args.demo:
            start = list(read_state(arm)["joint"])
            target = list(start)
            target[0] += 5.0
            print(f"演示: 关节1 {start[0]:.1f}° -> {target[0]:.1f}°", flush=True)
            ret = move_joints(arm, target, v=args.velocity)
            print("执行返回码:", ret)
            show(arm, "动作后")
            print("回退到原位...", flush=True)
            ret = move_joints(arm, start, v=args.velocity)
            print("回退返回码:", ret)
            show(arm, "回退后")
        elif args.joints:
            ret = move_joints(arm, args.joints, v=args.velocity)
            print("执行返回码:", ret)
            show(arm, "动作后")
        elif args.pose:
            ret = move_pose(arm, args.pose, v=args.velocity)
            print("执行返回码:", ret)
            show(arm, "动作后")
    finally:
        print("完成")


if __name__ == "__main__":
    main()
