"""左右臂关节 2 同步左右循环摆动，方向相反，其余关节锁定。

沿用 joint2_swing.py 的角度：关节 2 ±20°、3 次、速度 12%。
两臂镜像安装，关节角同增同减时物理摆动方向相反（一左一右），每拍同步启动。

用法:
    .venv/bin/python scripts/dual_arm_swing.py
    .venv/bin/python scripts/dual_arm_swing.py --times 5 --amp 20 --velocity 12
"""

import argparse
import threading
import time

from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e

try:
    from scripts._config import get_robot1_ip, get_robot2_ip, get_robot_port
except ImportError:
    from _config import get_robot1_ip, get_robot2_ip, get_robot_port

LEFT_IP = get_robot1_ip()
RIGHT_IP = get_robot2_ip()
PORT = get_robot_port()


def arm_worker(name, ip, sign, amp, times, velocity, barrier, results):
    """sign=+1 表示与左臂同相，sign=-1 表示反相（右臂用 -1）。"""
    arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    arm.rm_create_robot_arm(ip, PORT)
    code, state = arm.rm_get_current_arm_state()
    if code != 0:
        results[name] = f"连接失败 code={code}"
        barrier.wait()
        return
    start = list(state["joint"])
    hi = arm.rm_algo_get_joint_max_limit()
    lo = arm.rm_algo_get_joint_min_limit()
    print(f"[{name}] 起始关节: {[round(v, 1) for v in start]}", flush=True)

    def go(joints, tag):
        if not (lo[1] <= joints[1] <= hi[1]):
            raise ValueError(f"{name} {tag}: 关节2 {joints[1]:.1f}° 超出限位 [{lo[1]:.0f},{hi[1]:.0f}]")
        ret = arm.rm_movej(list(joints), v=velocity, r=0, connect=0, block=1)
        print(f"[{name}] {tag}: 返回={ret} J2={joints[1]:.1f}°", flush=True)
        return ret

    phase_a = list(start); phase_a[1] -= sign * amp   # 左臂 -amp
    phase_b = list(start); phase_b[1] += sign * amp   # 左臂 +amp

    try:
        for i in range(times):
            barrier.wait()
            go(phase_a, f"第{i+1}次 A")
            barrier.wait()
            go(phase_b, f"第{i+1}次 B")
        barrier.wait()
        go(start, "归位")
        results[name] = "OK"
    except Exception as exc:
        results[name] = f"异常: {exc}"
        try:
            go(start, "异常归位")
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="左右臂关节2反向同步摆动")
    parser.add_argument("--times", type=int, default=3, help="往复次数（默认 3）")
    parser.add_argument("--amp", type=float, default=20.0, help="单侧幅度（度，默认 20）")
    parser.add_argument("--velocity", type=int, default=12, help="速度百分比（默认 12）")
    args = parser.parse_args()

    # 每拍两个 barrier 点（A 前、B 前）+ 归位前 1 个 = 2*times + 1
    barrier = threading.Barrier(2)
    results = {}
    t_left = threading.Thread(target=arm_worker,
                              args=("左臂", LEFT_IP, +1, args.amp, args.times, args.velocity, barrier, results),
                              name="left-arm")
    # 两臂镜像安装：关节角同增同减时，物理摆动方向相反
    t_right = threading.Thread(target=arm_worker,
                               args=("右臂", RIGHT_IP, +1, args.amp, args.times, args.velocity, barrier, results),
                               name="right-arm")
    t_left.start()
    t_right.start()
    t_left.join()
    t_right.join()
    print("结果:", results, flush=True)


if __name__ == "__main__":
    main()
