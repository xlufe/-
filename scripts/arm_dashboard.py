"""双臂关节实时工作台（PySide6/Qt GUI）—— 实时显示 + 关节输入 + 速度控制 + 流程保存/回放 + 双相机画面。

左臂 192.168.3.19 / 右臂 192.168.3.18，实时显示各 6 个关节角度、限位余量、TCP 位姿，
下方嵌入左右臂相机实时画面。可输入目标关节角并设置速度下发，记录姿态、自定义名称保存/回放流程。

RealMan C SDK 非线程安全：机械臂调用集中在单一 ArmWorker 线程，UI 通过命令队列下发。
相机采集在独立 CameraWorker 线程（pyrealsense2），与机械臂 SDK 互不干扰。

用法:
    .venv/bin/python scripts/arm_dashboard.py
    .venv/bin/python scripts/arm_dashboard.py --interval 150
"""

import argparse
import json
import os
import queue
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget,
    QGroupBox,
)

from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e

try:
    from scripts._config import get_camera_sn, get_robot1_ip, get_robot2_ip, get_robot_port
except ImportError:
    from _config import get_camera_sn, get_robot1_ip, get_robot2_ip, get_robot_port

# 当前接入的左右臂 D435 序列号（左臂 USB 8-1.2，右臂 USB 8-1.1）
DEFAULT_CAMERA_SNS = {"左臂": "347423025070", "右臂": "348423023663"}


def resolve_camera_sn(name, index):
    """优先使用 config.env 中确实在线的 SN，否则回退到当前接入的左右臂相机 SN。"""
    try:
        online = {d.get_serial_number() for d in rs.context().query_devices()}
    except Exception:
        online = set()
    configured = get_camera_sn(index, DEFAULT_CAMERA_SNS[name])
    if online and configured in online:
        return configured
    return DEFAULT_CAMERA_SNS[name]


ARMS = [("左臂", get_robot1_ip()), ("右臂", get_robot2_ip())]
CAMERAS = [("左臂", resolve_camera_sn("左臂", 0)), ("右臂", resolve_camera_sn("右臂", 1))]
PORT = get_robot_port()
JOINT_NAMES = ["关节 1（基座回转）", "关节 2（大臂）", "关节 3（小臂）",
               "关节 4（前臂回转）", "关节 5（腕俯仰）", "关节 6（腕回转）"]
FLOW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arm_flows")
FONT = "Noto Sans CJK SC"
CAM_W, CAM_H, CAM_FPS = 640, 480, 15


class ArmWorker(threading.Thread):
    """单线程顺序轮询两臂 + 执行 UI 下发的动作命令（SDK 非线程安全）。"""

    def __init__(self, shared, cmd_q, stop_evt, interval):
        super().__init__(daemon=True)
        self.shared = shared
        self.cmd_q = cmd_q
        self.stop_evt = stop_evt
        self.interval = interval

    def run(self):
        arms = {}
        for name, ip in ARMS:
            try:
                arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
                arm.rm_create_robot_arm(ip, PORT)
                hi = arm.rm_algo_get_joint_max_limit()
                lo = arm.rm_algo_get_joint_min_limit()
                arms[name] = {"arm": arm, "lo": lo, "hi": hi}
            except Exception as exc:
                self.shared[name] = {"error": str(exc)}
        while not self.stop_evt.is_set():
            try:
                cmd = self.cmd_q.get_nowait()
                self.execute(cmd, arms)
                self.cmd_q.task_done()
            except queue.Empty:
                pass
            for name, info in arms.items():
                try:
                    code, state = info["arm"].rm_get_current_arm_state()
                    if code == 0:
                        j = list(state["joint"])
                        pose = list(state["pose"])
                        lo, hi = info["lo"], info["hi"]
                        margins = [min(v - low, high_v - v) for v, low, high_v in zip(j, lo, hi)]
                        self.shared[name] = {"joint": j, "pose": pose, "margin": margins,
                                             "lo": lo, "hi": hi, "ts": time.time()}
                    else:
                        self.shared[name] = {"error": f"读取失败 code={code}"}
                except Exception as exc:
                    self.shared[name] = {"error": str(exc)}
            time.sleep(self.interval / 1000.0)

    def check_limit(self, name, joints, arms):
        if name not in arms:
            return f"{name} 未连接"
        lo, hi = arms[name]["lo"], arms[name]["hi"]
        for i, (v, low, high_v) in enumerate(zip(joints, lo, hi)):
            if not (low <= v <= high_v):
                return f"{name} 关节{i+1} {v:.1f}° 超出限位 [{low:.0f},{high_v:.0f}]"
        return None

    def move(self, name, joints, v, arms):
        err = self.check_limit(name, joints, arms)
        if err:
            self.shared["cmd_status"] = f"拒绝: {err}"
            return False
        try:
            ret = arms[name]["arm"].rm_movej(list(joints), v=v, r=0, connect=0, block=1)
            self.shared["cmd_status"] = f"{name} 下发(v={v})返回={ret}"
            return ret == 0
        except Exception as exc:
            self.shared["cmd_status"] = f"{name} 下发异常: {exc}"
            return False

    def execute(self, cmd, arms):
        kind = cmd.get("type")
        v = cmd.get("v", 10)
        if kind == "movej":
            for name, joints in cmd["targets"].items():
                if joints is not None and not self.move(name, joints, v, arms):
                    return
        elif kind == "play":
            steps = cmd["steps"]
            pause = cmd.get("pause", 0.3)
            for idx, step in enumerate(steps):
                self.shared["cmd_status"] = f"回放 {idx+1}/{len(steps)}: {step.get('name','')}"
                for name, joints in step["targets"].items():
                    if joints is not None and not self.move(name, joints, v, arms):
                        self.shared["cmd_status"] = f"回放中止于第 {idx+1} 步"
                        return
                time.sleep(pause)
            self.shared["cmd_status"] = f"回放完成，共 {len(steps)} 步"


class CameraWorker(threading.Thread):
    """单线程顺序读取左右臂彩色流，写入 shared['cam_左臂'/'cam_右臂']。"""

    def __init__(self, shared, stop_evt):
        super().__init__(daemon=True)
        self.shared = shared
        self.stop_evt = stop_evt

    def run(self):
        pipelines = []
        for name, serial in CAMERAS:
            try:
                p = rs.pipeline()
                cfg = rs.config()
                cfg.enable_device(serial)
                cfg.enable_stream(rs.stream.color, CAM_W, CAM_H, rs.format.bgr8, CAM_FPS)
                p.start(cfg)
                pipelines.append((name, p))
                self.shared[f"cam_{name}_status"] = "OK"
            except Exception as exc:
                self.shared[f"cam_{name}_status"] = f"失败: {exc}"
        while not self.stop_evt.is_set():
            for name, p in pipelines:
                try:
                    frames = p.wait_for_frames(timeout_ms=3000)
                    color = frames.get_color_frame()
                    if color:
                        self.shared[f"cam_{name}"] = np.asanyarray(color.get_data()).copy()
                except RuntimeError:
                    pass
                except Exception as exc:
                    self.shared[f"cam_{name}_status"] = f"异常: {exc}"
            time.sleep(0.01)
        for _, p in pipelines:
            try:
                p.stop()
            except Exception:
                pass


class Dashboard(QMainWindow):
    def __init__(self, shared, cmd_q, interval):
        super().__init__()
        self.shared = shared
        self.cmd_q = cmd_q
        self.interval = interval
        self.flow_steps = []
        os.makedirs(FLOW_DIR, exist_ok=True)

        self.setWindowTitle("双臂关节实时工作台")
        self.setGeometry(360, 20, 1020, 1020)
        self.setStyleSheet(
            "QMainWindow, QWidget { background:#1e1e1e; color:#dddddd; font-family:'Noto Sans CJK SC'; }"
            "QGroupBox { color:#4fc3f7; font-weight:bold; border:1px solid #3a3a3a; border-radius:4px; margin-top:8px; }"
            "QGroupBox::title { subcontrol-origin:margin; left:10px; }"
            "QLabel { font-family:'Noto Sans CJK SC'; }"
            "QLineEdit { background:#3c3c3c; color:#ffffff; border:1px solid #555; border-radius:3px; padding:2px; }"
            "QPushButton { background:#37474f; color:#ffffff; border:none; border-radius:3px; padding:4px 10px; }"
            "QPushButton:hover { background:#455a64; }"
            "QComboBox { background:#3c3c3c; color:#ffffff; border:1px solid #555; border-radius:3px; padding:2px; }"
            "QListWidget { background:#1b1b1b; color:#dddddd; border:1px solid #3a3a3a; }"
        )

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        title = QLabel("REALMAN RM75 双臂关节实时工作台")
        title.setFont(QFont(FONT, 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        root.addWidget(title)
        sub = QLabel(f"左臂 {ARMS[0][1]}  |  右臂 {ARMS[1][1]}  |  实时刷新 + 关节下发 + 动作流程 + 双相机")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("color:#9aa0a6;")
        root.addWidget(sub)

        # 速度控制条
        spd = QHBoxLayout()
        spd.addWidget(QLabel("运动速度% (1~100，用于关节下发与回放):"))
        self.speed_edit = QLineEdit("15")
        self.speed_edit.setFixedWidth(60)
        spd.addWidget(self.speed_edit)
        spd.addStretch()
        root.addLayout(spd)

        arm_row = QHBoxLayout()
        self.panels = {}
        for name, ip in ARMS:
            panel = self.build_arm_panel(name, ip)
            self.panels[name] = panel
            arm_row.addWidget(panel["box"])
        root.addLayout(arm_row)

        self.build_flow_panel(root)

        # 双相机画面区（放在控制下方）
        cam_box = QGroupBox(" 左右臂相机实时画面 ")
        cam_box.setStyleSheet("QGroupBox { color:#81c784; font-weight:bold; border:1px solid #3a3a3a; border-radius:4px; margin-top:8px; }"
                              "QGroupBox::title { subcontrol-origin:margin; left:10px; }")
        cam_lay = QHBoxLayout(cam_box)
        self.cam_labels = {}
        for name, serial in CAMERAS:
            cell = QVBoxLayout()
            t = QLabel(f"{name}相机 ({serial})")
            t.setAlignment(Qt.AlignCenter)
            t.setStyleSheet("color:#4fc3f7;")
            cell.addWidget(t)
            lbl = QLabel("连接中...")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumSize(460, 260)
            lbl.setStyleSheet("background:#000; color:#666;")
            cell.addWidget(lbl)
            self.cam_labels[name] = lbl
            cam_lay.addLayout(cell)
        root.addWidget(cam_box)

        self.cmd_status = QLabel("就绪")
        self.cmd_status.setStyleSheet("color:#66bb6a;")
        root.addWidget(self.cmd_status)
        hint = QLabel("余量 < 15° 标红提醒  |  关闭窗口退出")
        hint.setStyleSheet("color:#9aa0a6;")
        root.addWidget(hint)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(interval)
        self.refresh()

    def get_speed(self, default=15):
        try:
            return max(1, min(100, int(self.speed_edit.text().strip())))
        except ValueError:
            return default

    def build_arm_panel(self, name, ip):
        box = QGroupBox(f" {name}  ({ip}) ")
        lay = QVBoxLayout(box)
        status = QLabel("连接中...")
        status.setStyleSheet("color:#ffd54f;")
        lay.addWidget(status)

        hdr = QHBoxLayout()
        for txt, w in [("关节", 150), ("当前°", 70), ("限位位置", 90), ("余量°", 50), ("目标°输入", 65)]:
            l = QLabel(txt); l.setFixedWidth(w)
            l.setStyleSheet("color:#9aa0a6; font-weight:bold;")
            hdr.addWidget(l)
        lay.addLayout(hdr)

        rows = []
        for jname in JOINT_NAMES:
            row = QHBoxLayout()
            lbl = QLabel(jname); lbl.setFixedWidth(150)
            val = QLabel("--.-°"); val.setFixedWidth(70); val.setStyleSheet("color:#ffffff; font-weight:bold;")
            bar = QProgressBar(); bar.setFixedWidth(90); bar.setRange(0, 100); bar.setTextVisible(False)
            margin = QLabel("--°"); margin.setFixedWidth(50); margin.setStyleSheet("color:#9aa0a6;")
            entry = QLineEdit(); entry.setFixedWidth(65)
            for w in (lbl, val, bar, margin, entry):
                row.addWidget(w)
            lay.addLayout(row)
            rows.append({"val": val, "bar": bar, "margin": margin, "entry": entry})

        btns = QHBoxLayout()
        b_fill = QPushButton("读取当前到输入框")
        b_fill.clicked.connect(lambda: self.fill_inputs(name))
        b_send = QPushButton("下发关节角")
        b_send.setStyleSheet("background:#1565c0; color:#ffffff; font-weight:bold;")
        b_send.clicked.connect(lambda: self.send_joints(name))
        btns.addWidget(b_fill); btns.addWidget(b_send)
        lay.addLayout(btns)

        pose = QLabel("TCP 位姿:\n--")
        pose.setStyleSheet("color:#b0bec5;")
        lay.addWidget(pose)
        lay.addStretch()
        return {"box": box, "status": status, "rows": rows, "pose": pose}

    def build_flow_panel(self, root):
        box = QGroupBox(" 动作流程（自定义名称 · 保存 / 回放） ")
        box.setStyleSheet("QGroupBox { color:#81c784; font-weight:bold; border:1px solid #3a3a3a; border-radius:4px; margin-top:8px; }"
                          "QGroupBox::title { subcontrol-origin:margin; left:10px; }")
        lay = QVBoxLayout(box)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("流程名称:"))
        self.flow_name = QLineEdit(); self.flow_name.setFixedWidth(180)
        r1.addWidget(self.flow_name)
        self.step_no_lbl = QLabel("步骤 0"); self.step_no_lbl.setStyleSheet("color:#ffd54f;")
        r1.addWidget(self.step_no_lbl)
        b_rec = QPushButton("记录当前双臂姿态为一步")
        b_rec.setStyleSheet("background:#2e7d32; color:#ffffff; font-weight:bold;")
        b_rec.clicked.connect(self.record_step)
        b_save = QPushButton("保存流程")
        b_save.setStyleSheet("background:#00695c; color:#ffffff; font-weight:bold;")
        b_save.clicked.connect(self.save_flow)
        b_clr = QPushButton("清空步骤")
        b_clr.clicked.connect(self.clear_steps)
        for b in (b_rec, b_save, b_clr):
            r1.addWidget(b)
        r1.addStretch()
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("已保存流程:"))
        self.flow_combo = QComboBox(); self.flow_combo.setFixedWidth(200)
        r2.addWidget(self.flow_combo)
        b_load = QPushButton("加载"); b_load.clicked.connect(self.load_flow)
        b_play = QPushButton("▶ 回放")
        b_play.setStyleSheet("background:#c62828; color:#ffffff; font-weight:bold;")
        b_play.clicked.connect(self.play_flow)
        b_del = QPushButton("删除"); b_del.clicked.connect(self.delete_flow)
        r2.addWidget(b_load); r2.addWidget(b_play); r2.addWidget(b_del)
        r2.addStretch()
        lay.addLayout(r2)

        self.step_list = QListWidget()
        self.step_list.setMaximumHeight(90)
        lay.addWidget(self.step_list)
        root.addWidget(box)
        self.refresh_flow_list()

    def fill_inputs(self, name):
        data = self.shared.get(name)
        if not data or "joint" not in data:
            QMessageBox.warning(self, "提示", f"{name} 暂无数据")
            return
        for i, row in enumerate(self.panels[name]["rows"]):
            row["entry"].setText(f"{data['joint'][i]:.1f}")

    def send_joints(self, name):
        data = self.shared.get(name)
        if not data or "lo" not in data:
            QMessageBox.warning(self, "提示", f"{name} 未连接")
            return
        vals = []
        for i, row in enumerate(self.panels[name]["rows"]):
            txt = row["entry"].text().strip()
            if not txt:
                QMessageBox.warning(self, "输入错误", f"{name} 请填写全部 6 个关节角度")
                return
            try:
                vals.append(float(txt))
            except ValueError:
                QMessageBox.warning(self, "输入错误", f"{name} 关节{i+1} 不是有效数字")
                return
        lo, hi = data["lo"], data["hi"]
        for i, (v, low, high_v) in enumerate(zip(vals, lo, hi)):
            if not (low <= v <= high_v):
                QMessageBox.warning(self, "超出限位", f"{name} 关节{i+1} {v:.1f}° 超出 [{low:.0f},{high_v:.0f}]")
                return
        v = self.get_speed()
        self.cmd_q.put({"type": "movej", "targets": {name: vals}, "v": v})
        self.shared["cmd_status"] = f"已下发 {name} 关节角 (速度 {v}%)..."

    def current_targets(self):
        targets = {}
        for name, _ in ARMS:
            d = self.shared.get(name)
            if d and "joint" in d:
                targets[name] = [round(float(v), 2) for v in d["joint"]]
        return targets

    def step_desc(self, step):
        return step.get("name", "步骤") + "  " + " | ".join(
            f"{n}:{[round(v) for v in j]}" for n, j in step["targets"].items())

    def record_step(self):
        targets = self.current_targets()
        if not targets:
            QMessageBox.warning(self, "提示", "机械臂暂无数据")
            return
        extra = self.flow_name.text().strip()
        label = f"步骤 {len(self.flow_steps)+1}" + (f" · {extra}" if extra else "")
        step = {"name": label, "targets": targets}
        self.flow_steps.append(step)
        self.step_no_lbl.setText(f"步骤 {len(self.flow_steps)}")
        self.step_list.addItem(self.step_desc(step))

    def clear_steps(self):
        self.flow_steps.clear()
        self.step_list.clear()
        self.step_no_lbl.setText("步骤 0")

    def safe_filename(self, name):
        return "".join(c for c in name if c.isalnum() or c in "-_ ").strip() or "未命名流程"

    def flow_path(self, name):
        return os.path.join(FLOW_DIR, self.safe_filename(name) + ".json")

    def save_flow(self):
        name = self.flow_name.text().strip() or "未命名流程"
        if not self.flow_steps:
            QMessageBox.warning(self, "提示", "请先记录至少一个姿态步骤")
            return
        path = self.flow_path(name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"name": name, "steps": self.flow_steps}, f, ensure_ascii=False, indent=2)
        self.refresh_flow_list()
        self.flow_combo.setCurrentText(name)
        self.shared["cmd_status"] = f"已保存流程「{name}」({len(self.flow_steps)} 步) -> {path}"

    def refresh_flow_list(self):
        files = sorted(f for f in os.listdir(FLOW_DIR) if f.endswith(".json"))
        self.flow_combo.clear()
        self.flow_combo.addItems([os.path.splitext(f)[0] for f in files])

    def load_flow(self):
        name = self.flow_combo.currentText().strip()
        if not name:
            return
        path = self.flow_path(name)
        if not os.path.exists(path):
            QMessageBox.warning(self, "提示", f"找不到流程: {name}")
            return
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.flow_name.setText(data.get("name", name))
        self.clear_steps()
        for step in data["steps"]:
            self.flow_steps.append(step)
            self.step_list.addItem(self.step_desc(step))
        self.step_no_lbl.setText(f"步骤 {len(self.flow_steps)}")
        self.shared["cmd_status"] = f"已加载流程「{name}」({len(self.flow_steps)} 步)"

    def play_flow(self):
        name = self.flow_name.text().strip()
        steps = self.flow_steps
        if name and not steps:
            path = self.flow_path(name)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    steps = json.load(f)["steps"]
        if not steps:
            QMessageBox.warning(self, "提示", "没有可回放的步骤（请先记录或加载流程）")
            return
        v = self.get_speed()
        self.cmd_q.put({"type": "play", "steps": steps, "v": v, "pause": 0.3})
        self.shared["cmd_status"] = f"开始回放「{name or '当前步骤'}」({len(steps)} 步, v={v})..."

    def delete_flow(self):
        name = self.flow_combo.currentText().strip()
        if not name:
            return
        path = self.flow_path(name)
        if os.path.exists(path):
            os.remove(path)
            self.refresh_flow_list()
            self.shared["cmd_status"] = f"已删除流程「{name}」"

    def refresh(self):
        for name, ip in ARMS:
            panel = self.panels[name]
            data = self.shared.get(name)
            if not data:
                panel["status"].setText("等待数据...")
                panel["status"].setStyleSheet("color:#ffd54f;")
            elif "error" in data:
                panel["status"].setText(f"连接异常: {data['error']}")
                panel["status"].setStyleSheet("color:#ef5350;")
            else:
                panel["status"].setText("● 在线  (实时)")
                panel["status"].setStyleSheet("color:#66bb6a;")
                j = data["joint"]
                lo, hi = data["lo"], data["hi"]
                margins = data["margin"]
                for i, row in enumerate(panel["rows"]):
                    v, m = j[i], margins[i]
                    row["val"].setText(f"{v:7.1f}°")
                    pct = (v - lo[i]) / max(1e-6, (hi[i] - lo[i])) * 100
                    row["bar"].setValue(int(max(0, min(100, pct))))
                    row["margin"].setText(f"{m:.0f}°")
                    if m < 15:
                        row["val"].setStyleSheet("color:#ef5350; font-weight:bold;")
                        row["margin"].setStyleSheet("color:#ef5350;")
                    elif m < 30:
                        row["val"].setStyleSheet("color:#ffd54f; font-weight:bold;")
                        row["margin"].setStyleSheet("color:#ffd54f;")
                    else:
                        row["val"].setStyleSheet("color:#ffffff; font-weight:bold;")
                        row["margin"].setStyleSheet("color:#9aa0a6;")
                pose = data["pose"]
                panel["pose"].setText("TCP 位姿 [x,y,z,rx,ry,rz]:\n"
                                      f"[{pose[0]:.4f}, {pose[1]:.4f}, {pose[2]:.4f},\n"
                                      f" {pose[3]:.3f}, {pose[4]:.3f}, {pose[5]:.3f}]")

        # 相机画面
        for name, serial in CAMERAS:
            lbl = self.cam_labels[name]
            arr = self.shared.get(f"cam_{name}")
            if arr is not None:
                rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
                lbl.setPixmap(QPixmap.fromImage(qimg).scaled(
                    lbl.width(), lbl.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            else:
                st = self.shared.get(f"cam_{name}_status", "连接中...")
                lbl.setText(st)

        self.cmd_status.setText(self.shared.get("cmd_status", "就绪"))


def main():
    parser = argparse.ArgumentParser(description="双臂关节实时工作台")
    parser.add_argument("--interval", type=int, default=150, help="界面刷新间隔(ms，默认 150)")
    args = parser.parse_args()

    shared = {}
    cmd_q = queue.Queue()
    stop_evt = threading.Event()
    worker = ArmWorker(shared, cmd_q, stop_evt, args.interval)
    cam_worker = CameraWorker(shared, stop_evt)
    worker.start()
    cam_worker.start()

    app = QApplication([])
    app.setFont(QFont(FONT, 9))
    win = Dashboard(shared, cmd_q, args.interval)
    win.show()
    try:
        app.exec()
    finally:
        stop_evt.set()
        print("工作台已关闭", flush=True)


if __name__ == "__main__":
    main()
