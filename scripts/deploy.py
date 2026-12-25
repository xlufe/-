#!/usr/bin/env python3
"""机器人工作台一键部署 / 环境检查脚本。

面向同型号机器人（Linux x86_64 / ARM64）的离线搬迁场景：
    python3 scripts/deploy.py --check           # 检查依赖、配置、SDK、模型、数据
    python3 scripts/deploy.py --install-deps    # 安装 Python 依赖（优先 uv）
    python3 scripts/deploy.py --sdk             # 补齐 RealMan Linux 原生库 libapi_c.so
    python3 scripts/deploy.py --udev-print      # 生成串口别名 udev 规则（预览）
    python3 scripts/deploy.py --udev            # 安装 udev 规则（需 sudo）
    python3 scripts/deploy.py --smoke-test      # 模拟模式启动自检（不连硬件）
    python3 scripts/deploy.py --all             # 配置 + 依赖 + SDK + 自检
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_ENV = ROOT / "config.env"
CONFIG_EXAMPLE = ROOT / "config.env.example"
LIB_TARGET_DIR = ROOT / "src" / "arm_sdk" / "libs"
VENV_DIR = ROOT / ".venv"
SERIAL_ALIASES = ("body", "hand", "power", "neck")


def log(msg: str, level: str = "INFO") -> None:
    print(f"[{level}] {msg}", flush=True)


def run(cmd: list[str], *, check: bool = False, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, check=check, text=True, capture_output=capture)


def python_executable() -> str:
    override = os.getenv("DEPLOY_PYTHON")
    if override:
        return override
    venv_py = VENV_DIR / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def read_env() -> dict[str, str]:
    """读取 config.env（不覆盖已有进程环境变量）。"""
    env = os.environ.copy()
    path = CONFIG_ENV if CONFIG_ENV.exists() else CONFIG_EXAMPLE
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key and key not in env:
                env[key] = value.strip()
    return env


def ensure_config() -> bool:
    if CONFIG_ENV.exists():
        log(f"config.env 已存在：{CONFIG_ENV}")
        return True
    if not CONFIG_EXAMPLE.exists():
        log("缺少 config.env 与 config.env.example", "ERROR")
        return False
    shutil.copy2(CONFIG_EXAMPLE, CONFIG_ENV)
    log(f"已从模板生成 {CONFIG_ENV}，请按新机器人实际 IP/串口/相机 SN 修改")
    return True


def check_environment() -> list[str]:
    issues: list[str] = []
    print("=" * 60)
    print("机器人工作台部署环境检查")
    print("=" * 60)
    log(f"项目目录: {ROOT}")
    log(f"系统/架构: {platform.system()} {platform.machine()}")
    log(f"Python: {sys.version.split()[0]} (要求 >= 3.12)")
    if sys.version_info < (3, 12):
        issues.append("Python 版本低于 3.12")

    if VENV_DIR.exists():
        log(f"虚拟环境: {VENV_DIR}")
    else:
        issues.append("未创建 .venv，请先执行 --install-deps")

    if CONFIG_ENV.exists():
        log(f"配置文件: {CONFIG_ENV}")
    else:
        issues.append("缺少 config.env，请执行 --all 或手工复制 config.env.example")

    env = read_env()
    log(f"机械臂 IP: Robot1={env.get('ROBOT1_IP')}  Robot2={env.get('ROBOT2_IP')}")
    log(f"移动底盘: {env.get('MOVE_CONTROLLER_HOST')}:{env.get('MOVE_CONTROLLER_PORT')}")
    log(f"运行模式: RUN_MODE={env.get('RUN_MODE')}  SIMULATION_MODE={env.get('SIMULATION_MODE')}")

    # RealMan 原生库
    arch_dir = "linux_x86" if platform.machine() == "x86_64" else "linux_arm"
    lib_path = LIB_TARGET_DIR / arch_dir / "libapi_c.so"
    if platform.system() == "Linux":
        if lib_path.exists():
            log(f"RealMan SDK 库: {lib_path}")
        else:
            issues.append(f"缺少 {lib_path}，请执行 --sdk 或安装 Robotic_Arm 包后拷贝")
    for alias in SERIAL_ALIASES:
        target = Path("/dev") / alias
        if target.exists():
            log(f"串口别名: {target}")
        else:
            log(f"串口别名缺失: {target}（可用 --udev 生成，或调整 config.env 中的串口号）")

    # 模型 / 数据
    for key in ("YOLO_MODEL_PATH", "SAM_MODEL_PATH"):
        model = env.get(key, "")
        if not model:
            continue
        p = Path(model)
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            log(f"{key}: {p}")
        else:
            issues.append(f"模型缺失 ({key}): {p}（视觉功能需要，模拟模式可忽略）")

    kws_dir = ROOT / "models" / "kws"
    if kws_dir.exists():
        log(f"KWS 模型目录: {kws_dir}")
    else:
        log("KWS 模型目录不存在（语音唤醒功能需要，可运行 scripts/download_kws_model.sh）")

    for data_file in ("data/actions_library.json", "data/tasks", "data/skills"):
        p = ROOT / data_file
        log(f"数据 {data_file}: {'存在' if p.exists() else '缺失（将自动创建或使用默认）'}")

    print("-" * 60)
    if issues:
        log(f"发现 {len(issues)} 项待处理：", "WARN")
        for item in issues:
            log(f"  - {item}", "WARN")
    else:
        log("环境检查通过")
    return issues


def install_deps() -> bool:
    uv = shutil.which("uv")
    if uv:
        log("使用 uv 安装依赖（锁定 uv.lock）")
        result = run([uv, "sync", "--frozen"])
        if result.returncode == 0:
            return True
        log("uv sync --frozen 失败，尝试 uv sync", "WARN")
        return run([uv, "sync"]).returncode == 0

    log("未找到 uv，使用 venv + pip 安装 requirements.txt")
    if not VENV_DIR.exists():
        run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)
    py = python_executable()
    return run([py, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")]).returncode == 0


def install_sdk_lib() -> bool:
    """从已安装的 Robotic_Arm 包中补齐 src/arm_sdk/libs 下的 Linux 原生库。"""
    if platform.system() != "Linux":
        log("非 Linux 系统，跳过 libapi_c.so 安装")
        return True
    arch_dir = "linux_x86" if platform.machine() == "x86_64" else "linux_arm"
    target_dir = LIB_TARGET_DIR / arch_dir
    target = target_dir / "libapi_c.so"
    if target.exists():
        log(f"SDK 库已存在: {target}")
        return True

    py = python_executable()
    candidates = [
        VENV_DIR / "lib" / "python3.12" / "site-packages" / "Robotic_Arm" / "libs" / arch_dir / "libapi_c.so",
    ]
    probe = run(
        [py, "-c", "import Robotic_Arm, os; print(os.path.dirname(Robotic_Arm.__file__))"],
        capture=True,
    )
    if probe.returncode == 0:
        pkg_dir = Path(probe.stdout.strip())
        candidates.insert(0, pkg_dir / "libs" / arch_dir / "libapi_c.so")

    source = next((c for c in candidates if c.exists()), None)
    if source is None:
        log("未找到 libapi_c.so：请先安装依赖（robotic-arm），或手动放置到 " + str(target_dir), "ERROR")
        return False
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    log(f"已复制 SDK 库: {source} -> {target}")
    return True


def collect_serial_devices() -> list[dict[str, str]]:
    """枚举当前 USB 串口设备及其 udev 属性。"""
    devices = []
    dev_root = Path("/dev")
    for p in sorted(dev_root.glob("ttyUSB*")) + sorted(dev_root.glob("ttyACM*")):
        name = p.name
        info = run(["udevadm", "info", "--query=property", "--name", f"/dev/{name}"], capture=True)
        if info.returncode != 0:
            continue
        props = dict(
            line.split("=", 1)
            for line in info.stdout.splitlines()
            if "=" in line
        )
        devices.append({
            "dev": name,
            "vendor": props.get("ID_VENDOR_ID", ""),
            "product": props.get("ID_PRODUCT_ID", ""),
            "serial": props.get("ID_SERIAL_SHORT", ""),
            "devpath": props.get("DEVPATH", ""),
        })
    return devices


def generate_udev_rules() -> str:
    env = read_env()
    alias_keys = (
        ("body", "BODY_SERIAL_PORT"),
        ("hand", "KUAIHUANSHOU_SERIAL_PORT"),
        ("power", "RELAY_SERIAL_PORT"),
        ("neck", "PWM_NECK_SERIAL_PORT"),
    )
    devices = collect_serial_devices()
    lines = [
        "# 机器人工作台串口别名规则（由 scripts/deploy.py 生成）",
        "# 安装：sudo cp 99-robot-serial.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger",
        "",
    ]
    for alias, key in alias_keys:
        dev = Path(env.get(key, "")).name
        if not dev or dev.startswith("COM"):
            continue
        matched = next((d for d in devices if d["dev"] == dev), None)
        if matched and matched["vendor"] and matched["product"]:
            lines.append(
                f'SUBSYSTEM=="tty", ATTRS{{idVendor}}=="{matched["vendor"]}", '
                f'ATTRS{{idProduct}}=="{matched["product"]}", '
                f'SYMLINK+="{alias}"  # {dev} / SN={matched["serial"]}'
            )
        else:
            lines.append(
                f'# 未在机器上自动识别 {alias}（配置串口 {dev}），请填写实际 VID/PID：\n'
                f'# SUBSYSTEM=="tty", ATTRS{{idVendor}}=="XXXX", ATTRS{{idProduct}}=="YYYY", SYMLINK+="{alias}"'
            )
    return "\n".join(lines) + "\n"


def install_udev() -> bool:
    rules = generate_udev_rules()
    print(rules)
    if os.geteuid() != 0:
        log("安装 udev 规则需要 root 权限，请将上述内容保存为 /etc/udev/rules.d/99-robot-serial.rules 后执行:", "WARN")
        log("  sudo udevadm control --reload-rules && sudo udevadm trigger")
        return False
    rule_path = Path("/etc/udev/rules.d/99-robot-serial.rules")
    rule_path.write_text(rules, encoding="utf-8")
    run(["udevadm", "control", "--reload-rules"], check=True)
    run(["udevadm", "trigger"], check=True)
    log(f"已安装 udev 规则: {rule_path}（重新插拔串口后生效）")
    return True


def smoke_test(port: int = 18765) -> bool:
    py = python_executable()
    env = os.environ.copy()
    env["RUN_MODE"] = "server"
    log(f"启动模拟模式自检（端口 {port}，约 8 秒）...")
    proc = subprocess.Popen(
        [py, str(ROOT / "run.py"), "--simulation", "--port", str(port)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    started = False
    deadline = time.time() + 8
    output = []
    while time.time() < deadline and proc.poll() is None:
        line = proc.stdout.readline() if proc.stdout else ""
        if line:
            output.append(line.rstrip())
            if "WebSocket 服务已启动" in line:
                started = True
                break
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
    if started:
        log("模拟模式自检通过：WebSocket 服务正常启动")
        return True
    log("模拟模式自检未通过，最后输出：", "ERROR")
    for line in output[-20:]:
        print("  " + line)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="机器人工作台部署工具")
    parser.add_argument("--check", action="store_true", help="检查环境与依赖")
    parser.add_argument("--install-deps", action="store_true", help="安装 Python 依赖")
    parser.add_argument("--sdk", action="store_true", help="补齐 RealMan Linux 原生库")
    parser.add_argument("--udev", action="store_true", help="安装串口别名 udev 规则（需 root）")
    parser.add_argument("--udev-print", action="store_true", help="预览串口别名 udev 规则")
    parser.add_argument("--smoke-test", action="store_true", help="模拟模式启动自检")
    parser.add_argument("--port", type=int, default=18765, help="自检端口（默认 18765）")
    parser.add_argument("--all", action="store_true", help="一键完成：配置 + 依赖 + SDK + 自检")
    args = parser.parse_args()

    if not any((args.check, args.install_deps, args.sdk, args.udev, args.udev_print, args.smoke_test, args.all)):
        parser.print_help()
        return 0

    ok = True
    if args.all or args.install_deps:
        ok &= ensure_config()
    if args.all or args.install_deps:
        ok &= install_deps()
    if args.all or args.sdk:
        ok &= install_sdk_lib()
    if args.udev_print:
        print(generate_udev_rules())
    if args.udev:
        ok &= install_udev()
    if args.all or args.smoke_test:
        ok &= smoke_test(args.port)
    if args.check or args.all:
        issues = check_environment()
        if args.all:
            for item in issues:
                log(f"后续需手工处理: {item}", "WARN")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
