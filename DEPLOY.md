# 机器人工作台部署说明（README）

本目录是「机器人操作编排工作台」的**完整可移植部署包**，包含全部源代码、运行配置、动作/任务数据、视觉与语音模型、部署脚本及文档。拷贝到同型号机器人（RealMan RM75 双臂 + 升降平台 + 快换手 + ADP 吸液枪 + 夹爪 + RealSense 相机 + 颈部舵机）后，按本说明完成少量本机参数适配即可运行。

---

## 1. 部署包内容

| 目录/文件 | 说明 |
|---|---|
| `run.py` | 统一启动入口（GUI / WebSocket 服务） |
| `src/` | 全部 Python 源代码（核心、设备、机械臂 SDK 封装、视觉、AI、技能系统、GUI、WebSocket 服务等） |
| `scripts/` | 工具脚本与一键部署脚本 `scripts/deploy.py` |
| `config.env` | **当前工作台的完整运行配置**（含 API Key、IP、串口、相机序列号、手眼标定、示教位姿） |
| `config.env.example` | 配置模板（参数说明） |
| `config/`、`assets/` | 配置片段与参考音频等静态资源 |
| `data/` | 动作库、任务序列、技能库、示教/回归数据、采集数据 |
| `models/` | KWS 语音唤醒模型；YOLO/SAM 权重需按第 5 节放置 |
| `docs/`、`README.md`、`CLAUDE.md` | 接口文档、项目说明与开发指南 |
| `pyproject.toml`、`requirements.txt`、`uv.lock` | 依赖声明与锁定文件 |
| `DEPLOY.md` | 本文 |

> **安全提示**：`config.env` 中包含 `OPENAI_API_KEY` 等凭据。拷贝到其他机器人后请按需更换密钥，并控制文件权限（建议 `chmod 600 config.env`）。

---

## 2. 快速开始（同型号机器人、相同网络与硬件接线）

```bash
cd robot_llm_fork

# 1) 一键部署：生成/检查配置、安装依赖、补齐 RealMan 原生库、模拟模式自检
python3 scripts/deploy.py --all

# 2) 按新机器实际情况修改配置（IP / 串口 / 相机 SN / 标定）
nano config.env

# 3) 生成串口别名规则（需要 sudo，插拔串口后生效）
sudo python3 scripts/deploy.py --udev

# 4) 启动
.venv/bin/python run.py                        # WebSocket 服务（默认 8765 端口）
# 或
RUN_MODE=gui .venv/bin/python run.py           # PyQt6 图形界面
# 无硬件时先用模拟模式验证
RUN_MODE=server .venv/bin/python run.py --simulation
```

---

## 3. 一键部署脚本用法

`scripts/deploy.py` 可在创建虚拟环境之前用系统 `python3` 直接运行：

```bash
python3 scripts/deploy.py --check           # 检查 Python、依赖、配置、SDK、模型、串口别名
python3 scripts/deploy.py --install-deps    # 安装依赖（有 uv 时优先 uv sync --frozen）
python3 scripts/deploy.py --sdk             # 将 Robotic_Arm 包中的 libapi_c.so 复制到 src/arm_sdk/libs/
python3 scripts/deploy.py --udev-print      # 预览串口别名 udev 规则
python3 scripts/deploy.py --udev            # 安装 udev 规则（需 root）
python3 scripts/deploy.py --smoke-test      # 模拟模式启动 WebSocket 服务自检
python3 scripts/deploy.py --all             # 配置 + 依赖 + SDK + 自检（一次完成）
```

依赖安装在项目 `.venv`；若使用自建虚拟环境，可通过 `DEPLOY_PYTHON=/path/to/python` 指定解释器。

---

## 4. 新机器人必须核对的配置项

所有参数集中在 `config.env`（`override=False`，进程环境变量优先级更高）。部署包已附带当前工作台的可用配置，若新机器人网络/接线不同，按下列清单调整：

| 配置项 | 说明 |
|---|---|
| `ROBOT1_IP` / `ROBOT2_IP` / `ROBOT1_PORT` / `ROBOT2_PORT` | 左右臂 IP（当前：Robot1 左臂 `192.168.3.19`、Robot2 右臂 `192.168.3.18`，端口 `8080`） |
| `ROBOT1_INITIAL_POSE` / `ROBOT2_INITIAL_POSE` / `INITIAL_POSE` | 机械臂初始姿态 |
| `MOVE_CONTROLLER_HOST` / `MOVE_CONTROLLER_PORT` | 移动底盘控制服务（当前 `192.168.3.216:12345`） |
| `BODY_SERIAL_PORT`、`KUAIHUANSHOU_SERIAL_PORT`、`ADP_SERIAL_PORT`、`RELAY_SERIAL_PORT`、`PWM_NECK_*` | 串口设备（可使用 `/dev/body`、`/dev/hand`、`/dev/power`、`/dev/neck` 别名，或真实 `/dev/ttyUSB*`） |
| `CAMERA_PROVIDER` | `realsense` 或 `webcam` |
| `REALSENSE_DEVICE_SN` / `REALSENSE_DEVICE_NAMES` | RealSense 序列号与名称（一一对应，逗号分隔）；新相机执行 `rs-enumerate-devices` 获取 SN |
| `WEBCAM_DEVICE_INDEXES` / `WEBCAM_DEVICE_NAMES` | USB 摄像头索引与名称 |
| `VISION_ROTATION_MATRIX` / `VISION_TRANSLATION_VECTOR` / `VISION_GRIPPER_OFFSET` | 手眼标定外参（换相机或重新装配后必须重新标定） |
| `GUN1_*`、`GUN2_*`、`PLACE_*` 等 | 枪头/放置示教位姿 |
| `MINICPM_GATEWAY_HOST` / `MINICPM_GATEWAY_PORT` | MiniCPM 网关地址 |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` | LLM 服务凭据 |
| `RUN_MODE` / `SIMULATION_MODE` | `server` 或 `gui`；模拟模式不连硬件 |

> `config/fragments/*.toml` 为配套配置片段，当前运行时不读取（统一以 `config.env` 为准），但迁移设备时应同步核对，避免后续启用时产生分歧。

---

## 5. 原生库与模型文件

### 5.1 RealMan 机械臂原生库（硬件模式必需）

`src/arm_sdk/rm_ctypes_wrap.py` 在 Linux 下按架构查找：
- x86_64：`src/arm_sdk/libs/linux_x86/libapi_c.so`
- ARM64：`src/arm_sdk/libs/linux_arm/libapi_c.so`

执行 `python3 scripts/deploy.py --sdk` 会自动从已安装的 `robotic-arm` 包中复制对应库到上述目录。若机械臂 SDK 版本更新，请同步替换该 `.so` 文件。

### 5.2 视觉模型（视觉抓取功能需要）

`config.env` 中指定：
- `YOLO_MODEL_PATH=models/best.pt`
- `SAM_MODEL_PATH=models/sam2.1_l.pt`

将训练好的权重放到 `models/` 下（这两类权重文件体积大、按 `.gitignore` 不随代码分发）。若新机器人使用同一模型，从原机器拷贝即可；若路径不同，直接修改 `config.env` 中的路径。

### 5.3 语音唤醒模型（可选）

`models/kws/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20/` 已随包提供。若需重新下载：

```bash
bash scripts/download_kws_model.sh
bash scripts/generate_kws_keywords.sh
```

---

## 6. 串口别名（udev）

`config.env` 默认使用 `/dev/body`、`/dev/hand`、`/dev/power`、`/dev/neck` 等稳定别名，避免 USB 插拔后 `/dev/ttyUSB*` 编号变化。

```bash
python3 scripts/deploy.py --udev-print   # 根据当前接入设备生成规则预览
sudo python3 scripts/deploy.py --udev    # 写入 /etc/udev/rules.d/99-robot-serial.rules 并重载
```

若规则中的 VID/PID 为占位符，请按 `udevadm info --query=property --name=/dev/ttyUSB0` 输出填写 `ID_VENDOR_ID` 与 `ID_PRODUCT_ID`，或直接把 `config.env` 中串口改成真实的 `/dev/ttyUSB*`。用户需属于 `dialout` 组：`sudo usermod -aG dialout $USER`（重新登录后生效）。

---

## 7. 数据迁移与路径可移植性

- `data/actions_library.json`：动作库；`data/tasks/*.task`：任务序列；`data/skills/`：技能库；`data/vision_stations/profiles.json`：视觉工位配置。部署包已包含当前工作台数据，可直接复用。
- `src/arm_sdk/position_config.txt`：偏移配置文件，运行时在源码目录内读写，请随包保留写权限。
- 运行时日志写入项目根 `log/`，调试图片写入 `pictures/`（或 `VISION_DEBUG_SAVE_DIR`），均相对项目根目录解析，不依赖固定安装路径。
- 源码中已消除 `/home/maic/`、`/home/ei/` 等硬编码绝对路径；轨迹目录可用环境变量 `TRAJECTORY_DIR` 覆盖，默认为 `src/actions/Path/`。

---

## 8. 启动与验证

```bash
# 无硬件验证（推荐先做）
RUN_MODE=server .venv/bin/python run.py --simulation --port 8765
# 另开终端测试 WebSocket：ws://<机器人IP>:8765

# 硬件模式
.venv/bin/python run.py                  # WebSocket 服务
RUN_MODE=gui .venv/bin/python run.py     # 图形界面
```

WebSocket 协议与前端指令见 `docs/websocket-api.md`；项目结构与功能说明见 `README.md` 与 `CLAUDE.md`。

---

## 9. 常见问题

| 现象 | 排查 |
|---|---|
| `RobotController SDK unavailable` | 未找到 `libapi_c.so`，执行 `python3 scripts/deploy.py --sdk` |
| 机械臂连接超时 | 检查 `ROBOT1_IP`/`ROBOT2_IP`、网线、端口 `8080`，以及 `ping` 是否通 |
| 串口打不开 / 权限不足 | 加入 `dialout` 组、执行 `--udev` 或改用真实 `/dev/ttyUSB*` |
| 视觉抓取报模型文件不存在 | 放置 `models/best.pt`、`models/sam2.1_l.pt` 或修正 `config.env` 路径 |
| 抓取位置偏移 | 重新做手眼标定，更新 `VISION_ROTATION_MATRIX` / `VISION_TRANSLATION_VECTOR` |
| GUI 模式无显示 | 无显示器环境请使用 `RUN_MODE=server` 或加 `--simulation` |
| `config.env` 修改不生效 | 环境变量优先级高于文件，检查 shell 是否已导出同名变量；程序启动后配置单例不会重载，需重启 |
