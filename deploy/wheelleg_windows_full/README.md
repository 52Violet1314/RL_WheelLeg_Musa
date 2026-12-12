# 37-body 五杆轮腿部署包（v50 + governor）

这是完整的 **37-body / 五杆** 模型，不是单连杆 VMC 简化模型。

- 物理：`wheelbipe_full_train.xml`（37 body、6 个 closed-chain、真实 STL 碰撞）
- 显示：`wheelbipeV14_2.xml`（完整 37 连杆可视化）
- 策略：`policy_v50.onnx`（30 → 6，v50_100 的 actor mean）
- 控制栈：`controller.py`（governor + 高度 PID/IK + 腿/轮映射 + 观测）
- 播放器：`play_full_cpu.py`（MuJoCo + ONNX Runtime）

**不需要 LQR。** 低层就是 RL 策略；高层是一个速度/yaw PI + 前馈环。

## 安装 / 运行（Windows）

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python play_full_cpu.py --vx 0.2 --yaw 0.0 --height 0.23
```

或直接双击：

- `run.bat`：0.2 m/s 直行
- `run_keyboard.bat`：WASD 控制（W/S 加减速度，A/D 左右 yaw，空格停，Q 退出）

常用命令：

```bat
python play_full_cpu.py --vx 0.1 --yaw 0.0
python play_full_cpu.py --vx 0.3 --yaw 0.4
python play_full_cpu.py --vx 0.2 --height 0.25
python play_full_cpu.py --headless --steps 600 --vx 0.2
python play_full_cpu.py --no-governor --vx 0.2   # 对比原始策略
```

## 信号链

```text
操作者 (vx, yaw, height)
  -> SpeedYawGovernor        PI + 前馈，输出给策略的 vx/yaw 指令
  -> ONNX policy             30 -> 6
  -> 腿/轮映射 + PD          4 个腿位置目标 + 2 个轮速目标 -> 力矩
  -> HeightController        高度 PID + 五杆 IK 前馈（腿长 s）
  -> 电机驱动
```

低层策略负责姿态、平衡、腿摆；governor 只改“给策略的指令”，
不直接改轮子，所以不会和腿姿态打架。

## 30 维观测（顺序必须一致）

| # | 内容 |
|---|---|
| 0–2 | `cmd_vx, 0, cmd_yaw` |
| 3 | `height_cmd * 5` |
| 4–6 | body angular velocity（3） |
| 7–9 | projected gravity（3） |
| 10–15 | 4 个腿关节角 + 2 个轮关节角 |
| 16–19 | 4 个腿关节速度 `* 0.1` |
| 20–21 | 2 个轮关节速度 `* 0.1` |
| 22–27 | 上一步动作（6） |
| 28–29 | 腿摆角误差（2） |

关节顺序：

```text
left_rear1, right_rear1, left_front1, right_front1, left_wheel, right_wheel
```

## 6 维动作

```text
a[0:4]  腿位置目标，缩放 0.5
a[4:6]  轮速目标，缩放 10 rad/s
```

腿目标分解：

```text
ang_l = 0.5 * (a[2] + a[0])
ang_r = 0.5 * (a[3] + a[1])
targets = [-s + ang_l, -s + ang_r, s + ang_l, s + ang_r]
```

其中 `s` 由高度控制器给出（腿长分量）。

## 控制参数

| 项目 | 值 |
|---|---|
| 控制频率 | 50 Hz（sim dt 0.005 × frame_skip 4） |
| 腿 PD | kp=60, kd=2, 限幅 ±20 N·m |
| 轮 PD | kd=0.2, 限幅 ±5.6 N·m |
| 气弹簧 | 15 N·m（rear2 关节） |
| 高度 | kp=5, ki=2, kd=1, i_clamp=0.08 |
| 速度环 | kp=1.0, ki=1.0, v_ff=1/1.45, 输出 −0.1–0.5 m/s |
| yaw 环 | kp=0.3, ki=5.0, yaw_ff=1.0, 输出 ±0.9 rad/s |

## 仿真验证（CPU MuJoCo，12 s，最后 2 s 统计）

| 指令 | 实测 | 腿摆 p95 | 备注 |
|---|---|---|---|
| vx 0.05 | 0.053 | 0.097 | 外推点 |
| vx 0.10 | 0.100 | 0.078 | |
| vx 0.20 | 0.196 | 0.077 | 12 s 横向漂移 2 cm |
| vx 0.30 | 0.293 | 0.075 | 横向漂移 6 cm |
| vx 0.40 | 0.379 | 0.098 | 横向漂移 8 cm |
| yaw ±0.3 | ∓0.297 / +0.299 | 0.076–0.080 | vx 保持 0.19–0.20 |
| yaw ±0.6 | ∓0.591 / +0.597 | 0.077–0.086 | vx 0.20–0.25 |
| yaw 0 | 0.002 | 0.077 | 12 s 航向漂移 0.02 rad |
| height 0.21 | 0.209 | 0.081 | |
| height 0.25 | 0.249 | 0.073 | |
| vx 0.3 + yaw 0.4 | 0.305 / 0.395 | 0.079 | |

速度/yaw 曲线见仓库根目录：

- `release/governor_speed.png`
- `release/governor_yaw.png`
- S 弯视频：`release/course_s_governor.mp4`

## 实机移植

只需要 `controller.py` + `policy_v50.onnx`：

```python
import numpy as np
import onnxruntime as ort
import controller as C

sess = ort.InferenceSession("policy_v50.onnx", providers=["CPUExecutionProvider"])
gov = C.SpeedYawGovernor(dt=0.02)
height = C.HeightController()

# 每 20 ms：
vxi, yawi = gov.step(vx_target, yaw_target, vx_meas, wz_meas)
obs = C.build_observation(
    vxi, yawi, height_target,
    quat, angvel, joint_pos, joint_vel, prev_action, leg_ang - trim,
)
a = sess.run(None, {"obs": obs[None, :]})[0][0]
s = height.step(height_target, height_meas, 0.02)
tau_leg = C.leg_torques(C.leg_targets(a, s), q_leg, dq_leg)
tau_wheel = C.wheel_torques(a, dq_wheel)
```

实机需要提供：

- IMU 四元数 + 角速度（建议 ≥ 200 Hz，控制环 50 Hz）
- 4 个腿关节角/角速度、2 个轮速
- 电机驱动、使能、急停、电流/电压/温度保护
- 气弹簧（15 N·m 等效；实机弹簧力曲线不同，需要再标定高度 PID）
- 腿摆角 trim：在标称站姿下测 `leg_angle - trim`

## 已知限制

- **原地旋转未解决**：vx=0 + yaw 指令仍会前向漂移 0.18–0.22 m/s；
  没有横向控制，不能像 v54 spin 模式那样锁位置。
- 速度 0.05 m/s 是训练范围外的外推点；实机建议先跑 0.1–0.4。
- 高度只验证了 0.21–0.25 m。
- 多点闭环（圆角方框）仍会冲出路线；直线、S 弯、yaw 已可靠。
- 仿真到实机有摩擦、间隙、IMU 延迟、气弹簧力曲线差异，必须实机再标定。
- ONNX 是确定性 actor mean；实机如果需要探索噪声，需要另导 stochastic 版本。
