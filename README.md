# Wheel-Leg RL on Moore Threads S4000

轮腿机器人强化学习训练栈，面向 **MUSA**（MTT S4000）。参考
[scutrobotlab/wheeled-legged_RL](https://github.com/scutrobotlab/wheeled-legged_RL)
的任务/奖励设计，但仿真后端从 Isaac Sim/Isaac Lab 换成 **MuJoCo Warp MUSA**，
因为 Isaac Sim 的 PhysX/OptiX 依赖 CUDA，无法在 S4000 上运行。

> ⚠️ **2026-12-09 更正**：`runs/best_policy.pt` / `play_best.mp4` 来自
> `wheelbipe_lqr.xml` 这个 **VMC 简化模型**，不能代表实机。全保真
> **37 刚体 + 6 球铰闭链**模型已经接入：
> `assets/wheelbipe/wheelbipe_full_train.xml` + `wheelleg_rl/full_env.py`。
> 旧策略/视频仅作历史参考，正在用 full model 重训。

## 技术栈

| 层 | 选择 | 说明 |
|---|---|---|
| GPU | MTT S4000 × 1（`musa:0`） | 驱动 5.2 / MUSA SDK 5.2，`mp_22` |
| 深度学习 | PyTorch 2.11 + torch_musa | 已预装，`torch.musa.is_available()=True` |
| 物理仿真 | [MuJoCo Warp MUSA](https://github.com/MooreThreads/mujoco_warp_musa) | MJWarp 3.6 的 MUSA 移植，基于 warp-musa 1.12 |
| 机器人模型 | `assets/wheelbipe/wheelbipe_lqr.xml` | 6 执行器：2 轮 + 2 髋 + 2 腿长 |
| 算法 | PPO (rsl_rl 风格) | 纯 PyTorch，跑在 torch-MUSA |

> MT Lambda-Sim 用于高保真 USD 场景、渲染和 Sim2Real 验证，不作为大规模
> 并行 PPO 的采样后端。

## 已验证（2026-12-09）

- `warp-musa 1.12.0` 在 S4000 / `mp_22` / 驱动 5.2 上编译并识别 `musa:0`
- `mujoco_warp 3.6.0` 跑通轮腿简化模型，1024 环境约 **10k env-steps/s**
- 单卡 1024 环境、24 步 rollout 时约 2.5–3 s/iteration
- `base_v1`（旧 base）149 次迭代：`rew≈570 / 存活≈300 步`
- `base_v2`（横滚补偿 + 更强腿长 PD + 课程）350 次迭代：
  `rew≈2059 / 存活≈838 步（16.8 s）`
- `base_v3`（速度奖励 + 大轮端残差）150 次迭代：
  `rew≈2743 / 存活≈968 步（19.4 s）`，这是当前 `runs/best_policy.pt`
- 在 0–0.3 m/s 指令下评估：100% 存活 300 步，速度误差约 0.2 m/s；
  超过 0.3 m/s 超出简化模型包线，会退化为站立
- 回放视频：[release/play_best.mp4](release/play_best.mp4)（GitHub）
  或 JupyterLab `runs/play_best.mp4`；500 控制步 / 10 s，CPU MuJoCo + OSMesa 无头渲染

## 全保真模型（正确版本）

`assets/wheelbipe/wheelbipe_full_train.xml` 由 `wheelbipeV14_2.xml` 生成：

- 37 刚体、43 qpos / 42 DoF、6 个 `<connect>` 闭链约束
- 8 执行器：2 轮 + 4 腿（rear1/front1）+ 2 云台
- 质量 23.30 kg；初始轮子 z=0.06017，闭链误差 <0.06 mm
- **五连杆碰撞**：rear1/rear2/front1–4/spring1–2 使用真实 STL 碰撞网格
  （20 个 collision mesh），不是单杆胶囊；机器人 geom 之间关闭自碰撞
- MJWarp `put_model` / `step` 实测通过（64 世界 20 步）
- 显示：`scripts/render_full.py` 使用 `wheelbipeV14_2.xml` 的完整
  37 连杆网格，回放 `runs/full_5bar.mp4`

动作/观测照 reference `Wheelbipe_V14_2_CFG` 和 `wheelbipe25_v3`：

- 动作 6 维：4 个腿部关节位置目标（rear1/front1，scale 0.5 rad）
  + 2 个轮速目标（scale 10 rad/s，max 100 rad/s）
- 腿部 PD：kp=60，kd=2，effort=40；轮子：kd=0.2，effort=5
- 观测 28 维：command 3 + height_cmd 1 + root_ang_vel_b 3 +
  projected_gravity_b 3 + joint_pos 6 + joint_vel_leg 4 +
  joint_vel_wheel 2 + actions 6

训练入口：

```bash
python -m wheelleg_rl.train --full --num-envs 256 --iterations 150 --exp full_v3
```

当前结果（full_v7 / model_350，512 envs，轮速前馈 + 低学习率续训）：

- 20 秒满回合，熵 2.3，无摔倒
- 指令 0.2 / 0.4 / 0.6 m/s → 实际 **0.09 / 0.31 / 0.55 m/s**
- 速度跟踪已经单调、可用，但仍偏低；yaw 与前进还有耦合
- 回放：[release/full_v7_5bar.mp4](release/full_v7_5bar.mp4)
- 权重：`release/full_v7_model_350.pt`

更早的 full_v3（无前馈、观测顺序未修）也能跑 20 秒，实际 0.36–0.47 m/s，但
指令跟踪不稳定，只作历史对照。

### v10：腿摆/姿态优先

- 腿摆角加入奖励（`leg_sigma=0.1`, `w_leg=10`），速度权重降到 0.5
- model_250：腿摆误差 **0.104 rad（约 6°）**，roll 0.006，pitch 0.063
- 代价：实际速度约 0–0.03 m/s，基本站住
- 回放：[release/full_v10_5bar.mp4](release/full_v10_5bar.mp4)
- 权重：`release/full_v10_model_250.pt`

> v7 是“能走”的版本；v10 是“腿摆/姿态优先”的版本。两者是 Pareto 取舍，
> 下一步用腿摆角观测 + 平衡权重把两者合起来。

## Windows 全保真包

`release/wheelleg_windows_full.zip`（5.8 MB）包含：

- `policy.onnx`：full_v7 model_350 / 28→6
- `wheelbipe_full_train.xml`：37 刚体 + 五连杆 STL 碰撞
- `wheelbipeV14_2.xml` + `meshes/`：完整 37 连杆显示
- `play_full_cpu.py`：CPU MuJoCo 物理 + ONNX + 五连杆 MuJoCo 窗口

Windows：

```bat
cd wheelleg_windows_full
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python play_full_cpu.py --vx 0.3
```

这版的显示/碰撞是正确五连杆；策略是 full_v7 model_350，已经能按
0.2/0.4/0.6 m/s 指令走出 0.09/0.31/0.55 m/s；低速仍偏低、转向有耦合。
v7 续训 500 iter 稳定，最佳 checkpoint 选择在 350。

## 当前限制 / 下一步

1. **还不是完整步态**：策略能在 0–0.3 m/s 指令下稳定站立/微速移动，
   但速度跟踪误差仍有 ~0.2 m/s。下一步建议用你仓库的 `sim_lqr.py`
   作为老师做行为克隆（BC）预训练，再用 PPO 残差微调。
2. **简化模型 vs 全保真模型**：当前用 `wheelbipe_lqr.xml`（6 执行器）
   训练；全保真 `wheelbipeV14_2.xml`（37 刚体 + 6 球铰闭链）保留在
   `assets/wheelbipe/`，下一步用它验证 5 连杆/闭链动力学。
3. **域随机化/地形/状态机**：尚未接入质量/摩擦/延迟随机化、粗糙地形、
   腾空-落地状态机。
4. **部署映射**：策略输出 6 维 `[TwL, TbL, F0L, TwR, TbR, F0R]`，
   与 `sim_lqr.py` 的 VMC 接口一致；实机需要把虚拟腿力/髋力矩通过
   5 连杆 VMC 雅可比映射到 4 个腿部电机。

## 目录

```
assets/wheelbipe/
  wheelbipe_lqr.xml       # 控制简化模型（2 髋 + 2 腿长滑移 + 2 轮）
  wheelbipeV14_2.xml      # 全保真模型（37 刚体 + 6 球铰闭链）
  wheelbipe_train.xml     # 去视觉网格的训练模型
wheelleg_rl/
  env.py                  # MJWarp 向量化环境
  ppo.py                  # Actor-Critic + rollout buffer
  train.py                # 训练入口
scripts/
  make_train_model.py     # 从 lqr 模型生成训练模型
  smoke_env.py            # 冒烟测试
  eval_policy.py          # 多指令评估
  plot_training.py        # 训练曲线
  check_env.py            # 版本/设备检查
  render_play.py          # 无桌面回放/录制（CPU MuJoCo + OSMesa）
docs/
  headless_visualization.md  # SSH / JupyterLab 下看训练和机器人
patches/
  warp-musa-s4000.patch   # 2 GiB 容器下的 warp-musa 构建补丁
```

## 环境

```bash
# 已构建好的 venv
source .venv/bin/activate

# 重新构建 MuJoCo Warp MUSA（首次约 20-40 分钟）
export WARP_BUILD_PARALLEL=1          # 容器只有 2 GB 内存
# 复用已解压的 LLVM，避免每次 pip 构建重复下载
export CMAKE_ARGS="-DWARP_LLVM_PREBUILT_DIR=$PWD/third_party/warp-musa/build/_deps/llvm_prebuilt-src"
pip install -e third_party/warp-musa -v
# --no-deps：避免 pip 再去 GitHub 拉 warp-musa 并重编译
pip install -e third_party/mujoco_warp_musa --no-deps -v
```

验证：

```bash
python -c "import warp as wp; wp.init(); print(wp.get_devices())"
python scripts/smoke_env.py --num-envs 8
```

## 训练

```bash
# 单卡，1024 环境；日志/权重会写到数据盘（runs -> /root/gpufree-data/...）
python -m wheelleg_rl.train --num-envs 1024 --iterations 1000 --exp base_v2

# 从 checkpoint 继续，并重置探索噪声（用于换 base/课程后微调）
python -m wheelleg_rl.train --num-envs 1024 --iterations 1000 --exp base_v2 \
  --resume runs/base_v1/model_100.pt --reset-std
```

观测 29 维：投影重力 3、机体系角速度 3、机体系线速度 3、髋/腿长位置 4、
关节速度 6、上一帧动作 6、指令 3（vx / yaw rate / 高度）、高度 1。

动作 6 维，采用 **base prior + residual RL**：

- base：轮速 PD（pitch/pitch rate/速度误差）+ 髋关节阻尼 + 腿长 PD
- residual：左右轮 ±3 N·m、左右髋 ±10 N·m、左右腿 ±80 N

这样训练初期就有稳定站立信号，策略只需学习速度/偏航跟踪和扰动补偿。

## 速度包线（重要）

在简化模型上跑你仓库的 LQR 老师（`sim_lqr.py`，2000 步 / 2 s）实测：

| 指令 | 实际平均速度 |
|---|---|
| 0.2 m/s | 0.09 m/s |
| 0.5 m/s | 0.19 m/s |
| 1.0 m/s | 0.28 m/s |

所以简化模型的现实速度区间是 **0–0.3 m/s**；让 RL 追 1.0 m/s 会导致
“站着不动”成为更优策略。训练/评估指令应放在 0–0.3，等换全保真模型
（37 刚体）后再扩大。

## 评估

```bash
# 多组 vx / yaw / 高度指令，输出存活率、平均回报和速度误差
python scripts/eval_policy.py --ckpt runs/base_v2/last.pt \
  --vx 0.0 0.5 1.0 --yaw 0.0 0.3 --height 0.20

# 解析训练日志并画曲线
python scripts/plot_training.py logs/train_base_v2.log
```

## 可视化（SSH / JupyterLab，无桌面）

不需要远程桌面：训练曲线用 TensorBoard 或 Jupyter 内联刷新，机器人回放用
CPU MuJoCo + OSMesa 离屏渲染成 mp4，直接在 JupyterLab 文件浏览器里播放。

```bash
# 1) 训练时写 TensorBoard 事件
python -m wheelleg_rl.train --num-envs 1024 --iterations 500 --exp base_v3 --tb
tensorboard --logdir runs --port 6006 --bind_all
# 本机: ssh -L 6006:127.0.0.1:6006 <user>@<server> 然后打开 http://127.0.0.1:6006

# 2) 回放一个 checkpoint（mp4，可在 notebook 里用 IPython.display.Video 播放）
python scripts/render_play.py --ckpt runs/base_v2/last.pt \
  --out runs/base_v2/play.mp4 --vx 0.5 --steps 1000

# 3) 在 notebook（内核 wheelleg (.venv)）里实时看
%run scripts/render_play.py --ckpt runs/base_v2/last.pt --live --steps 0
```

完整说明（端口转发、实时刷新、Xvfb + noVNC 交互窗口、常见错误）见
[`docs/headless_visualization.md`](docs/headless_visualization.md)。

## 存储

- `/workspace` 在 30 GB overlay 根盘上，当前约 1.7 GB。
- `/root/gpufree-data` 是 49 GB 数据盘；`runs/`、`logs/` 已软链接到
  `/root/gpufree-data/wheelleg/`，checkpoint 和训练日志不会占根盘。
- 代码本身仍建议定期备份到数据盘，overlay 在容器重建时不一定保留。

## 已知限制

- 当前先在简化模型上训练；全保真 37 刚体闭链模型后续用于验证/渲染。
- 域随机化、地形课程、腾空/落地状态机尚未接入。
- S4000 的 `mp_22` 架构不在 warp-musa 官方验证列表（S5000 / mp_31）内，
  本仓库的构建/冒烟结果会记录在 `logs/`。
- 本容器 `memory.max=2 GiB`，`volume_builder.mu` 单个编译单元会 OOM。
  仓库用 `warp/native/volume_builder_stub.cpp` 替代（只影响 `warp.Volume`，
  不影响 MJWarp 刚体仿真）；有更大内存的机器时删除该 stub、恢复
  `volume_builder.mu` 即可。

### v11c：腿摆角观测 + 真实 15/5.6 N·m 限幅

- 观测 28→30：末尾加左右腿摆角误差
- 从 v10 model_250 做 30 维 warm start
- 腿部力矩 ±15 N·m，轮子 ±5.6 N·m
- 底盘加四个低摩擦导轮（摩擦 0.001），正常行驶仍由轮子着地
- model_500：腿摆 0.041 rad、roll 0.002、pitch 0.092 rad
- 但 vx 约 -0.1 m/s（后溜），腿部力矩 77% 时间顶满 15 N·m，轮子仅 10%
- 回放：[release/full_v11c_5bar.mp4](release/full_v11c_5bar.mp4)
- 权重：`release/full_v11c_model_500.pt`

> 15 N·m 额定下，策略能保住腿摆/roll，但没有余量维持 pitch 和前进；
> 这不是训练没收敛，是力矩上限约束。Windows 包暂时仍保留 v7 能走版本。

## Reference learning（Stage A）

用你仓库的 `sim_lqr.py` 做 LQR 老师、BC 学生的实验记录：

- 文档：[docs/stage_a_bc.md](docs/stage_a_bc.md)
- 数据/权重：`release/bc_lqr/`
- 结论：同仿真器 BC 可复现老师大部分行为；跨仿真器（MuJoCo CPU 老师 → MJWarp 学生）动作克隆不成立，老师在线控制 MJWarp 同款模型也会在 0.145 s 摔。

### v12：20 N·m 持续限幅

- 腿部额定力矩 15 → **20 N·m**（峰值 40 不启用）
- 从 v11c model_500 续训 400 iter，512 环境
- model_400：腿摆 0.039、roll 0.002、pitch 0.066、vx≈-0.02
- 腿部饱和 58%，轮子饱和 19%
- 相比 15 N·m：后溜从 -0.1 收到 ≈0，pitch 从 0.092 降到 0.066
- 但速度仍是 0：策略收敛到“腿直、机身平、站着不动”
- 回放：[release/full_v12_5bar.mp4](release/full_v12_5bar.mp4)
- 权重：`release/full_v12_model_400.pt`

> 20 N·m 解决了 15 N·m 的“后溜/低头”，但没有解决“愿不愿意走”。
> 继续加力矩收益很小，下一步应该用 reference trajectory 或分层速度控制。

### v14：Stage C 参考跟踪（20 N·m）

- LQR 平地稳态参考：vx 0.013/0.282/0.535，高度 0.185，腿摆 +0.044/+0.038/+0.032
- 参考速度 clip 到指令（0/0.2/0.4），`ref_vx_sigma=0.1`，避免奖励饱和
- 从 v12 model_400 续训 400 iter，512 环境，20 N·m
- model_400：cmd 0.1/0.2/0.4 → 实际 **0.10 / 0.13 / 0.22 m/s**
- 腿摆 0.041、roll 0.003、pitch 0.092、腿部饱和 56%、轮子 17%
- **第一个 20 N·m 下“腿直 + 能走”的版本**
- 回放：[release/full_v14_5bar.mp4](release/full_v14_5bar.mp4)
- 权重：`release/full_v14_model_400.pt`
- 参考：`release/lqr_refs.npz`

> 速度仍低于参考（0.4 指令只到 0.22），但不再站着不动，腿摆也保住了。
> 下一步：提高参考速度/课程，或把 ref_vx 权重/舵机响应再调。

### v15：速度专项（20 N·m）

- 从 v14 model_400 续训 300 iter
- `w_ref_vx` 5 → 8、`ref_vx_sigma` 0.1 → 0.2、`w_att` 3 → 4
- model_300：cmd 0.0/0.1/0.2/0.4 → **0.04 / 0.10 / 0.17 / 0.27 m/s**
- 腿摆 0.048、roll 0.002、pitch 0.084、腿部饱和 61%
- 相比 v14：0.4 指令 0.23 → 0.27，pitch 0.094 → 0.084；腿摆 0.040 → 0.048
- 速度提升有限，0.4 仍只到 0.27；继续加大参考权重会先牺牲腿摆
- 回放：[release/full_v15_5bar.mp4](release/full_v15_5bar.mp4)
- 权重：`release/full_v15_model_300.pt`

> 单一参考权重已经接近极限。下一步改用速度课程：0.15 → 0.25 → 0.4
> 分段训练，让策略先在高成功率的低速域稳定，再逐步外推。

### v16：速度课程（20 N·m）

- 从 v15 model_300 续训 450 iter，指令范围分三段：0–0.15 → 0–0.25 → 0–0.4
- model_450：cmd 0.0/0.1/0.2/0.4 → **0.04 / 0.11 / 0.20 / 0.33 m/s**
- 腿摆 0.059、roll 0.003、pitch **0.068**（历史最好）、腿部饱和 67%
- 课程把 0.4 指令从 0.27 拉到 0.33，pitch 继续下降；代价是腿摆从 0.048 涨到 0.059
- 回放：[release/full_v16_5bar.mp4](release/full_v16_5bar.mp4)
- 权重：`release/full_v16_model_450.pt`

> 速度/俯仰达标，但腿摆超出 v14 的 0.040。下一步从 v16 回拉姿态权重。

### v17：姿态回拉（20 N·m）

- 从 v16 model_450 续训 200 iter：`w_ref_leg` 3 → 5、`w_ref_vx` 8 → 4、`w_att` 4 → 4.5
- model_150 是最佳平衡点：cmd 0.0/0.1/0.2/0.4 → **0.03 / 0.08 / 0.16 / 0.32 m/s**
- 腿摆 **0.043**、roll 0.003、pitch **0.069**、腿部饱和 65%
- 20 秒长评估：4 s 内 0.4 指令到 0.32，稳态约 0.20；腿摆 0.054、pitch 0.065、无摔倒
- 速度随时间衰减是策略主动刹车保腿摆，符合“姿态优先”的奖励结构
- 回放：[release/full_v17_5bar.mp4](release/full_v17_5bar.mp4)
- 权重：`release/full_v17_model_150.pt`

> 当前综合最佳：v17_150（腿摆 0.043 / pitch 0.069 / 0.4 指令 0.32）。
> 若要持续高速，需要改变奖励结构（速度硬约束）或引入步态，而不是继续微调权重。

### v21：气弹簧 + 0.23 m 高站姿

**关键修正**：全保真模型此前缺少实机的气弹簧支撑，导致腿电机被迫承担整车重量。
老师模型站在 0.17 腿长时 hip 力矩平均仅 0.54 N·m，气弹簧约 72 N/腿。

- 在全模型 rear2 被动关节加入等效气弹簧扭矩：**15 N·m**（与老师硬件参数一致）
- 高度指令 → 五连杆 IK 前馈；腿长方向由高度锁控制，策略只学腿摆角/平衡
- 高度内环 `height_kp=10`，腿部电机仍限 **20 N·m**
- model_400：底盘高度 **0.222 m**（v17 为 0.177），最低离地间隙 **0.081 m**（v17 为 0.039）
- pitch **0.036**、roll 0.003、腿摆 0.076、无摔倒
- 速度退化：0.4 指令下 vx≈0（这一版优先站姿，走路需下一轮恢复）
- 对比视频：[release/full_v21_vs_v17.mp4](release/full_v21_vs_v17.mp4)（左 v17，右 v21）
- 回放：[release/full_v21_5bar.mp4](release/full_v21_5bar.mp4)
- 权重：`release/full_v21_model_400.pt`

> 气弹簧让 0.23 m 站姿在 20 N·m 关节限幅内成立；此前“需要 50–80 N·m”
> 是缺少气弹簧导致的假象。下一步在保持高站姿的前提下恢复行走。

### v23：高站姿 + 速度跟踪（20 N·m，气弹簧 15 N·m）

最佳 checkpoint：`model_450`，`wheel_ff=10`，高度锁 0.23 m，warm-up 0.5 s 后评估。

| 指令 | vx 均值 | 最后 2 s | 腿摆 p95 | pitch |
|---|---|---|---|---|
| 0.0 | +0.03 | +0.05 | 0.079 | 0.012 |
| 0.1 | +0.05 | +0.04 | 0.078 | 0.043 |
| 0.2 | +0.07 | +0.08 | 0.075 | 0.079 |
| 0.4 | **+0.17** | +0.16 | 0.103 | 0.221 |

- 底盘高度 **0.222 m**，离地间隙约 **0.086 m**，无摔倒
- 腿摆稳态 mean 0.074、p95 0.075–0.103；单环境 warm-up 后 max 0.14
- 4 环境同时评估时最坏腿摆尖峰仍可到 0.6（reset/罕见瞬态）
- 速度跟踪是折中：0.4 指令到 0.17，pitch 升到 0.22；低速 0.1/0.2 的 pitch 仍 <0.08
- 对比视频：[release/full_v23_vs_v21.mp4](release/full_v23_vs_v21.mp4)（左 v21 站，右 v23 走）
- 回放：[release/full_v23_5bar.mp4](release/full_v23_5bar.mp4)
- 权重：`release/full_v23_model_450.pt`

> v24（起步姿态惩罚）未超过 v23_450，未发布。
> 当前奖励是姿态优先：继续提高速度会先牺牲 pitch。若要 0.4 全跟踪，需要改奖励结构或引入步态。

### v26：yaw 跟踪 + 腿高统一（0.19–0.26 m）

最佳 checkpoint：`model_250`，`wheel_ff=10`，气弹簧 15 N·m，高度锁，20 N·m 限幅。

**yaw（vx=0.2，高度 0.23）**

| yaw 指令 | 实际 wz |
|---|---|
| -0.4 | -0.18 |
| 0.0 | +0.03 |
| +0.4 | +0.25 |

yaw 方向正确、基本对称；幅值约为指令的 50–60%。

**腿高统一（vx=0.2，yaw=0）**

| 高度指令 | 实际底盘 |
|---|---|
| 0.19 | 0.185 |
| 0.20 | 0.194 |
| 0.23 | 0.222 |
| 0.25 | 0.242 |
| 0.26 | 0.251 |

同一套权重覆盖 0.19–0.26 m，无需按腿长分策略。

**其他指标**

- vx：0.2 指令 → 0.11、0.4 指令 → 0.19
- 腿摆 p95：0.072–0.114（高度 0.23）；高度 0.19 时 0.147
- pitch：0.08–0.18（0.4 指令）
- 高度 0.26 时 1000 步内偶发 2 次摔倒；0.19–0.25 无摔倒
- reset 瞬态尖峰仍存在（max 0.6–0.8），稳态 p95 正常

**视频/权重**

- yaw 行走：[release/full_v26_yaw.mp4](release/full_v26_yaw.mp4)（vx 0.2，yaw 0.3）
- 腿高对比：[release/full_v26_height.mp4](release/full_v26_height.mp4)（左 0.20，右 0.26）
- 权重：`release/full_v26_model_250.pt`

> v26_250 在 yaw 和腿高泛化上明显优于 v23；速度仍低于指令（姿态优先）。

### v27：CoM 平衡起步 + 腿高统一 + yaw（最终姿态优先版）

**起步修正**：高站姿 CoM 在轮轴后方 1.18 cm，reset 时按高度设置前倾
`pitch0 = 0.074 + (0.23 - h) * 0.18`，把重心放回轮轴上方。

| 指标 | 结果 |
|---|---|
| 起步腿摆（前 1 s） | **0.15–0.24**（旧版 0.6–0.8） |
| 起步 pitch | **0.07–0.09**（旧版 0.5） |
| 稳态腿摆 p95 | **0.071–0.083** |
| 稳态腿摆 max | 0.08–0.09 |
| 腿高 0.19/0.20/0.25/0.26 | 0.184 / 0.193 / 0.242 / 0.251 |
| 0.26 m 高站姿 | **1000 步 0 摔倒** |
| yaw −0.4 / +0.4 / +0.5 | **−0.33 / +0.28 / +0.33** |
| 速度 0.4 指令 | 0.04（姿态优先，速度是已知限制） |

**视频/权重**

- yaw + 起步：[release/full_v27_yaw.mp4](release/full_v27_yaw.mp4)（vx 0.2，yaw 0.3，含起步）
- 腿高对比：[release/full_v27_height.mp4](release/full_v27_height.mp4)（左 0.20，右 0.26，含起步）
- 权重：`release/full_v27_model_400.pt`

**速度分支（未作为最终版）**

- v28_200：0.4 指令 → 0.65 m/s，但 yaw 零偏 −0.15、腿摆 p95 0.125
- v29_150：yaw ±0.3 → ±0.3，但速度 0.05–0.08
- v28 + yaw PI 辅助：速度 0.12、yaw 0 → −0.01，但需要部署层 PID
- 最终选 v27_400：起步/腿高/yaw/平滑最好，速度让位于姿态

### v30：不靠部署层的速度 + yaw（差速正则）

- 诊断：v28 的 0.65 m/s 是靠左右轮差速 +0.82 换来的，yaw 零偏 −0.32
- v30 在 yaw≈0 时惩罚轮子差速 `w_diff_reg=10`，并加速度课程 0.1–0.2 → 0.1–0.3 → 0.1–0.4
- 最佳 checkpoint：`model_150`
- 0.2 指令 → **0.17 m/s**，0.4 指令 → **0.22 m/s**
- yaw=0 → **wz +0.02**（差速 −0.05），yaw ±0.3 → **−0.23 / +0.26**
- 腿摆 p95 0.17（速度的代价），无摔倒
- 视频：[release/full_v30_5bar.mp4](release/full_v30_5bar.mp4)（vx 0.4，yaw 0.3，含起步）
- 权重：`release/full_v30_model_150.pt`

> 这是“纯策略、无部署 PID”的速度版；v27 仍是姿态优先版（腿摆 p95 0.08，速度 0.04）。

### v34：纯策略速度版（无部署层 PID）

- 从 v30_150 续训 100 iter，lr 2e-5
- 防过冲 `w_vx_over=50`（超过指令+0.05 罚）、温和防倒车 `w_neg_vx=20`
- 差速正则 `w_diff_reg=10`、yaw `w_yaw=6`、腿摆平滑 `w_leg_quad=3`、`w_leg_rate=1.0`
- 训练速度 0.1–0.35，腿高 0.21–0.25，yaw ±0.3

| 指令 | 实际 vx | yaw=0 | yaw ±0.3 | 腿摆 p95 | 摔倒 |
|---|---|---|---|---|---|
| 0.15 | 0.18–0.19 | wz −0.02 | ±0.26–0.28 | 0.11 | 0 |
| 0.25 | 0.20 | wz −0.03 | ±0.23–0.28 | 0.12 | 0 |
| 0.40 | **0.23–0.24** | wz −0.06 | ±0.19–0.28 | 0.14–0.15 | 0 |

- 起步（前 1 s）腿摆 0.18–0.26、pitch 0.07–0.09（CoM reset 保留）
- 腿高 0.21/0.23/0.25 → 0.203/0.222/0.242
- 视频：[release/full_v34_5bar.mp4](release/full_v34_5bar.mp4)（vx 0.4，yaw 0.3，含起步）
- 权重：`release/full_v34_model_100.pt`

> v34 是“速度 + yaw + 腿高”的最终纯策略版；v27 仍是姿态优先版
> （腿摆 p95 0.08，速度 0.04）。速度再往上需要步态或改变奖励结构。

### v35：最终纯策略速度版（无部署层 PID）

- 从 v34_100 续训 100 iter，lr 2e-5
- `w_ref_vx 10→12`、`w_action_rate 0.1→0.15`，其余保持 v34
- 结果：**0 摔倒**，yaw MAE 0.020，速度 MAE 0.059

| 指令 | 实际 vx | 最后 2 s | yaw=0 | yaw ±0.3 | 腿摆 p95 |
|---|---|---|---|---|---|
| 0.20 | **0.23–0.25** | +0.03…+0.10 | +0.02 | ±0.26–0.33 | 0.115–0.130 |
| 0.35 | **0.22–0.32** | −0.05…−0.15 | 0.00 | ±0.25–0.30 | 0.134–0.158 |

- 起步（前 1 s）腿摆 0.18–0.26、pitch 0.07–0.09
- 腿高 0.21/0.23/0.25 → 0.203/0.222/0.242
- 视频：[release/full_v35_5bar.mp4](release/full_v35_5bar.mp4)（vx 0.35，yaw 0.3，含起步）
- 权重：`release/full_v35_model_100.pt`

> v35 是“速度 + yaw + 腿高”的最终纯策略版；v27 是姿态优先版。

### v37：腿长 PID+前馈 + pitch 修正（长训练）

- 从 v36_150 续训 300 iter，lr 2e-5
- 腿长：五连杆 IK 前馈 + **PID**（kp=10、ki=3、i_clamp=0.05）
- `w_pitch_quad=300` 压 pitch 稳态误差
- `w_ref_vx=8`、`w_vx_over=200` 治速度过冲
- **最佳 checkpoint 是 model_100**；model_200/300 反而退化（pitch 变大、速度发散）

| 项目 | v35 | **v37_100** |
|---|---|---|
| 腿长稳态误差 | 5–8 mm | **2–3 mm** |
| 腿长单步突变 | 8–10 mm | 1.6–10 mm |
| 腿摆单步突变（0.23 m） | 0.02–0.07 | **0.007–0.044** |
| pitch @ vx 0.2 | +0.046 | **+0.017** |
| pitch @ vx 0.35 | +0.070 | **+0.035** |
| yaw ±0.5 | ∓0.46/+0.52 | **∓0.39/+0.48** |
| vx @ cmd 0.2 / 0.35 | 0.23–0.25 / — | **0.18 / 0.32** |
| 摔倒 | 0 | 0 |

- 视频：[release/full_v37_5bar.mp4](release/full_v37_5bar.mp4)（vx 0.35，yaw 0.3，含起步）
- 权重：`release/full_v37_model_100.pt`

> 这版验证了“不是轮数越多越好”：PID 结构解决腿长，pitch 需要奖励+训练，
> 但 300 iter 里只有 100 iter 处最优，后段会退化，必须按 checkpoint 选。

### v39：yaw 连续跟踪 + 科目二路线

- 从 v37_100 续训 120 iter，lr 2e-5
- 训练时 yaw 指令按正弦连续变化（±0.4 rad/s，周期 2 s），vx 0.12–0.25，腿高 0.21–0.25
- 解决“连续转弯时策略站着不动”的失效：旧策略在 S 弯 1.5 m 处 vx/wz 同时归零
- 课程跟随：纯跟踪 + 单调路径进度 + 地面路线标记 + 俯视小地图

| 课程 | 长度 | 横向误差 mean/max | 完成 |
|---|---|---|---|
| 直线 | 2.5 m | **1.8 cm / 2.8 cm** | 是 |
| S 弯（振幅 0.35 m） | 2.5 m | **8.3 cm / 16.1 cm** | 是（13.4 s） |

- 直线视频：[release/course_straight.mp4](release/course_straight.mp4)
- S 弯视频：[release/course_s.mp4](release/course_s.mp4)
- 权重：`release/full_v39_model_100.pt`
- 脚本：`scripts/render_course.py`（`--no-render` 可只评估）

> 视频左下角有俯视小地图：黄色为规划路线，绿色为实际轨迹，红点为机器人。

### v40：变腿长测试（PID+FF + RL 残差）

- 从 v39_100 续训 100 iter，lr 2e-5
- 开启腿长残差 `leg_len_res=±0.02 rad`（约 ±5 mm），叠加在腿长 PID+前馈上
- 腿高训练范围 0.19–0.26 m，yaw 连续正弦 ±0.4，vx 0.12–0.25

| 腿高指令 | 实际误差 | pitch | 腿摆 p95 | 摔倒 |
|---|---|---|---|---|
| 0.19 | -2.0 mm | +0.014 | 0.136 | 0 |
| 0.20 | -2.2 mm | +0.018 | 0.122 | 0 |
| 0.23 | -2.3 mm | +0.028 | 0.107 | 0 |
| 0.25 | -2.5 mm | +0.025 | 0.101 | 0 |
| 0.26 | -2.3 mm | +0.024 | 0.102 | 0 |

- yaw ±0.5 → ∓0.41 / +0.44
- 速度：0.15→0.21、0.20→0.28（有超调）、0.35→0.38
- 视频：[release/course_variable_height.mp4](release/course_variable_height.mp4)（边跑边 0.20↔0.25 m 变腿长）
- 权重：`release/full_v40_model_100.pt`

> 变腿长残差让策略在 PID 基础上获得 ±5 mm 的动态腿长自由度，
> 高度精度保持 2–3 mm；速度在 0.2 指令有超调，是后续可调项。

### v44：WASD 速度 + yaw 综合（快版 S 弯）

- 从 v42 出发 80 iter；`w_vx_quad=100`、新增 `w_over_turn=300`（转弯超速重罚）
- **最佳 checkpoint 是 model_50**；后段 value loss 爆炸，model_80 过冲
- 速度跟踪 MAE 0.045：0.2→0.18、0.3→0.24、0.4→0.38
- yaw ±0.5 → ∓0.44 / +0.39；yaw=0 不偏；0 摔倒

| 课程 | 指令速度 | 完成时间 | 横向误差 mean/max |
|---|---|---|---|
| 直线 2.5 m | 0.40 | 6.0 s | **1.0 cm / 1.8 cm** |
| S 弯 2.5 m | 0.40 | **7.3 s** | **7.6 cm / 14.5 cm** |

- 快版 S 弯：[release/course_s_fast.mp4](release/course_s_fast.mp4)
- 快版直线：[release/course_straight_fast.mp4](release/course_straight_fast.mp4)
- 慢版 S 弯（v39，8.3 cm / 13.4 s）：[release/course_s.mp4](release/course_s.mp4)
- 权重：`release/full_v44_model_50.pt`

> 同一套策略覆盖 0.2–0.4 m/s 直线和 0.4 m/s S 弯；0.45 m/s 时 S 弯开始跟不住。

### v45–v47：单策略实现直线、S 弯、原地旋转

- 命令接口统一为 `(vx, yaw_rate, height)`，WASD 式：vx 0–0.4、yaw ±0.8
- v45：平滑 ramp 命令（每 0.8 s 换目标，0.15 一阶滤波），加原地旋转防漂移
- v46：旋转位置保持惩罚；v47 加强到 `w_spin_pos=1000`
- 最佳 checkpoint：**v47_50**

| 模式 | 结果 |
|---|---|
| 直线 0.35 m/s | 横向误差 **1.5 cm** |
| S 弯 0.40 m/s | 横向误差 **6.8 cm**，2.5 m 走完 |
| 原地旋转 ±0.8 rad/s | 10 s 转 6–8 rad；位置漂移 final 0.08–0.21 m（max 0.45–0.62） |

- 视频：
  - 直线：[release/course_straight_v47.mp4](release/course_straight_v47.mp4)
  - S 弯：[release/course_s_v47.mp4](release/course_s_v47.mp4)
  - 原地陀螺：[release/course_spin.mp4](release/course_spin.mp4)
- 权重：`release/full_v47_model_50.pt`

**多点闭环（A→B→C→D→A）**：已实现圆角方框 + 纯跟踪，但策略会在某一点“站着不动”，
闭环还没完全走通；下一步加防停滞/最低速度约束再训。

> 同一个策略现在覆盖直线、S 弯、原地旋转；键盘映射只需把 WASD 变成
> `(vx, yaw)` 指令，不需要按模式切策略。

### 激进速度 + 平滑高度（v44/v47 + 新高度 PID）

**高度抖动修复**：原 PID `kp=10, ki=3, kd=0` 会激起 3.4 Hz 腿长振荡，
底盘峰峰 1.7–2.4 cm。改为 `kp=5, ki=2, kd=1, i_clamp=0.08` 后：
高度峰峰 **1.0 cm**，稳态误差 −3.5 mm。

| 模式 | 策略 | 结果 |
|---|---|---|
| 直线 0.6 m/s | v44_50 + 平滑 PID | **0.7 cm**，2.5 m 约 4 s |
| 直线 0.4 m/s | v44_50 + 平滑 PID | 1.7 cm |
| S 弯 0.4 m/s | v44_50 + 平滑 PID | **7.0 cm**，7.4 s |
| S 弯 0.5 m/s | 同上 | 39 cm（开始跟不住，0.4 是上限） |
| 原地陀螺 0.8 rad/s | v47_50 + 平滑 PID | 6 s 转约 5 rad，漂移 final 0.37 m |

- 视频：
  - 快直线 0.6：[release/course_straight_smooth_fast.mp4](release/course_straight_smooth_fast.mp4)
  - 平滑 S 0.4：[release/course_s_smooth.mp4](release/course_s_smooth.mp4)
  - 平滑陀螺：[release/course_spin_smooth.mp4](release/course_spin_smooth.mp4)
- 权重：`release/full_v44_model_50.pt`（竞速）、`release/full_v47_model_50.pt`（陀螺）

> v48（激进速度 + 25% 旋转目标合一）训练发散，未发布；
> 当前竞速和陀螺仍是两个 checkpoint，下一步做稳定的单策略混合训练。

### v49：单策略（竞速 + 平滑 + 原地陀螺）

- 从 v44_50 出发，平滑高度 PID `kp=5, ki=2, kd=1, i_clamp=0.08`
- 激进速度 0.25–0.5，yaw ±0.5，10% 原地旋转目标，lr 1e-5
- 当前最佳 checkpoint：**model_50**

| 模式 | 结果 |
|---|---|
| 直线 0.6 m/s | **0.5 cm**，2.5 m 约 4 s |
| S 弯 0.4 m/s | **6.7 cm**，7.3 s |
| 原地陀螺 0.8 rad/s | 6 s 转约 5 rad，漂移 final 0.35 m |
| 底盘高度峰峰 | **1.0 cm**（旧 PID 2.4 cm） |

- 视频：
  - 单策略 S 0.4：[release/course_s_one.mp4](release/course_s_one.mp4)
  - 单策略直线 0.6：[release/course_straight_one.mp4](release/course_straight_one.mp4)
  - 单策略陀螺：[release/course_spin_one.mp4](release/course_spin_one.mp4)
- 权重：`release/full_v49_model_50.pt`

> 同一个策略现在覆盖直线、S 弯、原地陀螺；S 0.4 是稳定上限，
> 0.5 会偏出路线。陀螺仍有约 0.35 m 的最终漂移。

### v49 最终：model_200 激进单策略

- 训练 200 iter，平滑 PID，10% 旋转目标，lr 1e-5
- **model_200 是最终激进版**

| 模式 | 结果 |
|---|---|
| 直线 0.4 / 0.6 m/s | **0.60 / 0.60 m/s 左右**，直线误差 <1 cm |
| S 弯（命令 0.3） | **6.7 s、8.5 cm**（实际约 0.37 m/s） |
| 底盘高度峰峰 | **1.0 cm** |
| 原地陀螺 0.8 | 6 s 转约 5 rad，漂移 final 0.59 m（激进版牺牲了原地精度） |

- 视频：
  - 激进 S：[release/course_s_final.mp4](release/course_s_final.mp4)
  - 激进直线：[release/course_straight_final.mp4](release/course_straight_final.mp4)
  - 激进陀螺：[release/course_spin_final.mp4](release/course_spin_final.mp4)
- 权重：`release/full_v49_model_200.pt`

> 激进版把直线/S 速度拉满、高度抖动压到 1 cm；代价是原地陀螺漂移变大。
> 要“又激进又原地稳”，下一步需要把旋转位置的权重再提高并单独课程训练。

## Stage C+：MPC/LQR 参考学习（v50）

**老师只提供任务空间参考，不克隆动作。**

- 老师：`teacher/sim_lqr.py`，平地，3 个高度（0.20/0.23/0.26）× 4 个速度（0/0.2/0.3/0.4）
- 参考：vx、底盘高度、左右虚拟腿角、pitch、roll
- 学生按 `(cmd_vx, height)` 最近邻选参考，`ref_vx` clip 到指令，新增 `pitch_ref` 奖励
- 从 v49_200 微调 150 iter，lr 1e-5，平滑 PID，速度 0.2–0.4、高度 0.21–0.25

| 指标 | v49_200 | **v50_100** |
|---|---|---|
| vx @ cmd 0.2/0.3/0.4 | 0.44/0.60 左右 | **0.32 / 0.45 / 0.60** |
| pitch @ cmd 0.2/0.3/0.4 | 0.06–0.10 | **0.006 / 0.026 / 0.052** |
| 高度峰峰 | 1.0 cm | 1.0 cm |
| S 弯（稳定点） | 0.3 命令：8.5 cm / 6.7 s | **0.25 命令：9.6 cm / 7.2 s** |
| 直线 0.6 | 0.7 cm / 4 s | **0.9 cm / 3.3 s** |
| 陀螺漂移 | 0.59 m | 0.59 m |

- 视频：
  - 参考学习 S：[release/course_s_ref.mp4](release/course_s_ref.mp4)
  - 参考学习直线：[release/course_straight_ref.mp4](release/course_straight_ref.mp4)
  - 参考学习陀螺：[release/course_spin_ref.mp4](release/course_spin_ref.mp4)
- 权重：`release/full_v50_model_100.pt`
- 参考库：`release/lqr_refs_multi.npz`
- 采集脚本：`scripts/collect_lqr_refs_multi.py`

> pitch 参考学习把高速 pitch 压低了约 30–50%，速度基本保持；
> S 0.3 仍会偏出，激进稳定点是 0.25。下一步可加时变参考/MPC 速度规划。

### Stage C+ 续：时变参考 + S 速度规划 + 陀螺专项（v50/v52）

**1. 时变参考**
- 老师速度阶跃 0.2→0.4：最大加速度 2.14 m/s²
- 老师高度阶跃 0.23→0.26：最大 0.35 m/s
- 保存：`release/lqr_step_speed.npz`、`release/lqr_step_height.npz`
- 路径速度规划加入曲率降速 + 加速度限制

**2. S 弯参考速度规划**
- 曲率降速：弯道 v_min，直道 v_max
- v50_100 + `vmax=0.40`：**5.8 cm / 7.1 s**（恒定 0.4 会偏出；恒定 0.25 是 9.6 cm / 7.2 s）
- 视频：[release/course_s_profile.mp4](release/course_s_profile.mp4)

**3. 原地陀螺专项 v52**
- 从 v47_50 纯旋转专项训练 60 iter，`w_spin_pos=2000`
- v52_50：最大漂移 0.41 m，**最终 0.19–0.26 m**（v50 激进版是 0.59）
- 视频：[release/course_spin_v52.mp4](release/course_spin_v52.mp4)
- 权重：`release/full_v52_model_50.pt`

**竞速/参考学习主策略**：v50_100 + 平滑 PID
- 直线 0.6：0.9 cm / 3.3 s（`release/course_straight_profile.mp4`）
- S 0.4 速度规划：5.8 cm / 7.1 s
- pitch 0.006/0.026/0.052（0.2/0.3/0.4）
- 权重：`release/full_v50_model_100.pt`

### 模式位 + 精确跟踪（v53–v55）

**模式位**：观测从 30 → 31 维，第 31 维 mode：
- 0 = drive（0.1–0.5）
- 1 = spin（vx=0，yaw ±0.8）
- 2 = precision（vx 0.05–0.30，yaw ±0.3）

v50_100 的 30 维权重用零列 padding 加载，再从 v50_100 微调。

**yaw 精确跟踪**（v54_150 + yaw PI kp=1, ki=10）：
- yaw ±0.3 → ±0.26 / +0.29
- yaw ±0.5 → ±0.41 / +0.47
- 腿摆 p95 0.13、pitch 0.03，稳定

**speed 精确跟踪**（v54_150 + speed PI kp=60, ki=20）：
- vx 0.1 / 0.2 / 0.3 → **0.14 / 0.19 / 0.23**（MAE ~0.04）
- 但腿摆 p95 **0.4**、pitch 0.17
- v55 把 PI 放进训练 120 iter 也没解决：MAE 0.072、腿摆 0.37

**结论**：yaw 精度可以；速度精度和腿姿态是硬冲突。纯 PPO + 轮速环无法同时满足，
下一步需要分层控制（低层姿态/平衡 + 高层速度）或改动作空间。

- 权重：`release/full_v54_model_150.pt`（模式位/精度最佳）、`release/full_v55_last.pt`（PI 训练版）
- 代码：31 维模式位、speed/yaw PI、eval/render `--mode`/`--mode-bit`/PI 参数

## 分层控制：高层速度/yaw governor（成功）

**架构**：低层保留 v50_100 做姿态/腿长/平衡；高层 PI governor 调整给策略的
vx / yaw 指令，使实际值跟踪操作者目标。速度环不再直接改轮子，避免和腿姿态打架。

- 代码：`wheelleg_rl/governor.py`
- 演示/曲线：`scripts/governor_demo.py`
- 权重：`release/full_v50_model_100.pt`
- 参数：`kp_v=1.0, ki_v=1.0, v_ff=1/1.45`，`kp_y=0.3, ki_y=5.0`，
  v −0.1–0.5，yaw ±0.9

| 测试 | 结果 |
|---|---|
| 速度 0.05/0.10/0.20/0.30/0.40 | **0.053/0.100/0.196/0.293/0.379** |
| yaw ±0.6 / ±0.3 / 0 | ∓0.591/0.597、∓0.297/0.299、0.002 |
| 多速度 profile MAE | **0.046** |
| 多 yaw profile MAE | **0.012** |
| 直行 12 s 横向漂移 | **≤8 cm** |
| 腿摆 p95 | 0.075–0.098 |
| pitch | ≤0.04 |

- 曲线：
  - 速度跟踪：[release/governor_speed.png](release/governor_speed.png)
  - yaw 跟踪：[release/governor_yaw.png](release/governor_yaw.png)

> 这就是“不快不慢 + yaw 准 + 腿不崩”的解。低层目前是 RL 姿态策略；
> 以后可以换成你的 LQR/VMC 低层，governor 接口不用变。

### Governor 用于 S 弯/曲线

`render_course.py --governor` 把高层速度/yaw governor 接到路径跟随器：
路径规划给出目标 vx/yaw，governor 调整给低层策略的指令，实测精确跟踪。

- S 弯 vmax **0.55** + 曲率降速 + governor：
  - **7.4 秒** 走完 2.5 m
  - 横向误差 **7.6 cm**（max 12.9 cm）
  - 对比：原始策略 0.4 是 7.1 秒 / 5.9 cm；0.55 原始会失稳
- 视频：[release/course_s_governor.mp4](release/course_s_governor.mp4)
- 直线多速度 + governor：0.05–0.40 精确，多速度 profile MAE 0.046
- yaw + governor：±0.6 精确，yaw profile MAE 0.012

> 多点闭环（圆角方框）在 governor 下仍会冲出路线，暂未解决；
> 当前可靠的是直线、S 弯、yaw 跟踪。

## 部署包 v50 + governor（Windows CPU / 实机移植）

**结论：不需要写 LQR。** 低层是 v50_100 RL 策略，高层是一个约 50 行的
速度/yaw PI + 前馈 governor，高度是 PID + 五杆 IK 前馈。所有控制代码已抽成
`deploy/wheelleg_windows_full/controller.py`，只依赖 NumPy，可直接移植到实机。

- 目录：[deploy/wheelleg_windows_full](deploy/wheelleg_windows_full)
- 一键下载：[release/wheelleg_deploy_v50.zip](release/wheelleg_deploy_v50.zip)（6 MB，含 meshes + 权重）
- 说明：[deploy/wheelleg_windows_full/README.md](deploy/wheelleg_windows_full/README.md)
- 权重：`policy_v50.onnx`（30 → 6，和 `release/full_v50_model_100.pt` 等价）
- 控制栈：`controller.py`（governor + 高度 PID/IK + 腿/轮映射 + 30 维观测，仅 NumPy）
- 播放器：`play_full_cpu.py`（37-body MuJoCo + ONNX Runtime）
- 导出：`scripts/export_onnx.py`（任意 checkpoint → ONNX）
- 双击：`run.bat`；WASD：`run_keyboard.bat`

| 项目 | 部署参数 |
|---|---|
| 控制频率 | 50 Hz（sim dt 0.005 × frame_skip 4） |
| 腿 PD | kp=60, kd=2, 限幅 ±20 N·m |
| 轮 PD | kd=0.2, 限幅 ±5.6 N·m |
| 气弹簧 | 15 N·m（rear2 关节） |
| 高度 | kp=5, ki=2, kd=1, i_clamp=0.08，0.21–0.25 m |
| 速度环 | kp=1.0, ki=1.0, v_ff=1/1.45, 输出 −0.1–0.5 m/s |
| yaw 环 | kp=0.3, ki=5.0, yaw_ff=1.0, 输出 ±0.9 rad/s |

实机只需要提供：IMU 四元数/角速度、4 个腿关节角/角速度、2 个轮速，
50 Hz 调用 `controller.py` + ONNX，输出 4 个腿力矩 + 2 个轮力矩。
限幅、急停、电压/电流保护仍需按实机电机驱动补。

**已知限制**

- 原地旋转未解决：vx=0 + yaw 指令仍会前向漂移 0.18–0.22 m/s；没有横向控制，
  不能像 v54 spin 模式那样锁位置。
- 速度 0.05 m/s 是外推点（训练主范围 0.1–0.5），实测 0.053；
  建议实机先跑 0.1–0.4。
- S 弯、直线、yaw 已闭环验证；多点闭环仍会冲出路线。
- 仿真到实机仍有摩擦、间隙、IMU 延迟、气弹簧力曲线差异，需要实机再标定。

## 800 Hz 低层 + 高速前馈（实验记录）

实机控制频率按 800 Hz 处理，架构为：

- **800 Hz**：腿/轮 PD、力矩输出、气弹簧
- **50 Hz**：策略推理、高度 PID、速度/yaw 上层
- 轮速前馈：`wheel_ff = 1/r = 16.67 rad/s per m/s`
- 高速参考表：`release/lqr_refs_highspeed.npz`
  （0–4.5 m/s × 0.21/0.23/0.25 m，老师 LQR 4.5 m/s 实际 5.3 m/s）

训练/评估参数：

```bash
--pd-hz 800 --control-hz 50 --wheel-ff 16.67 \
--ref runs/lqr_ref/refs_highspeed.npz
```

**当前高速上限（v50_100 + 前馈 + governor）：**

| 指令 | 结果 |
|---|---|
| 0.1–0.6 m/s | 精确跟踪，腿摆 p95 0.08–0.14 |
| 1.0 m/s | 20 s 不摔，速度可保持 |
| 2.0 m/s | 约 6 s 稳定，之后 pitch 增大失稳 |
| 3.0 / 4.0 m/s | 失稳 |

**PPO 高速微调结论：**
- 0.8–1.2 m/s 直接微调会发散；MSE value loss 到 1e6–1e7。
- reward clip + Huber value loss 能把 value loss 压到 1e2，但策略仍不能稳定保持 1 m/s 以上。
- 把腿力矩临时放到 40 N·m 也不能解决 2–3 m/s 失稳，说明不只是腿力矩，而是高速步态/低层平衡问题。

> 4 m/s 还没有达到。继续纯 PPO 微调收益很小；要追平老师 LQR，
> 下一步应做 **低层 LQR/VMC 平衡 + 高层 RL 速度**，而不是继续从 v50 盲推。
> 若“800 Hz”指策略本身也要 800 Hz，需要 `--control-hz 800` 重新训练，
> 代价约为 50 Hz 的 16 倍；200 Hz 策略试过，反而只活 2–3 s。
