# Stage A：LQR teacher → BC student

目标：用你仓库 `MuJoCo_WheeledLeg/sim_lqr.py` 的 LQR 老师，在简化模型上采示范，
训练一个 29/31→6 的 actor，验证 reference learning 管线。

## 老师

- 模型：`assets/wheelbipe/wheelbipe_lqr.xml`
- 控制：VMC + 矩阵 LQR，1 kHz
- 动作：6 维 `[TwL, TbL, F0L, TwR, TbR, F0R]`
- 腿力标签：老师电机力 + 气体弹簧力，学生用总腿力

## 学生

- 观测：29 维（+2 维腿摆角 = 31）
- 动作：6 维，映射到同一组执行器
- BC：MLP 512-256-128，MSE

## 结果

| 版本 | 数据 | val MSE | 评估 |
|---|---|---|---|
| 50 Hz BC（29 维） | 4500 | 3e-5 | MJWarp 里 vx≈0，alive 90% |
| 1 kHz BC（29 维） | 36000 | 5e-6 | MJWarp alive 100%，vx 0.02/0.03/0.02 |
| 1 kHz 无状态 BC（29 维） | 36000 | 7e-7 | MJWarp vx 0.006/0.031/0.057 |
| 1 kHz 无状态 BC（31 维） | 36000 | 5e-7 | MJWarp vx 0.012/0.028/0.053 |
| 同上，MuJoCo CPU 回放 | — | — | vx 0.007/0.096/0.091 |

老师（无状态）在 MuJoCo CPU 的实际速度：0.008 / 0.115 / 0.178。

## 关键发现

1. **控制频率必须一致**  
   老师 1 kHz，学生 50 Hz 时，把 1 kHz 动作保持 20 ms 会直接发散；
   开环回放老师动作 0.3 秒就摔。

2. **老师有隐藏状态**  
   位置积分 `s`、`s_int`、腿长 PID 积分、速度斜坡都不在 29 维观测里。
   去掉这些积分（无状态老师）后，BC 从“完全不走”变成“能走一点”。

3. **腿摆角要进观测**  
   老师 LQR 直接使用 `theta_L/theta_R`；只给 hip/slide 关节角不够。
   加 2 维腿摆角误差后，同仿真器回放明显更稳。

4. **跨仿真器动作克隆不成立（最关键）**  
   老师是 MuJoCo CPU 调的；学生 MJWarp。  
   老师在线控制 **MJWarp 同款模型** 也在 0.145 秒摔了。  
   不是 BC 的 MSE 问题，是 MuJoCo CPU 与 MJWarp 的接触/求解差异。

## 结论

- **同一仿真器**（MuJoCo CPU）里，BC 可以复现老师的大部分行为：
  cmd 0.2 → 0.096（老师 0.115），cmd 0.4 → 0.091（老师 0.178）。
- **跨仿真器**（MuJoCo 老师 → MJWarp 学生）不能直接 action cloning；
  再好的 BC 也救不了老师本身在 MJWarp 里控不住的问题。
- 全保真 RL 仍在 MJWarp 上训练；reference learning 要用下面之一：
  1. 在 MJWarp 里重新调 LQR/MPC 老师，再采数据
  2. 只把老师当 **reference trajectory**（height / leg_angle / vx），让 MJWarp 的 PPO 跟踪
  3. 用 MuJoCo CPU 做老师-学生 BC，然后只把学到的特征/初始化迁移到全模型

## 产物

```
runs/bc_lqr/demos.npz                       # 50 Hz 29 维
runs/bc_lqr/demos_1k.npz                    # 1 kHz 29 维
runs/bc_lqr/demos_stateless_1k.npz          # 无状态 1 kHz 29 维
runs/bc_lqr/demos_stateless_leg_1k.npz      # 无状态 1 kHz 31 维
runs/bc_lqr/actor.pt
runs/bc_lqr/actor_1k.pt
runs/bc_lqr/actor_stateless_1k.pt
runs/bc_lqr/actor_stateless_leg_1k.pt
```

## 建议

Stage A 的结论是“管线可行，但不能跨仿真器”。  
下一步优先做 **Stage C：reference trajectory tracking**，而不是继续在 MJWarp 上
硬克隆 MuJoCo 老师的动作。
