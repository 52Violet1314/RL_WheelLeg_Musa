# 无桌面环境下查看训练（SSH + JupyterLab）

这台机器没有远程桌面，也不需要：MuJoCo Warp 在 MUSA 上训练/仿真，
**渲染用 CPU MuJoCo + OSMesa 离屏完成**，结果通过 JupyterLab 或 SSH
端口转发查看即可。

三种需求对应三种做法：

| 想看什么 | 推荐做法 | 是否需要额外端口 |
|---|---|---|
| 训练曲线（回报/长度/损失） | TensorBoard，或 Jupyter 里定时刷新 PNG | TensorBoard 需要 6006 |
| 机器人走得怎么样 | `scripts/render_play.py` 生成 mp4，在 JupyterLab 里播放 | 不需要 |
| 边跑边看机器人 | notebook 里 `--live` 流式显示 | 不需要 |
| 真正的可交互 3D 窗口 | Xvfb + noVNC（可选，见第 4 节） | 6080 |

> 本容器里 MUSA 的 EGL/GLX 库被裁掉了（`libEGL.so.1` 和
> `libglapi_musa.so` 是 0 字节），所以 **不要用 `MUJOCO_GL=egl`**。
> 无头渲染统一走 `MUJOCO_GL=osmesa`（已安装 `libosmesa6`）。

---

## 1. 一次性准备

```bash
cd /workspace/RL_Wheel_leg
source .venv/bin/activate

# 无头 GL（本机已装；换机器时执行）
sudo apt-get install -y libosmesa6

# 把 venv 注册成 Jupyter kernel（本机已注册，显示名 "wheelleg (.venv)"）
python -m ipykernel install --user --name wheelleg --display-name "wheelleg (.venv)"
```

可视化用的 `assets/wheelbipe/meshes_lqr/`（37 个 STL，19 MB）已经从
`wheelleg_src` 的 git 历史里恢复；训练本身只用 `wheelbipe_train.xml`，
不依赖这些网格。

当前 JupyterLab 是用 `--notebook-dir=/root` 启动的，文件浏览器看不到
`/workspace`。想直接在文件浏览器里点开仓库/视频，可以建一个软链接：

```bash
ln -sfn /workspace/RL_Wheel_leg /root/RL_Wheel_leg
```

之后文件浏览器里会出现 `RL_Wheel_leg/`；`runs/` 本身指向
`/root/gpufree-data/wheelleg/runs`，所以视频在 `/root` 下也能直接看到。

---

## 2. 训练曲线

### 2.1 TensorBoard（推荐）

训练时加 `--tb`，事件会写到 `runs/<exp>/tb/`：

```bash
python -m wheelleg_rl.train --num-envs 1024 --iterations 500 --exp base_v3 --tb
```

在 JupyterLab 开一个 Terminal（或 SSH）启动 TensorBoard：

```bash
tensorboard --logdir runs --port 6006 --bind_all
```

浏览器访问有两条路：

1. **SSH 端口转发**（最稳，不依赖 Jupyter 插件）：
   在自己电脑上开一个终端：

   ```bash
   ssh -L 6006:127.0.0.1:6006 <user>@<server>
   ```

   然后本机浏览器打开 <http://127.0.0.1:6006>。也可以在 notebook 里直接嵌一个
   iframe（同样依赖上面的 SSH 转发）：

   ```python
   from IPython.display import IFrame
   IFrame("http://127.0.0.1:6006", width="100%", height=800)
   ```

2. **JupyterLab 代理**：需要 `jupyter-server-proxy`，并且要重启
   JupyterLab 才生效：

   ```bash
   /usr/bin/python -m pip install jupyter-server-proxy   # 装到 Jupyter 所在环境
   # 重启 JupyterLab 后访问：
   # https://<jupyter 地址>/proxy/6006/
   ```

   当前这台机器没装 `jupyter-server-proxy`，用第 1 种方式即可。

### 2.2 不装 TensorBoard：Jupyter 里实时刷新

`scripts/plot_training.py` 会解析日志里的 `[iter] fps= rew= len=` 行并画图。
在 notebook（内核选 **wheelleg (.venv)**）里跑：

```python
import time, subprocess, sys
from pathlib import Path
from IPython.display import clear_output, Image, display

log = Path("logs/train_base_v2.log")
while True:
    subprocess.run([sys.executable, "scripts/plot_training.py", str(log)], check=True)
    clear_output(wait=True)
    display(Image(filename=str(log.with_suffix(".png"))))
    time.sleep(30)          # 每 30 秒刷新一次；按 ■ 停止
```

训练日志重定向示例：

```bash
python -m wheelleg_rl.train ... 2>&1 | tee logs/train_base_v3.log
```

---

## 3. 看机器人（核心）

### 3.1 录一段 mp4

```bash
python scripts/render_play.py \
  --ckpt runs/base_v2/last.pt \
  --out runs/base_v2/play.mp4 \
  --vx 0.5 --yaw 0.0 --height 0.185 \
  --steps 1000
```

原理：`WheelbipeEnv` 仍在 MUSA 上跑策略；每一步把 `qpos` 拷回 CPU，
用普通 MuJoCo + OSMesa 逐帧渲染并编码成 mp4。全程不需要 X server。

常用参数：

| 参数 | 含义 |
|---|---|
| `--vx/--yaw/--height` | 固定速度 / 偏航 / 高度指令 |
| `--steps` | 控制步数，50 Hz；1000 ≈ 20 秒 |
| `--width/--height-px` | 分辨率，默认 640×360 |
| `--fps` | 输出帧率，默认 25 |
| `--stride` | 每几个控制步渲染一帧；默认按 `--fps` 自动算 |
| `--stop-on-fall` | 第一次摔倒就停止（默认开）；`--no-stop-on-fall` 摔倒后重置继续 |
| `--cam-distance/--cam-azimuth/--cam-elevation` | 相机；默认 1.45 / 120 / -12 |
| `--no-follow` | 相机不跟随机器人 |
| `--no-hud` | 不画左上角的时间/速度/高度文字 |
| `--out play.gif` | 输出 GIF（文件会很大，建议 mp4） |
| `--render-xml assets/wheelbipe/wheelbipe_lqr.xml --linkage` | 用完整六连杆 CAD 网格回放（更真实、稍慢；需要 `wheelleg_src/.../linkage_kinematics.py` 和 `scipy`） |

默认渲染模型是 `assets/wheelbipe/wheelbipe_render.xml`：它与训练模型同
动力学、同 `qpos` 顺序，只额外加了机身/轮子网格和两条可伸缩的胶囊腿，
画面干净，适合日常看训练。

在 JupyterLab 里：

- 文件浏览器里找到 `runs/base_v2/play.mp4`（`runs` 软链接到
  `/root/gpufree-data/...`，在 `/root` 文件浏览器里可见），右键
  **Download** 下载到本机播放；
- 更直接的方式是 notebook 里内嵌播放（先 `%cd /workspace/RL_Wheel_leg`）：

```python
from IPython.display import Video
Video("runs/base_v2/play.mp4", embed=True, width=640)   # 10 s 的 640×360 约 1 MB
```

  如果浏览器不支持 H.264，再用 `ffmpeg` 转一份 `yuv420p` 的 mp4（见第 5 节）。

本机（2 GB 内存、CPU 软件渲染）大约 **4–7 帧/秒**：
20 秒 640×360 视频约 1–2 分钟渲染完。1280×720 会更慢，适合最终展示。

> 渲染模型 `assets/wheelbipe/wheelbipe_render.xml` 和训练模型
> `wheelbipe_train.xml` 的关节顺序完全一致（`nq=13`），只是额外加了
> 外观网格/胶囊腿。改外观不会影响训练。

### 3.2 在 notebook 里实时看

新建 notebook，内核选 **wheelleg (.venv)**，然后：

```python
%cd /workspace/RL_Wheel_leg          # 文件浏览器根目录是 /root，先把 cwd 切到仓库
%run scripts/render_play.py --ckpt runs/base_v2/last.pt \
    --live --steps 0 --no-stop-on-fall --vx 0.5 --width 480 --height-px 270
```

- `--steps 0` 表示一直跑，按 Jupyter 的 ■ 中断；
- 实时看建议加 `--no-stop-on-fall`，否则第一次摔倒就停；
- 如果这个内核之前已经 `import mujoco` 过，`MUJOCO_GL` 可能已被固定成别的
  后端，重启内核再运行；
- 画面直接刷新在输出单元格里，帧率约 3–8 fps（480×270，取决于机器负载）；
- 重新运行这一格会重新加载 checkpoint，适合训练中隔一段时间看一次最新策略。

### 3.3 训练中看最新权重

训练和渲染是两个进程，互不影响。训练每隔 `--save-interval` 写一次
`runs/<exp>/last.pt`；另开一个 notebook 单元格重复运行 3.2 的命令即可，
每次都会读到最新的 `last.pt`。

如果显存/内存紧张，可以停掉渲染单元格，不影响训练。

---

## 4. 可选：浏览器里的真交互窗口（Xvfb + noVNC）

如果一定要鼠标拖拽、键盘控制的 MuJoCo 窗口，可以在服务器上跑一个虚拟
X server，把整个屏幕通过 noVNC 映射到浏览器。这个方案不依赖远程桌面，
只占用一个 TCP 端口。

```bash
sudo apt-get install -y xvfb x11vnc novnc websockify

# 1) 虚拟屏幕
Xvfb :20 -screen 0 1280x800x24 &
export DISPLAY=:20

# 2) VNC 服务
x11vnc -display :20 -forever -nopw -rfbport 5900 &

# 3) 把 VNC 转成网页（6080）
websockify 6080 127.0.0.1:5900 &
```

然后本机做端口转发：

```bash
ssh -L 6080:127.0.0.1:6080 <user>@<server>
```

浏览器打开 <http://127.0.0.1:6080/vnc.html>，点 Connect 就能看到虚拟屏幕。
在里面运行任何需要窗口的程序即可，例如：

```bash
DISPLAY=:20 python -m mujoco.viewer --mjcf assets/wheelbipe/wheelbipe_render.xml
```

注意：

- `-nopw` 只适合内网/端口转发场景，不要把 5900/6080 直接暴露公网；
- 窗口渲染仍然走 Mesa 软件 GL（`LIBGL_ALWAYS_SOFTWARE=1` 可显式指定），
  分辨率越高越卡；
- 这条路只是“把桌面塞进浏览器”，日常看训练用第 2、3 节就够了。

---

## 5. 常见问题

**`mujoco.Renderer` 报 GL 错误 / `MUJOCO_GL` 相关**
先确认 `libosmesa6` 已安装，并让脚本自己设置环境变量（`render_play.py`
在 `import mujoco` 之前就设了 `MUJOCO_GL=osmesa`）。手动测试：

```bash
MUJOCO_GL=osmesa python - <<'PY'
import mujoco
m = mujoco.MjModel.from_xml_path("assets/wheelbipe/wheelbipe_render.xml")
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 240, 320)
r.update_scene(d)
print(r.render().shape)
PY
```

**为什么不用 `MUJOCO_GL=egl` / GPU 渲染？**
本容器的 `libEGL.so.1`、`libglapi_musa.so` 是 0 字节的占位文件，MUSA EGL
加载会直接报 `file too short`。OSMesa 是纯 CPU 的，稳定且不占 MUSA 显存。

**mp4 打不开**
`imageio-ffmpeg` 自带 libx264；如果浏览器不支持，转成 GIF 或 H.264
baseline：

```bash
ffmpeg -i play.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart play_web.mp4
```

**TensorBoard 端口被占用**
换 `--port 6007`，SSH 转发也相应改端口。

**Jupyter 内核里 `import mujoco` / `torch_musa` 失败**
内核必须选 **wheelleg (.venv)**，不是系统 `python3`。检查：

```python
import sys; print(sys.executable)
```

应该指向 `/workspace/RL_Wheel_leg/.venv/bin/python`。
