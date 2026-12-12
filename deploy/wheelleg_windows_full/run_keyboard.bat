@echo off
cd /d %~dp0
if not exist .venv (
  py -3.10 -m venv .venv
  call .venv\Scripts\activate
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
python play_full_cpu.py --vx 0.1 --yaw 0.0 --height 0.23 --keyboard %*
pause
