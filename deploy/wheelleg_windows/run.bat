@echo off
cd /d %~dp0
if not exist .venv (
  py -3.10 -m venv .venv
  call .venv\Scripts\activate
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
python play_cpu.py --vx 0.2
pause
