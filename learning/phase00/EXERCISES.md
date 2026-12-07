# Phase 00 Manual Learning Exercises

Run these standalone scripts from `C:\INDIAN_AI_LAB` using `.venv\Scripts\python.exe` after reading `documentation/MANUAL_LEARNING_GUIDE.md`.

## Exercise 1 — Simplified Hardware Report (`ex01_mini_hardware_report.py`)
Goal: Understand how Python, `psutil`, and `torch.cuda` inspect your CPU, RAM, and GPU without hiding errors.
```powershell
.\.venv\Scripts\python.exe learning\phase00\ex01_mini_hardware_report.py
```
**Challenge:** Try changing the script to also print free disk space on `C:\` using `shutil.disk_usage("C:\\")`.

## Exercise 2 — Minimal Neural Network From Scratch (`ex02_manual_nn_smoke.py`)
Goal: Write and run a complete 40-line PyTorch training loop (synthetic data -> `nn.Linear` -> `cross_entropy` -> `backward()` -> `step()`) and watch loss decrease with your own eyes.
```powershell
.\.venv\Scripts\python.exe learning\phase00\ex02_manual_nn_smoke.py
```
**Challenge:** Change the hidden layer size from `16` to `32`, or change the learning rate from `0.05` to `0.001`, and observe how fast the loss drops.
