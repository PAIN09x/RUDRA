# Manual Learning Guide — Phase 00

Welcome to **INDIAN AI LAB**. You are building this engineering system while studying programming and AI from the ground up with the *Zero to LLM Engineer* textbook series. You do **not** need to finish all four books before running the working Phase 00 prototype—use this guide to connect every piece of code we built to the concepts you are learning.

---

## Textbook Alignment (*Zero to LLM Engineer*)
- **Volume 01 — Computer & Python Foundations:** Interpreters, PATH, `.venv`, `pip`, files/folders, JSON, and running commands in PowerShell.
- **Volume 02 — Advanced Python & Software Engineering:** `src/` package layout, modules, functions, type hints, error handling, `pytest`, `ruff`, and Git.
- **Volume 03 — Mathematics for AI:** Vectors, matrices, matrix multiplication (`@`), gradients (derivatives), and cross-entropy loss.
- **Volume 04 — Neural Networks & PyTorch:** `torch.Tensor`, CPU vs GPU VRAM, `nn.Module`, forward pass, `loss.backward()`, `optimizer.step()`, and SafeTensors checkpoints.

---

## Core Concepts Explained Simply

### 1. What Python Does
Python is the programming language that reads our `.py` scripts and tells the operating system (Windows) and math libraries (PyTorch/NumPy) what steps to execute.

### 2. What a Virtual Environment (`.venv`) Is
Your computer has multiple global Python versions (3.12 and 3.14) with many unrelated packages. A **virtual environment** (`C:\INDIAN_AI_LAB\.venv`) is a private, self-contained Python folder just for this project so installing or upgrading a library here never breaks anything else on your laptop.

### 3. What `pip` Does
`pip` is Python's package manager. It downloads verified libraries (like `torch`, `numpy`, `psutil`, `pytest`) from official package indexes into `.venv` and checks that their versions agree (`pip check`).

### 4. What PyTorch Is
PyTorch (`torch`) is an open-source deep learning library. It gives us fast multi-dimensional arrays (tensors), automatic differentiation (computing gradients for us), neural network building blocks (`torch.nn`), and optimizers (`AdamW`).

### 5. What a Tensor Is
A **tensor** is a grid of numbers:
- 0D tensor: a single number (scalar, e.g., loss `1.38`).
- 1D tensor: a list of numbers (vector, e.g., 16 input features).
- 2D tensor: a table of numbers (matrix, e.g., a batch of 64 samples × 16 features).

### 6. What CPU and GPU Do
- **CPU (Intel Core i5-11300H, 4 cores / 8 threads):** Great at complex sequential decisions, running Windows, reading files, and managing Python code.
- **GPU (NVIDIA GTX 1650):** Has hundreds of smaller math cores designed to multiply thousands of numbers in parallel—making matrix operations and neural network training much faster.

### 7. What VRAM Means
**VRAM** (Video RAM) is the dedicated high-speed memory soldered directly onto your GPU (`4096 MiB` = `4 GiB` on GTX 1650). Data must be copied from System RAM (`8 GB`) into GPU VRAM (`.to("cuda")`) before the GPU can compute on it. Because 4 GB is tight, we must always monitor VRAM usage carefully.

### 8. What a Neural Network Is
A neural network is a stack of mathematical layers (`Linear` matrix multiplications + non-linear activations like `GELU`) with adjustable numbers called **weights** (parameters). At the start of Phase 00, our `SmokeMLP` weights are **randomly initialized**—it knows nothing yet!

### 9. What Forward Propagation Is
**Forward propagation** (`logits = model(x)`) passes an input batch through every layer of the network from left to right to produce raw prediction scores (`logits`) for each class.

### 10. What Loss Measures
**Loss** (here, **cross-entropy loss**) is a single number measuring how wrong the model's predictions are compared to the true labels. High loss = bad guesses (~`1.39` for random guessing across 4 classes, since $\ln(4) \approx 1.386$). Lower loss = better predictions.

### 11. What Backward Propagation Does
**Backward propagation** (`loss.backward()`) uses calculus (the chain rule) to compute a **gradient** for every weight—telling us which direction (up or down) and how strongly nudging each weight would decrease the loss.

### 12. What an Optimizer Updates
The **optimizer** (`AdamW`) reads those gradients (`param.grad`) and actually updates the weights (`optimizer.step()`), taking small controlled steps (controlled by the **learning rate**) so the network improves over many batches.

### 13. Why Checkpointing Matters
Training takes time and electricity. **Checkpointing** saves the learned weights safely to disk (`model.safetensors`) with a `manifest.json` and SHA-256 fingerprint so we can verify integrity, reload the exact model later for inference, and avoid losing work (or loading corrupted/unsafe files).

### 14. How Automated Tests Verify Behavior
Automated tests (`pytest`) run tiny, repeatable experiments automatically—checking that math matches known answers, invalid/tampered checkpoints are rejected, missing GPUs fall back cleanly to CPU, and our smoke model genuinely lowers its loss when trained.

---

## Hands-On Exercises (`learning/phase00/`)
After reading the sections above, open `learning/phase00/EXERCISES.md` and run both beginner scripts:
1. `.\.venv\Scripts\python.exe learning\phase00\ex01_mini_hardware_report.py`
2. `.\.venv\Scripts\python.exe learning\phase00\ex02_manual_nn_smoke.py`
