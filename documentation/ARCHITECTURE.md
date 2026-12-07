# Architecture Overview — Phase 00

**Mission:** Built in India. Powered by its people.  
**Scope:** Phase 00 (Workstation Foundation, Hardware Verification & Training Smoke Test)

## 1. Phase 00 Module Architecture

```mermaid
flowchart TD
    CLI["cli.py (argparse CLI)"] --> HW["hardware/ (system_info, gpu_info, compatibility, benchmark)"]
    CLI --> TR["training/ (smoke_model, smoke_train)"]
    CLI --> ST["storage/ (checkpoint, manifest)"]
    HW --> VAL["utils/ (validation, logging)"]
    TR --> HW
    TR --> ST
    TR --> VAL
    ST --> VAL
    CFG["configs/ (hardware_limits.json, training_smoke.json)"] --> HW
    CFG --> TR
    TR --> CKPT["checkpoints/phase00_smoke/ (model.safetensors + manifest.json)"]
    HW --> REP["reports/phase00/ (audits, benchmarks, plots, final report)"]
    TR --> REP
```

## 2. Design Decisions for Consumer Hardware (4 GB VRAM / 8 GB RAM)
- **Strict Memory & Thermal Guards:** Both `compatibility.py` and `benchmark.py` inspect free system RAM, free GPU VRAM, and GPU temperature before allocating workloads.
- **FP32 Baseline:** Correctness tests and the first scratch MLP training run use `float32` by default because GTX 1650 (`sm_75`, Turing TU117) has no Tensor Cores and no native `bfloat16` acceleration.
- **Safe Serialization:** Model weights are saved using `safetensors` plus a JSON manifest with SHA-256 verification and atomic `os.replace()` staging—no `pickle` deserialization.
- **Weights-Only Scope:** Phase 00 checkpoints are explicitly tagged `weights_only_smoke` (`resumable_training_state: false`). Optimizer/scheduler/RNG/dataset-cursor resumption belongs to Phase 01.

## 3. Future Phases (Documented Only — Not Implemented in Phase 00)
- **Phase 01:** Local AI training engine (full resumable checkpoints, gradient accumulation, streaming/bounded data loaders).
- **Phase 02–04:** Coding dataset factory, custom Python tokenizer, and scratch Transformer sized for 4 GB VRAM.
- **Phase 05–09:** WAN host-worker communication, mathematically verified distributed training, Local SGD / DiLoCo, security hardening, and 4–5 PC private cluster runs.
- **Phase 10–13:** One-click contributor app, cloud/heterogeneous compute, post-training & coding evals, controlled pilot.
