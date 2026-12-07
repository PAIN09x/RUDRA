# RUDRA Local Training Engine Architecture — Phase 01

**Scope:** Local single-workstation training foundation (`TEAM HIND / RUDRA`, version `0.2.0`).

```mermaid
flowchart TD
    CLI["rudra CLI / indian-ai-lab CLI"] --> ENG["RudraTrainingEngine (training/engine.py)"]
    CFG["Phase01Config (training/config.py)"] --> ENG
    ENG --> DEV["DeviceManager (hardware/device_manager.py)"]
    ENG --> RES["ResourceBudget + Monitor (hardware/memory_budget.py, resource_monitor.py)"]
    ENG --> TASK["TrainingTask (model, data, loss weight, loss sum, evaluation)"]
    TASK --> DATA["Synthetic dataset + deterministic sampler + batch provider"]
    ENG --> OPT["AdamW + LambdaLR Scheduler"]
    ENG --> CKPT["Immutable Generations (storage/training_checkpoint.py, state_serialization.py)"]
    ENG --> MON["TerminalMonitorCallback + MetricsWriterCallback"]
    MON --> REP["Offline HTML + PNG Reports (monitoring/report_generator.py)"]
```

## Key Capabilities (Verified in Phase 01)
- **Model-Agnostic Loop:** `RudraTrainingEngine` separates configuration, device/precision validation, data streaming, optimization, callbacks, and immutable checkpoints so Phase 04's scratch Coding Transformer can plug in cleanly.
- **Exact Gradient Accumulation:** Micro-batch losses are weighted by `micro_batch_samples / window_total_samples`, producing mathematically equivalent gradients across equal, unequal, and partial accumulation windows.
- **Dataset handoff:** Phase 02 exports raw Python records with a resumable shard cursor. A later token pipeline can pass tensors of token IDs and targets into a task with a valid-token loss weight and task-owned metrics.
- **Provisional / Deferred Features:** Distributed WAN synchronization, DiLoCo, real code scraping, BPE tokenizers, and Transformers remain unimplemented (Phases 02–09).

## Phase 01.1 transaction boundary

Only a synchronized, finite optimizer and scheduler update advances committed counters. An initial step-zero generation anchors replay. Training tasks must keep mutable replay state in checkpointed model buffers, provider cursor state, or the captured RNGs. Evaluation should be read-only and returns a loss plus task-specific metrics. See the [hardening evidence](../reports/phase01_1/PHASE_01_1_REPORT.md).
