# RUDRA Local Training Engine Architecture — Phase 01

**Scope:** Local single-workstation training foundation (`TEAM HIND / RUDRA`, version `0.2.0`).

```mermaid
flowchart TD
    CLI["rudra CLI / indian-ai-lab CLI"] --> ENG["RudraTrainingEngine (training/engine.py)"]
    CFG["Phase01Config (training/config.py)"] --> ENG
    ENG --> DEV["DeviceManager (hardware/device_manager.py)"]
    ENG --> RES["ResourceBudget + Monitor (hardware/memory_budget.py, resource_monitor.py)"]
    ENG --> DATA["build_synthetic_dataset + DeterministicEpochSampler + StreamingBatchProvider"]
    ENG --> OPT["AdamW + LambdaLR Scheduler"]
    ENG --> CKPT["Immutable Generations (storage/training_checkpoint.py, state_serialization.py)"]
    ENG --> MON["TerminalMonitorCallback + MetricsWriterCallback"]
    MON --> REP["Offline HTML + PNG Reports (monitoring/report_generator.py)"]
```

## Key Capabilities (Verified in Phase 01)
- **Model-Agnostic Loop:** `RudraTrainingEngine` separates configuration, device/precision validation, data streaming, optimization, callbacks, and immutable checkpoints so Phase 04's scratch Coding Transformer can plug in cleanly.
- **Exact Gradient Accumulation:** Micro-batch losses are weighted by `micro_batch_samples / window_total_samples`, producing mathematically equivalent gradients across equal, unequal, and partial accumulation windows.
- **Plugging In Phase 02 Coding Datasets:** Phase 02 will implement a tokenized shard provider matching `StreamingBatchProvider`'s `iter_accumulation_windows()` and `state_dict()`/`load_state_dict()` cursor interface without rewriting the core training loop.
- **Provisional / Deferred Features:** Distributed WAN synchronization, DiLoCo, real code scraping, BPE tokenizers, and Transformers remain unimplemented (Phases 02–09).
