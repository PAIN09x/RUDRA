# MASTER_BLUEPRINT.md — TEAM HIND / RUDRA

**Team Identity:** TEAM HIND  
**Platform Name:** RUDRA *(legacy Phase 00 working name: INDIAN AI LAB)*  
**Long-Term Mission:** Built in India. Powered by its people.  
**Future Foundation Model Name:** Undecided *(use neutral internal identifiers until finalized)*

## Dual-Product Vision

### Product A — RUDRA Research, Training & Distributed Computing
RUDRA supports local experiments and is designed to let trusted participants train shared models. The sequence starts with local multi-worker engineering, then two consumer PCs over a private internet connection, then a larger private cluster. An authorized compatible node can coordinate a run. The coordinator role is independent of GPU ownership, the administrator's identity and worker placement.

### Product B — Scratch-Trained Foundation Models
The long-term objective is to train general-purpose foundation models from random initialization and investigate new reasoning and model capabilities. Early experiments cover synthetic classification, Python sources and multilingual text. Research can extend architecture, objectives, dataset modalities, optimization, distributed algorithms, reasoning, evaluation and inference through versioned interfaces and explicit compatibility checks. Some extensions will require changes to core contracts and a controlled migration.

## Architectural Guardrails
1. **Consumer Hardware First:** Every design choice respects `4 GB` VRAM (`sm_75` Turing) and `8 GB` RAM constraints via bounded allocations, gradient accumulation, explicit precision handling (FP32 default), and strict memory/thermal checks.
2. **Cross-Cutting Pillars:**
   - **Security:** Safe serialization (`safetensors`), immutable checkpoint generations, SHA-256 integrity, input validation, least privilege, pre-push privacy audits.
   - **Testing:** Deterministic unit, integration, gradient accumulation, failure-injection, and resume verification tests.
   - **Reproducibility:** Fixed seeds, pinned dependencies, dataset fingerprints, full RNG/optimizer/scheduler/cursor state saving, and Git/GitHub workflows.
   - **Learnability:** Clear, readable Python modules paired with manual learning guides aligned with *Zero to LLM Engineer*.

## Current Scope

The local training engine supports deterministic streaming, gradient accumulation, bounded recovery, resumable checkpoints and offline reporting. Phase 02.1 adds research comparisons and versioned general text, source code, conversation, instruction and math records. Phase 03 adds scratch byte BPE, a next-token batch contract and local coordinator transfer and checkpoint portability contracts. Phase 03.1 verifies independent loopback workers and planned coordinator transfer for its small training tasks. Phase 04 adds a scratch decoder trained on a bounded pretraining corpus, local autoregressive generation and an experimental tensor exchange between independent CPU workers.

See the [decoder architecture and launchers](documentation/PHASE_04_FOUNDATION_MODEL.md), [Phase 02.1 and 03 contracts](documentation/PHASE_03_CONTRACTS.md) and the [development roadmap](DEVELOPMENT_ROADMAP.md).
