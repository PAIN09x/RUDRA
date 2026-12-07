# MASTER_BLUEPRINT.md — TEAM HIND / RUDRA

**Team Identity:** TEAM HIND  
**Platform Name:** RUDRA *(legacy Phase 00 working name: INDIAN AI LAB)*  
**Long-Term Mission:** Built in India. Powered by its people.  
**Future Coding Model Name:** Undecided *(use neutral internal identifiers until finalized)*

## Dual-Product Vision

### Product A — RUDRA Distributed AI Computing & Training Network
A secure, consent-based distributed training platform enabling trusted participants (starting with 2 consumer PCs over WAN, scaling to 4–5 PCs, and later controlled community contributors) to collaboratively train shared neural network models over standard internet connections without assuming unified physical VRAM or datacenter InfiniBand.

### Product B — Scratch-Trained Coding Language Model
An original coding-specialized language model trained from randomly initialized weights—initially specializing in Python, with future expansion to JavaScript, TypeScript, HTML, CSS, SQL, C, C++, Rust, Go, Java, and additional languages. External APIs or pretrained weights are never substituted for our scratch-training objective.

## Architectural Guardrails
1. **Consumer Hardware First:** Every design choice respects `4 GB` VRAM (`sm_75` Turing) and `8 GB` RAM constraints via bounded allocations, gradient accumulation, explicit precision handling (FP32 default), and strict memory/thermal checks.
2. **Cross-Cutting Pillars:**
   - **Security:** Safe serialization (`safetensors`), immutable checkpoint generations, SHA-256 integrity, input validation, least privilege, pre-push privacy audits.
   - **Testing:** Deterministic unit, integration, gradient accumulation, failure-injection, and resume verification tests.
   - **Reproducibility:** Fixed seeds, pinned dependencies, dataset fingerprints, full RNG/optimizer/scheduler/cursor state saving, and Git/GitHub workflows.
   - **Learnability:** Clear, readable Python modules paired with manual learning guides aligned with *Zero to LLM Engineer*.

## Current Scope (Phase 01)
RUDRA is currently a verified **local training foundation** with modular training orchestration, deterministic synthetic data streaming, mathematically verified gradient accumulation, resource budgets, bounded OOM recovery, immutable resumable checkpoints, live terminal monitoring, offline HTML reporting, and private GitHub synchronization.
