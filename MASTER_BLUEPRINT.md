# MASTER_BLUEPRINT.md — INDIAN AI LAB

**Working Name:** INDIAN AI LAB  
**Long-Term Mission:** Built in India. Powered by its people.

## Dual-Product Vision

### Product A — Distributed AI Computing & Training Network
A secure, consent-based distributed training network enabling trusted participants (starting with 2 consumer PCs over WAN, scaling to 4–5 PCs, and later controlled community contributors) to collaboratively train shared neural network models over standard internet connections without assuming unified physical VRAM or datacenter InfiniBand.

### Product B — Scratch-Trained Coding Language Model
An original coding-specialized language model trained from randomly initialized weights—initially specializing in Python, with future expansion to JavaScript, TypeScript, HTML, CSS, SQL, C, C++, Rust, Go, Java, and additional languages. External APIs or pretrained weights are never substituted for our scratch-training objective.

## Architectural Guardrails
1. **Consumer Hardware First:** Every design choice respects 4 GB VRAM (`sm_75` Turing) and 8 GB RAM constraints via bounded allocations, gradient accumulation, explicit precision handling (FP32 baseline), and strict memory/thermal checks.
2. **Cross-Cutting Pillars (From Phase 00):**
   - **Security:** Safe serialization (`safetensors`), SHA-256 integrity, input validation, least privilege, zero hidden processes.
   - **Testing:** Deterministic unit and integration tests with explicit hardware markers.
   - **Reproducibility:** Fixed seeds, pinned dependencies, manifest metadata, and Git checkpoints.
   - **Learnability:** Clear, readable Python modules paired with manual learning guides aligned with *Zero to LLM Engineer*.

## Phase 00 Scope Boundary
Phase 00 establishes only the verified workstation foundation, hardware detection, bounded benchmarks, first scratch-trained MLP smoke test, safe weight checkpointing, automated QA, and manual learning package. Coding datasets, custom tokenizers, Transformer architectures, and WAN distributed communication belong strictly to Phases 01–13.
