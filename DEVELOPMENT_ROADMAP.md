# DEVELOPMENT_ROADMAP.md — TEAM HIND / RUDRA

| Phase | Title | Status | Summary Scope |
| :--- | :--- | :--- | :--- |
| **Phase 00** | Workstation, Project Foundation & AI Training Smoke Test | **COMPLETED** | Environment audit, `.venv`, hardware detection, CPU/CUDA smoke tests, bounded benchmarks, scratch MLP smoke test, SafeTensors checkpointing, QA, learning guide (`428d53a`). |
| **Phase 01** | Official Rebranding, GitHub Integration & Local AI Training Engine | **COMPLETED** | TEAM HIND / RUDRA branding, `rudra` CLI, private GitHub repo + CPU CI, modular training engine, gradient accumulation, resource budgets, bounded OOM recovery, immutable resumable checkpoints, terminal monitor & offline HTML report. |
| **Phase 01.1** | Training Engine Hardening | **COMPLETED** | Optimizer-step transactions, rollback/replay, numerical checks, full dataset identity, fresh-process verification and a task adapter. |
| **Phase 02** | Coding Dataset Factory | **COMPLETED — FOUNDER REVIEW** | Reviewed Python sources, deduplication, quality filtering, deterministic grouped train/validation/test sharding and verified manifests. |
| **Phase 03** | Custom Tokenizer | Not Authorized | Scratch-trained BPE/code tokenizer tailored for Python syntax, indentation, and symbols. |
| **Phase 04** | Scratch Coding Transformer | Not Authorized | Decoder-only Transformer from random weights, sized and tuned for 4 GB VRAM training & validation. |
| **Phase 05** | Host-Worker Communication Engine | Not Authorized | Authenticated host/worker protocol over WAN between founder PC and trusted peer PC. |
| **Phase 06** | Mathematically Verified Distributed Training | Not Authorized | Gradient/weight synchronization verified numerically against single-node baseline. |
| **Phase 07** | WAN Optimization, Local SGD & DiLoCo | Not Authorized | Communication-efficient outer/inner optimization for consumer internet links. |
| **Phase 08** | Reliability, Security & Fault Tolerance | Not Authorized | Peer dropout recovery, Byzantine/corruption checks, signed artifacts, strict sandboxing. |
| **Phase 09** | Private Four-to-Five-PC Cluster | Not Authorized | Multi-peer trusted cluster runs with observability and heterogeneous pacing. |
| **Phase 10** | One-Click Contributor Application | Not Authorized | Simple, safe, consent-driven desktop contributor app (only after core training works). |
| **Phase 11** | Cloud & Heterogeneous Computing | Not Authorized | Optional cloud burst nodes alongside consumer contributors. |
| **Phase 12** | Post-Training, Coding Evaluation & Agent Integration | Not Authorized | SFT/instruction tuning from verified recipes, HumanEval-style local benchmarks, CLI/IDE integration. |
| **Phase 13** | Controlled Community Pilot & Public Release | Not Authorized | Public pilot governance, contributor onboarding, transparent model/system release. |
