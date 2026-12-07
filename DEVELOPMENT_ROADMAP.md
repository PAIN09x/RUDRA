# DEVELOPMENT_ROADMAP.md — INDIAN AI LAB

| Phase | Title | Status | Summary Scope |
| :--- | :--- | :--- | :--- |
| **Phase 00** | Workstation, Project Foundation & AI Training Smoke Test | **AUTHORIZED (In Progress)** | Environment audit, `.venv`, hardware detection, CPU/CUDA smoke tests, bounded benchmarks, scratch MLP smoke test, SafeTensors checkpointing, QA, learning guide. |
| **Phase 01** | Local AI Training Engine | Not Authorized | Full training loop abstractions, optimizer/scheduler/RNG resumable checkpoints, deterministic data pipeline, micro-batching & memory budgeting. |
| **Phase 02** | Coding Dataset Factory | Not Authorized | License-clean Python code collection, deduplication, quality filtering, deterministic train/val/test sharding & manifests. |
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
