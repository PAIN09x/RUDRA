# DEVELOPMENT_ROADMAP.md — TEAM HIND / RUDRA

| Phase | Title | Status | Summary Scope |
| :--- | :--- | :--- | :--- |
| **Phase 00** | Workstation, Project Foundation & AI Training Smoke Test | **COMPLETED** | Environment audit, `.venv`, hardware detection, CPU/CUDA smoke tests, bounded benchmarks, scratch MLP smoke test, SafeTensors checkpointing, QA, learning guide (`428d53a`). |
| **Phase 01** | Official Rebranding, GitHub Integration & Local AI Training Engine | **COMPLETED** | TEAM HIND / RUDRA branding, `rudra` CLI, private GitHub repo + CPU CI, modular training engine, gradient accumulation, resource budgets, bounded OOM recovery, immutable resumable checkpoints, terminal monitor & offline HTML report. |
| **Phase 01.1** | Training Engine Hardening | **COMPLETED** | Optimizer-step transactions, rollback/replay, numerical checks, full dataset identity, fresh-process verification and a task adapter. |
| **Phase 02** | Coding Dataset Factory | **COMPLETED** | Reviewed Python sources, deduplication, quality filtering, deterministic grouped train/validation/test sharding and verified manifests. |
| **Phase 02.1** | Universal Research Foundation | See `CURRENT_STATUS.md` | Versioned corpus records, research adapters and controlled comparison. |
| **Phase 03** | Configurable Tokenizer & Host Contracts | See `CURRENT_STATUS.md` | Scratch multilingual byte BPE, next-token batches, portable checkpoints and a local coordinator state machine. |
| **Phase 03.1** | Local Multi-Worker Training | See `CURRENT_STATUS.md` | Train a shared small model with independent local workers and verify planned host migration. |
| **Phase 04** | Scratch Configurable Foundation Model | See `CURRENT_STATUS.md` | Train, checkpoint and generate from a configurable decoder. Verify token-weighted tensor exchange on a local workstation. |
| **Phase 05** | Two Physical PCs | Not Authorized | Start with the verified small shared workload on two physical PCs over an authenticated private network. Verify planned host transfer before extending to Transformer training. |
| **Phase 06** | General Distributed Training Engine | Not Authorized | Add versioned aggregation and verify numerical behavior against local baselines. |
| **Phase 07** | WAN Optimization, Local SGD & DiLoCo | Not Authorized | Measure communication-efficient methods over consumer links. |
| **Phase 08** | Replicated Coordination and Recovery | Not Authorized | Evaluate and integrate established coordination, automatic failover with quorum, security and failure recovery. |
| **Phase 09** | Private Four-to-Five-PC Cluster | Not Authorized | Validate shared training, observability and variable worker throughput. |
| **Phase 10** | RUDRA One-Click Application | Not Authorized | Ship a consent-driven contributor application after private validation. |
| **Phase 11** | Heterogeneous Compute | Not Authorized | Add compatible compute across different devices and environments. |
| **Phase 12** | Advanced AI Research, Post-Training & Agents | Not Authorized | Investigate reasoning, training objectives, post-training, evaluations and agent integration. |
| **Phase 13** | Controlled Public Platform | Not Authorized | Establish pilot governance, contributor onboarding and founder release approval. |

Shared training starts with the small models in Phase 03.1 and proceeds alongside foundation model experiments.
