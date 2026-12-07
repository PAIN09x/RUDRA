# TEAM HIND — RUDRA Phase 02.1 and Phase 03

## Acceptance

| Check | Result |
| --- | --- |
| Existing behavior and Python pilot | PASS. The pre-change suite passed 79 tests. The Phase 02 pilot verified 14 records and reproduced its existing fingerprint. |
| Universal records, provenance, RAM guard and split isolation | PASS. The original-fixture corpus verified 16/4/1 pretraining records and 3 instruction records. Independent builds produced the same fingerprint. Tests covered private evaluation identity and rejected leakage and tampering. |
| Independent research objective | PASS. Eight CPU steps with seed 101 and smoothing 0.1 produced validation loss 0.231441 versus 0.226818 for the baseline, with accuracy 1.0 in both arms. The single run provides no evidence of improvement. |
| Scratch BPE, training-only fit and token batches | PASS. Exact UTF-8 and Python whitespace round trips, deterministic serialization, malformed artifact rejection, and tokenizer compatibility verified. The language-model batch demo preserved document boundaries. |
| Portable checkpoint and host state | PASS in a local simulation. The coordinator moved from epoch 1 to epoch 2, rejected the stale writer and resumed from step 1 through step 2. Tests rejected duplicate updates, missing or corrupt files, and a two-voter partition without quorum. Return transfer was covered in tests. |
| Full local suite | PASS. 105 tests passed. Ruff and pip check passed. |
| Real CUDA on GTX 1650 | PASS. All three CUDA-only tests passed after correcting cold initialization. |
| Private synchronization | PASS. The source and review evidence are on `feature/phase-03-universal-foundation`, stacked on Phase 02 at `3fc7728`. The archive records exact remote and CPU CI results. |
| Review archive | PASS. The local ZIP includes the changed source, sanitized evidence and per-entry SHA-256 checks. |
| Third-party corpus or tokenizer comparison | SKIPPED. The multilingual pilot uses original fixtures and scratch BPE. |
| Physical-network transfer and automatic failover | SKIPPED. The Phase 03 work comprises local contracts and a simulation. |

## Tokenizer measurements

Fit used 16 pretraining documents and 1,197 UTF-8 bytes. The held-out English, Gujarati, Hindi, Python and mixed examples totaled 407 bytes and 212 tokens, yielding 1.920 bytes/token and 0.872 tokens per Unicode code point. The samples used 111 of 424 IDs (26.2%). Bytes/token was 1.42 for English, 2.60 for Gujarati, 2.70 for Hindi, 1.97 for Python and 1.32 for mixed text. All examples decoded exactly. The corpus is too small for language-wide compression claims.

| Requested vocabulary | Actual vocabulary | Encode bytes/s | Peak traced Python bytes during fit |
| ---: | ---: | ---: | ---: |
| 512 | 424 | 416,663 | 282,331 |
| 1024 | 424 | 478,843 | 280,437 |
| 2048 | 424 | 454,386 | 279,109 |
| 4096 | 424 | 383,011 | 279,381 |

Throughput is one run per configuration with 100 repeats over the same five examples. Peak memory is measured with `tracemalloc`. Round-trip peak was 6,991 traced bytes per row of the table. The repeated measurements describe this pilot and machine.

The CUDA-only run exposed a cold-start bug that the full suite masked by running earlier device operations. The smoke check now initializes CUDA before resetting memory counters.

## Reproduce from Windows PowerShell

Use fresh output directories for the corpus build and cluster simulation. The active Python environment is the existing `.venv`.

```powershell
./.venv/Scripts/python.exe -m pytest
./.venv/Scripts/python.exe -m pytest -m cuda
./.venv/Scripts/python.exe -m ruff check .
./.venv/Scripts/python.exe -m pip check
./.venv/Scripts/rudra.exe dataset verify --dataset-id python_pilot_v001
./.venv/Scripts/rudra.exe corpus demo datasets/processed/phase03_original_pilot
./.venv/Scripts/rudra.exe corpus verify datasets/processed/phase03_original_pilot
./.venv/Scripts/rudra.exe tokenizer train --dataset datasets/processed/phase03_original_pilot --artifact models/phase03_byte_bpe.json
./.venv/Scripts/rudra.exe tokenizer inspect --artifact models/phase03_byte_bpe.json
./.venv/Scripts/rudra.exe tokenizer encode --artifact models/phase03_byte_bpe.json --text 'RUDRA' --bos --eos
./.venv/Scripts/rudra.exe tokenizer decode --artifact models/phase03_byte_bpe.json --skip-special 256 82 85 68 82 65 257
./.venv/Scripts/rudra.exe tokenizer verify --artifact models/phase03_byte_bpe.json
./.venv/Scripts/rudra.exe tokenizer demo --artifact models/phase03_byte_bpe.json --output runs/phase03_tokenizer_demo.json
./.venv/Scripts/rudra.exe tokenizer batch-demo --dataset datasets/processed/phase03_original_pilot --artifact models/phase03_byte_bpe.json --output runs/phase03_batch_demo.json
./.venv/Scripts/rudra.exe tokenizer benchmark --dataset datasets/processed/phase03_original_pilot --output runs/phase03_tokenizer_benchmark.json
./.venv/Scripts/rudra.exe research --experiment configs/research_phase03.json --output runs/phase03_research.json
./.venv/Scripts/rudra.exe cluster plan --output runs/phase03_host_demo
./.venv/Scripts/rudra.exe cluster verify-migration-state --manifest runs/phase03_host_demo/migration.json --generation runs/phase03_host_demo/target/checkpoints/phase01/local_migration_demo/step_000001
```

Use the architecture and compatibility map for contract details and the future failover design. [Phase 02.1 and 03 contracts](../../documentation/PHASE_03_CONTRACTS.md)
