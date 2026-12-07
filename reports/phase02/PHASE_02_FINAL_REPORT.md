# TEAM HIND — RUDRA Phase 02 founder review

## Hardening baseline

Phase 01.1 cleared H01–H13. Transaction tests injected failures from batch loading through checkpoint publication, including an OOM after optimizer mutation. Separate CPU and GTX 1650 processes reproduced the dropout run at steps 5 and 6 with byte-identical model and optimizer files, matching scheduler, RNG, cursor, counters, and validation. Legacy prefix-only Phase 01 fingerprints require their original engine or a new run on the hardened engine. The small training benchmark measured a lower CUDA allocation peak and a higher CPU working set. See the [hardening report](../phase01_1/PHASE_01_1_REPORT.md).

## Pilot and provenance

`python_pilot_v001` uses version 1.0.0 and Python 3.12.9. Its SHA-256 fingerprint is `054d88eb2557601b8e983a4e755afe52b620df8a90e71ed4321ff65dceb52c92`. Verification checked 12 artifacts totaling 78,312 bytes, including five data shards.

| Source | License treatment | Retained |
| --- | --- | ---: |
| TEAM HIND collections, numerics and parsing examples | Original internal fixture notice | 6 |
| ItsDangerous 2.2.0 at `096c8d42545d3b68ea21a4f890fb2b2d8979c0bd` | BSD-3-Clause, pinned notice and blob IDs | 8 |

The factory processed 15 files, retained 14, rejected one comment-only file, and found zero exact or near duplicates in this pilot. It screened two private reference solutions from separate local storage. The grouping experiment seeded one exact and one near duplicate across repositories and verified their isolation. [Pinned external notice](https://github.com/pallets/itsdangerous/blob/096c8d42545d3b68ea21a4f890fb2b2d8979c0bd/LICENSE.txt)

| Split | Retained | Groups | Actual share |
| --- | ---: | ---: | ---: |
| Train | 10 | 2 | 71.4% |
| Validation | 2 | 1 | 14.3% |
| Test | 2 | 1 | 14.3% |

A manual eight-file external allowlist kept licensing review bounded. The 14-record corpus is below the exploratory 1,000–5,000 target. The held-out splits contain original fixtures and validate pipeline isolation. Static confidentiality and quality filters are heuristic. Approximate near-duplicate discovery uses the versioned 85% Jaccard policy.

## Measured experiments

| Experiment | Processed / retained | Input / verified output bytes | Seconds | Peak sampled RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 01 · Original fixtures | 7 / 6 | 4,399 / 16,913 | 0.281 | 27.715 |
| 02 · Licensed pilot | 15 / 14 | 48,978 / 78,312 | 93.984 | 39.504 |
| 03 · Independent licensed rebuild | 15 / 14 | 48,978 / 78,312 | 96.203 | 37.910 |
| 04 · Duplicate and leakage | 5 / 3 | 4,132 / 9,729 | 0.359 | 29.770 |
| 05 · Streaming reader | 2,800 reads | 9,233,600 normalized code bytes read | 2.893362 | 30.281 |
| 06 · Restart after injected interruption | 7 / 6 | 4,399 / 16,913 | 0.297 | 30.473 |
| 07 · Manifest tamper rejection | — | 5,393 modified manifest bytes | 0.016428 | — |

The licensed build processed 0.1596 files/s including network time. Input bytes include notices and reference screening. The rebuild reproduced the same manifest bytes and verified shard hashes. The streaming run reread the five pilot shards 200 times and started at 30.207 MiB RSS, so this measures iteration on a small corpus. The interrupted run left no published dataset and its retry reproduced the fixture fingerprint.

## QA and review

The full workstation suite passed 79 tests with no skips in 115.45 s. A prior run stopped its CUDA worker at 227.6 MiB of available RAM, below the existing 256 MiB floor. The retry passed with the same floor. Ruff and pip check passed. The three PowerShell launcher scripts parsed successfully.

- `./scripts/start_dataset_factory.ps1` builds, verifies and reports from PowerShell.
- `./scripts/run_phase02.ps1` runs the same dataset workflow directly.
- `./scripts/run_phase02_tests.ps1` runs dependency, lint and test checks.

The local HTML report is `reports/phase02/RUDRA_DATASET_REPORT.html`. The review archive is `reports/phase02/RUDRA_PHASE_02_REVIEW.zip`. The archive contains source changes, sanitized reports, measured experiments, and verified integrity metadata. Local copyrighted source files, private evaluation material, checkpoints and environments stay outside the archive.

## Proposed Phase 03 scope

After founder approval, fit a scratch BPE tokenizer on the verified training split. Version its vocabulary, merges and special tokens. Test round trips for Python indentation, Unicode and symbols, and use the held-out splits to measure compression and coverage. Phase 03 remains unauthorized.

## GitHub

RUDRA is private. PR #1 remains open against `main` at `d477ddb` with successful CPU checks. Phase 02 is stacked on that branch. The verified Phase 02 implementation commit is `f626000b1e947f6868dd289f663fe9543a9d2d20` on `feature/phase-02-dataset-factory`. GitHub's `cpu-qa` job passed for the implementation commit. `main` remains at `428d53afe1b507cb8ae4dc0a7d6af1bff604ea23`. [PR #1](https://github.com/PAIN09x/RUDRA/pull/1) · [Phase 02 CI](https://github.com/PAIN09x/RUDRA/actions/runs/47759941914)

## Acceptance gates

| Gate | Status | Evidence |
| --- | --- | --- |
| D01 | PASS | Phase 01.1 H01–H13 passed at the approved hardening gate. |
| D02 | PASS | Phase 00 and Phase 01 regression suites passed, including fresh-process CUDA resume. |
| D03 | PASS | Strict schema 1.0.0, deterministic record IDs, quality fields, and separate attribution. |
| D04 | PASS | Original fixtures, pinned local Git fixture, and eight real pinned GitHub blobs. Byte, size, deadline, and rate-limit handling verified. |
| D05 | PASS | One verified BSD-3-Clause source and three internally authored fixture families; notice hashes and attribution verified. |
| D06 | PASS | AST, compile-only, UTF-8, binary and invalid input paths tested. |
| D07 | PASS | Secret patterns and literal credential assignments drive sanitized quarantine, with redaction tested. |
| D08 | PASS | One normalized exact duplicate removed in the duplicate experiment. |
| D09 | PASS | One near duplicate removed in the duplicate experiment; spacing, renaming, small edits and unrelated code checked. |
| D10 | PASS | The pilot split 14 records across four intact source groups. |
| D11 | PASS | The cross-repository experiment connected three fixture repositories without cross-split aliases. |
| D12 | PASS | Two separate local reference solutions screened. A test quarantined a copied private reference. |
| D13 | PASS | Five deterministic JSONL shards, plus attribution and notices, verified. |
| D14 | PASS | Pinned expected SHA-256 and all artifact hashes verified from the CLI. |
| D15 | PASS | Independent GitHub rebuild reproduced the manifest bytes, all artifact hashes and fingerprint. |
| D16 | PASS | 2,800 streamed records at 967.73 records/s; peak sampled process RSS 30.281 MiB. |
| D17 | PASS | Interrupt before publication left no dataset; retry reproduced the fixture fingerprint. |
| D18 | PASS | Manifest, modified and missing shards, incompatible schema and rehashed split overlap rejected. |
| D19 | PASS | All seven dataset commands tested. Installed rudra entrypoint verified the fingerprint and streamed five sample records. |
| D20 | PASS | Offline HTML and five embedded PNG charts generated from verified pilot output. |
| D21 | PASS | 79 passed, 0 failed and 0 skipped on the workstation; Ruff and pip check passed. |
| D22 | PASS | Private remote matches f626000b1e947f6868dd289f663fe9543a9d2d20. GitHub cpu-qa run 47759941914 succeeded. PR #1 remains open and the Phase 02 branch is stacked on d477ddb. |
| D23 | PASS | Gujarati learning guide and seven exercises, five technical guides, and architecture decision record. |
| D24 | PASS | 66-member review ZIP passed CRC checks and per-member SHA-256 verification against `SHA256SUMS.txt`. |
