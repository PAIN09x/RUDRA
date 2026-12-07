# RUDRA Phase 02.1 and Phase 03 contracts

## Extension points

The audit found that `RudraTrainingEngine` already delegates model construction, objective weighting, loss, evaluation and data setup to `TrainingTask`. It consumes a replayable sampler cursor and uses AdamW, the scheduler, and `DeviceManager` directly. This phase names the callable model and evaluator contracts and types the existing accumulation provider. Changes to the optimizer state format, cursor semantics or device capabilities require explicit versioning and resume tests.

| Contract | Registered local implementation and compatibility |
| --- | --- |
| DatasetAdapter v1 | `universal` schema 1 provides UTF-8 documents for an explicit purpose and split with a pinned corpus fingerprint. Phase 02 Python ingestion retains its v1 artifact reader. |
| Tokenizer v1 | `byte_bpe_v1` accepts a validated BPE config and a trusted dataset adapter, saves merge ranks and identifies its actual vocabulary. |
| ModelFactory v1 | `experimental_mlp` uses the existing `ModelSpec` and builder. The task owns the checkpoint identity. |
| TrainingTask / Objective v1 | `classification_v1` and `label_smoothed_classification_v1` register capabilities and compatible model, dataset and devices. The objective returns summed loss and the task's batch weight supplies its denominator. |
| BatchProvider v1 | `StreamingBatchProvider` owns deterministic accumulation windows and cursor restore. The next-token contract streams document windows for a future language-model task. |
| Evaluator v1 | The callable in `TaskData` accepts the model, named split and device. The classification evaluator returns held-out cross-entropy and accuracy for both arms. |
| OptimizerFactory v1 | Existing `build_optimizer` accepts a model and validated `TrainingSpec`. AdamW is the checkpoint-compatible implementation. |
| CheckpointStore v1 | `full_training_generation` defines save, verify and restore. SafeTensors holds model parameters, buffers and optimizer tensors. JSON holds schedules, RNG and cursors. Token-aware model configs identify their exact tokenizer. |
| ComputeBackend v1 | Existing `DeviceManager` validates CPU/CUDA and precision and configures deterministic execution. Coordinator eligibility uses a separate resource claim with no GPU requirement. |
| Coordinator v1 | The local coordinator enforces membership, leader epochs, committed rounds and replica policy. A detached migration manifest binds the cluster snapshot to a verified checkpoint. |
| ResearchExperiment v1 | A versioned JSON selects two locally registered tasks, a hypothesis, a seed and a step cap. Results include config, task/model and dataset identities, held-out metrics, wall time, sampled peak process RSS and interpretation. |

The CLI selects trusted implementations through local wiring. Research tasks register local factories in `research.py`. Future adapters should declare schema and capabilities, define checkpoint compatibility, register a local factory and test the normal path and migration where applicable. Image, audio and multimodal extensions can introduce typed records and a modality-specific adapter and artifact contract. Text tokenization consumes the text-projection interface.

Future media schemas can reuse corpus provenance, sharding and split fingerprints. An image reference needs a pinned artifact hash, byte size, media type and validated decoded dimensions. Audio needs the artifact identity plus sample rate, channels and decoded frame count. A multimodal record needs an ordered set of versioned component references and alignment metadata where the objective requires it. Readers must bound decoded size and validate referenced artifacts before allocating tensors. Media decoding and multimodal batch formats remain future contracts.

## Corpus and tokenizer

Universal schema 1 supports `text` and `code` for pretraining and `conversation`, `instruction` and `math` for instruction data. Code carries a language identifier. Python goes through the existing static review pipeline. Math uses the bounded `exact_text_v1` verifier.

Each local source configuration declares `source_id`, `path`, `origin`, `revision`, `license_id`, `evidence`, `evidence_sha256`, `purpose` and `split`. Source and evidence paths are relative to the local input root. Origin uses a credential-free reference. Revision uses a full commit or content hash. The corpus build config uses `schema_version: 1`, `dataset_id` and `sources`, with optional `version`, `private_version`, `shard_count` and `min_ram_bytes`. Sources are reviewed before adding them to the configuration.

Build caps are 64 KiB per input/output row and 32 MiB for the combined raw inputs and published rows. RAM is checked during streaming. Each source maps explicitly to its split. The first 32 bits of the record ID assign a shard. A disk-backed index compares whole documents and selected prompts after whitespace folding and case folding. A match across public splits, purposes or the private boundary fails publication. Within a partition the first deterministic representative is retained. Private inputs contribute a versioned opaque fingerprint and stay outside published shards and license files. This duplicate policy covers canonical equality. Semantic near-duplicates and benchmark contamination still require corpus review.

`byte_bpe_v1` starts with byte IDs 0–255 and reserves BOS 256, EOS 257 and PAD 258. It learns on one purpose's training split, counts pairs within documents and breaks frequency ties by lexicographic numeric ID order. The manifest pins the fit configuration, training corpus fingerprint and counts, and every ranked merge. Actual vocabulary size includes base bytes and controls. Valid UTF-8 round-trips exactly with no normalization. The byte API preserves invalid byte sequences, and the string decoder rejects invalid UTF-8. Literal strings such as `<BOS>` remain ordinary text. Control insertion and removal require explicit flags. Bounded reference training fails when its byte or pair-scan limits are reached.

A next-token row predicts each following token within one document, beginning at BOS and ending at EOS. It carries the document ID, token offset and boundary flags. A mask excludes padding. The batch records valid-token count, sequence length, dataset fingerprint and tokenizer fingerprint. Token-aware model configs include algorithm, schema, fingerprint and vocabulary size in their checkpoints. Existing checkpoints without tokenizers remain valid for their original tasks.

## Planned coordinator transfer

1. The administrator authorizes an eligible target for the same cluster and run. The system checks membership and live capabilities.
2. The current coordinator stops issuing jobs. The current round finishes or the coordinator records explicitly aborted jobs.
3. The coordinator verifies a full committed generation and waits for replica durability receipts before acknowledging the round. The snapshot includes the committed round, applied update IDs, aborted jobs, membership and leadership epoch.
4. The destination receives the generation and detached manifest and verifies artifact sizes and SHA-256 values, the pinned manifest fingerprint and compatibility. A real runtime must verify worker device and resume requirements independently of the coordinator's hardware.
5. An authority validates final administrator approval pinned to the source, destination, epoch, membership, checkpoint and migration fingerprint. The authority advances the epoch in one transaction and revokes the previous coordinator's writes.
6. Workers obtain the new authority state and reconnect to the same run and model version. Stale epochs and replayed update IDs are rejected. Explicitly aborted work can be issued again in the new epoch.

The local simulation supplies trusted identities, reachability and durability claims in one process and copies a real checkpoint between two local directories. Its aggregation state records the simulated round and applied update count. An actual transport needs authenticated requests, trusted manifest distribution and persistent epoch and update-ledger storage. File hashes provide integrity against a pinned fingerprint. Authentication remains a future transport responsibility.

## Automatic failover design

Use heartbeats for failure detection and lag monitoring. A missed heartbeat triggers a quorum check. A coordinator and its storage writer must present the current fencing epoch on every mutation. A standby takes over only when a majority authorizes a new epoch and the committed generation is verifiable under the recorded replica policy. During partitions, a minority pauses writes and rejects stale leaders after reconnect. A two-voter cluster with no independent arbitration pauses on ambiguous loss of the other voter. Transport, replicated leases and consensus remain future work. Evaluate an established coordinator such as etcd or Consul before adding an automatic election.

The recovery-point target is zero acknowledged rounds lost when the agreed durability and failure assumptions hold. Work beyond the last acknowledged round can require replay. Recovery time depends on failure detection, quorum, replica transfer, verification and worker reconnect. Physical-network recovery time remains unmeasured.

Host eligibility includes RAM, disk, checkpoint schema, network, applicable power and thermal measurements, and administrator approval. An unmeasured sensor is represented as unknown, and policies can require a measurement. Future automatic thermal migration should use a configurable conservative threshold, a sustained observation period and a cooldown. With no eligible target, keep the last verified checkpoint and pause.

## Implementation map

| Files | Reason for the change |
| --- | --- |
| `data_factory/universal.py` | Add versioned record contracts, provenance and bounded local publication alongside Phase 02. |
| `tokenizer.py`, `data/token_batches.py` | Fit deterministic byte BPE and provide lossless encoding and document-bounded batches. |
| `training/task.py`, `data/batch_provider.py`, `training/engine.py` | Type the task boundaries and use the structural batch provider contract. |
| `research.py`, `configs/research_phase03.json` | Run an opt-in objective comparison with the same model and held-out evaluation. |
| `cluster.py`, `migration.py`, `storage/training_checkpoint.py` | Model coordinator authority, verify a portable checkpoint reference, and validate optional tokenizer metadata. |
| `hardware/compatibility.py` | Initialize the CUDA device before collecting smoke-check memory statistics in a fresh process. |
| `phase03_cli.py`, `phase03_demo.py`, `cli.py` | Expose launchers, original fixtures and demonstrations through the existing entry points. |
| `tests/unit/test_phase03_corpus_tokenizer.py`, `tests/integration/test_phase03_research_migration.py` | Check corpus isolation, losslessness, research extensibility, fencing and portable checkpoint restore. |
