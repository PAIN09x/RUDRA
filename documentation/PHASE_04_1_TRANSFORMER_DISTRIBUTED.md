# RUDRA persistent distributed Transformer

Run the three-round debug experiment from the repository root.

~~~powershell
.\scripts\run_phase04_1.ps1
~~~

The launcher prepares an offline scratch corpus and tokenizer. It compares an uninterrupted run with a Host A → Host B → Host A run. Workers run sequentially as independent CPU processes to fit the workstation's memory budget. For the exact 705,408-parameter configuration, supply an approved Phase 04 artifact directory with 512 tokenizer IDs.

~~~powershell
.\.venv\Scripts\python.exe -m indian_ai_lab.cli model init --artifacts $ApprovedInputs --output runs/decoder_705k_inputs --preset initial --device cpu --steps 3
.\.venv\Scripts\python.exe -m indian_ai_lab.distributed.decoder_verification --config runs/decoder_705k_inputs/config.json --output runs/decoder_705k_verification
~~~

SQLite leases bind workers to a slot, attempt, epoch, model version and checkpoint reference. The run identity pins the architecture, tokenizer, corpus and document-window assignment fingerprint. Workers load verified weights over loopback and read locally provisioned corpus and tokenizer artifacts. They compute named FP32 gradient sums with masked padding. The worker and the coordinator independently verify the expected valid-target count. The comparison runs the decoder in evaluation mode to control dropout.

Control messages retain the Phase 03.1 32 KiB JSON bound. SafeTensors artifacts travel as binary frames with explicit offsets, lengths and a terminator. The receiver checks size, order, SHA-256, tensor names, shapes, dtype and finiteness before committing a reference. A local tensor_limits.json file can set chunk_bytes, artifact_bytes, in_flight_bytes and timeout_seconds for both loopback ends. Staging files are removed after ordinary connection interruptions. A hard process or host crash can leave unreferenced artifacts on disk.

The coordinator uses FP64 intermediate sums in stable slot order, divides by total valid targets, and applies global clipping before one AdamW update and one scheduler update. SQLite commits the reference to a complete immutable generation, including RNGs and training cursor, alongside the applied ledger. Two distinct local copies are verified. The original Phase 03.1 workloads keep their wire and checkpoint contracts.

For transfer, the administrator pauses scheduling at a committed boundary. The source coordinator stops. The target verifies the ticket, full generation and ledger, then atomically advances the epoch in the same SQLite authority. The previous host cannot restart as coordinator. This experiment uses one Windows workstation and separate coordinator processes.

| Measurement | Debug | Initial |
| --- | ---: | ---: |
| Trainable parameters | 22,624 | 705,408 |
| Committed CPU rounds | 3 | 3 |
| Valid target exposures | 159 | 172 |
| Pooled-reference final model maximum delta | 2.52e-7 | 5.93e-5 |
| Pooled-reference final optimizer maximum delta | 7.45e-9 | 8.03e-7 |
| Validation loss | 5.95475 | 6.13183 |
| Full final checkpoint bytes | 316,999 | 8,520,659 |

Debug migration preserved model and optimizer tensors bit-for-bit. Scheduler and optimizer metadata, training cursor, RNGs and valid target counts matched. The migrated run peaked at 1,049.32 MiB process-tree RSS with 353.97 MiB minimum sampled available RAM.

The 705K pooled reference passed the gradient criterion of absolute tolerance 3e-5 and relative tolerance 1e-3. The final and next-step models exceeded their absolute tolerance of 2e-5 and relative tolerance of 1e-3. The optimizer tensors passed that model-state criterion. Scheduler and target counts matched. Floating-point batch partitioning changes summation order, and later optimizer steps can accumulate differences. The migration evidence covers the debug preset.
