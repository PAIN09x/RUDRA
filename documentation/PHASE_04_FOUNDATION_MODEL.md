# Phase 04 scratch decoder

RUDRA's Phase 04 model uses randomly initialized PyTorch parameters and trains on next-token cross-entropy. The experimental corpus combines original English, Python, Hindi and Gujarati fixtures with optional, approved, commit-pinned BSD Python files. The Phase 03 tokenizer remains available under its original artifact identity. TinyStories was reviewed at its pinned dataset revision under CDLA-Sharing-1.0, which is outside the corpus loader's approved license set. The optional Phase 04 source uses the already approved BSD-3-Clause subset. [TinyStories dataset card](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/README.md) · [Pinned Python source license](https://github.com/pallets/itsdangerous/blob/096c8d42545d3b68ea21a4f890fb2b2d8979c0bd/LICENSE.txt)

## Founder walkthrough

From the repository root, use the existing virtual environment.

~~~powershell
./scripts/start_foundation_model.ps1 -Device cpu
./scripts/start_foundation_model.ps1 -Device cuda -Steps 24
./scripts/run_phase04.ps1 -WithExternal -Cuda
./scripts/run_phase04_tests.ps1
~~~

The interactive launcher prints its configuration, trains to a midpoint, resumes from the verified committed checkpoint and accepts a prompt. The verification launcher writes `experiment.json` and an offline HTML report under its output directory. The QA launcher runs the fresh-process CUDA resume case in its own pytest process to preserve RAM headroom on the workstation. Omit `-WithExternal` for an offline corpus composed of original fixtures. Supply an unused output directory for each launch.

The same operations are available individually through the installed `rudra` command.

~~~powershell
rudra model init --output runs/my_decoder --preset initial --device cpu --steps 24
rudra model inspect --config runs/my_decoder/config.json
rudra model train --config runs/my_decoder/config.json --run-id my_decoder --stop-after-steps 12
rudra model resume --run-id my_decoder
rudra model evaluate --config runs/my_decoder/config.json --checkpoint checkpoints/phase01/my_decoder/step_000024 --split test
rudra model generate --checkpoint checkpoints/phase01/my_decoder/step_000024 --prompt "The village library" --max-new-tokens 24 --text
~~~

Checkpoint generations use the existing registry location. For a copied generation, provide `--tokenizer` explicitly. The model requires an identical tokenizer fingerprint and verifies SafeTensors artifacts, named shapes and dtypes before loading. Use temperature zero for greedy decoding. A positive temperature enables seeded sampling with optional `--top-k`. The CLI stops at EOS or the explicit token cap and checks the prompt plus requested continuation against the configured context. The default output contains token IDs and decoded text in JSON.

## Local contracts

| Component | Phase 04 behavior |
| --- | --- |
| Model | `scratch_decoder` configuration v1 controls vocabulary, width, layers, heads, SwiGLU width, context, dropout, RMSNorm epsilon, RoPE base, initialization standard deviation and tying. FP32 attention uses matmul, explicit causal and key padding masks, and softmax. The tied head uses the embedding tensor directly. |
| Objective | `causal_next_token_v1` consumes Phase 03 document windows and an ignore-index convention for invalid targets. The existing engine divides accumulated gradients by the valid-target count. The deterministic sampler's cursor counts windows and exposure metrics count target positions. |
| Data | A bounded materialization of one train and one validation split uses the existing batch provider. Byte BPE fits from pretraining train only. Test evaluation is an explicit post-training action. Held-out sets measure loss on a small corpus. |
| Optimization | The existing AdamW and scheduler run with identity checks and the default 256 MiB RAM floor. Before committing updates, the engine estimates memory, probes the first real update, checks resources and restores step zero. CPU resident memory is sampled. CUDA allocator peaks cover allocated and reserved memory. |
| Checkpoints | The existing immutable SafeTensors generations preserve model, optimizer, schedule, RNGs, cursor and committed step. Versioned model/objective, dataset and tokenizer fingerprints bind the experiment. Resume checks the original training settings and device type. |
| Extension | New bounded decoder variants use the model config wired through the task's model factory. Another objective can implement `TrainingTask`, supplying its model factory, objective identity, loss sum, weighting and evaluation. Additional data sources enter through the universal corpus adapter. Alternative optimizers that serialize different state require a new verified checkpoint contract. |

The suggested presets are debug, initial and research. Use `model inspect` to see the actual parameter count for the fitted vocabulary, the byte estimates and the requested context. Phase 04 caps models at 4 million parameters and caps estimated activation size and optimizer steps. The report gives measured runs. A larger preset is subject to the same preflight.

## Shared training

The Phase 04 tensor-job contract identifies the run, epoch, round, slot, attempt, model, tokenizer, dataset, objective and the hash of a full checkpoint manifest. Workers produce named FP32 gradient sums with trusted valid-target counts. The bounded local exchange splits a SafeTensors payload into 16 KiB chunks and caps each complete payload at 512 KiB. The receiver validates sizes, the full payload digest, tensor names, shapes, dtypes and finiteness. Stable slot order and FP64 intermediate sums yield a token-weighted FP32 gradient.

The comparison launches two sequential CPU worker interpreters against the same verified debug model generation, then compares their aggregated gradients with one pooled batch. The parent exchanges chunks through a local directory. The existing Phase 03.1 loopback authority continues to use fixed numeric vectors and small JSON training checkpoints. Integration of binary tensor updates, full AdamW generation references and transactional round publication with that authority is required before a Transformer can resume shared training after coordinator migration. The Phase 04 bridge only commits its independent local experiment results. Physical computer and automatic failover testing remain future phases.
