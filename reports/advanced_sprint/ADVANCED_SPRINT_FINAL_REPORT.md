# TEAM HIND / RUDRA advanced sprint founder review

The local sprint measured a 705K numerical reference, added a verified WebGPU RMSNorm operation, bounded browser weight downloads, added a Studio entry point for consented local browser compute, and produced scaling and tokenizer diagnostics. The acceptance matrix tracks incomplete implementation and all physical gates. [Acceptance matrix](ACCEPTANCE_MATRIX.md)

## 705K numerical correctness

The registered decoder has 705,408 trainable parameters. Three seeds each ran three CPU reference rounds covering 172 valid targets and cursor position 7. From the same seeded weights, the fixed single-window reference computes FP32 loss sums and gradients, accumulates those sums in ordered FP64, normalizes by valid targets once, casts to FP32, clips globally and keeps the configured AdamW and scheduler. The raw diagnostic artifact contains per-tensor gradients, moments, effective updates, norms, losses and the cursor.

The original pooled FP32 criterion failed for seed 101 at `atol=2e-5, rtol=0.001`. The original partitioned and new single-window arms both reached `5.929451435804367e-5` maximum absolute weight difference and a normalized tolerance ratio of `1.939446`. The corresponding pooled-versus-partitioned FP64 error was `2.10675227263479e-13`. An explicit replacement decision would require a distributed implementation of the candidate, replay and cross-backend measurements. [Numerical contract and reproduction](../../documentation/PHASE_06_NUMERICAL_CONTRACT.md)

The decoder now rejects missing or extra gradient names, wrong shape or dtype, non-strided layout, mismatched device and nonfinite values before touching the current gradient or optimizer state. The regression test verifies unchanged parameters, gradient objects, optimizer step and scheduler counter after rejection.

## Compute and transport

Chrome on the Intel WebGPU adapter passed RMSNorm forward, input-gradient and weight-gradient comparisons with PyTorch, including test rows with zero and small inputs. The maximum scaled error ratios were `0.01052`, `0.04573` and `0.05304`, respectively, against a maximum accepted ratio of 1 for this fixture. The kernel used 24,992 bytes of explicit buffers, spent 0.262 ms in the timed GPU pass and 11.732 seconds end to end on the passing run. The first run reached the 8-second deadline. The second used a bounded 30-second QA deadline. Complete browser training remains CPU-backed. Prior WebGPU evidence covers QKV projection. [Phase 06 WebGPU evidence](../phase06/webgpu.json)

Browser weight downloads issue no more than two chunk reads at a time and verify each chunk and the complete artifact before caching or compute. At 100 ms RTT and 10 Mbps, the deterministic download model measured 273.69 ms of virtual time versus 473.69 ms for serial reads on the same 92,112 bytes. At 20 ms and 50 Mbps it measured 54.74 vs. 94.74 ms. At 200 ms and 5 Mbps it measured 547.38 vs. 947.38 ms. At 300 ms and 1 Mbps it measured 1,336.90 vs. 1,936.90 ms. The simulation covers response order, interruption, corruption and checked cache reuse. All scenarios use four requests and the same payload. This experiment models RTT and shared payload bandwidth for downloads.

The Phase 06 browser baseline used 266 valid tokens, 11.65 seconds, 22.8 tokens/s and 1,939,228 bytes of application payload on one workstation. The Phase 06 native worker committed three local CPU rounds and three local GTX 1650 rounds. It uses the installed runtime and loopback pairing. The previously measured Windows CUDA PyTorch directory was 4,210.6 MiB. A remote native distribution would need a separate verified package, integrity manifest and explicit installation consent. This sprint rebuilt the lightweight v1.1 FP64 worker package, which measured 33,380 bytes and passed its manifest verification. [Phase 06 browser measurements](../phase06/browser_measurements.json) · [Native CPU evidence](../phase06/native_cpu.json) · [Native CUDA evidence](../phase06/native_cuda.json)

This sprint's native reruns committed three rounds and 159 valid tokens per device. The CPU run used 16.15 seconds end to end, with 114.76 ms reported compute. The GTX 1650 run used 24.77 seconds end to end, with 1,643.62 ms reported compute and 16.876 MiB peak allocated VRAM. The first CUDA attempt stopped at the existing RAM guard. The isolated retry completed with the original resource limits. These debug runs include startup and loopback transport.

## Studio, leadership and cluster

Studio Training shows whether a local worker has connected and prepares a loopback browser invitation for the active shared run. The worker still requests access, receives founder approval and explicitly consents in its own browser tab. Active or reserved slots remain visible through Connect. Shared run creation, native self-launch and full recovery controls remain open.

The Chrome rerun used the Studio action for one worker and the existing Connect path for the other. It committed ten updates and 266 valid training tokens over five rounds on one machine. Timing from scheduler resume was 39.115 seconds, or 6.80 tokens/s. It transferred 1,943,354 application payload bytes. The local worker used a 25% approved duty target and the second worker used 80%, so the run supplies functional evidence and the timing remains specific to this configuration. The independent audit checked accepted updates and checkpoint replay, with final training loss 5.884518 and validation loss 5.907138. The review ZIP includes the actual Studio Training screenshot and sanitized run evidence.

The existing Connect scheduler supports solo compute, two-slot joining and recovery at assignment boundaries. Three-to-five worker simulation, adaptive scheduling, and Local SGD or DiLoCo work remain open. The existing SQLite authority provides local fencing and planned same-workstation transfers. The initial Windows migration test advanced both epochs and timed out at epoch 3, round 26, with leases reissued for the following round. The clean rerun passed the unchanged migration test and its exact reference comparison. The durable cross-host authority and production failover remain open.

## Workstation and foundation readiness

The workstation reported Windows 11 Home, an i5-11300H with 4 physical cores and 8 logical processors, 7.79 GiB usable RAM with approximately 562 MiB available at preflight, 137.69 GiB free on the system drive, a GTX 1650 with 4,096 MiB VRAM and 3,594 MiB free, and Python 3.12.9. Probes ran with bounded inputs and without installing a new training runtime.

The versioned scaling catalog reports 22,624 and 705,408 for the existing architectures. The three planning-only presets contain 984,192, 2,853,312, and 9,999,680 parameters. The generated estimates cover FP32 weights, gradients, AdamW moments, selected activation buffers, checkpoint tensors and per-round transferred tensor bytes. Peak memory, sustained throughput and training quality for these future sizes remain unmeasured.

The two ByteBPE diagnostics each preserved all ten original English, Gujarati, Hindi, code and mathematics samples exactly. The 384-ID tokenizer used 92 Gujarati and 93 Hindi tokens across two samples per language. The 512-ID tokenizer used 109 tokens for each of those language pairs. The tokenizers have different training corpora, so the measured differences do not isolate vocabulary size. Both retain existing checkpoint identity. This sprint reused the bounded approved corpus and the existing held-out loss and generation entry points. Dataset expansion, broader contamination testing, held-out coding and arithmetic tasks, and instruction capability remain open.

The next research sequence is to verify multilingual corpus quality and contamination, establish a base-language held-out loss and completion baseline, and compare scaling presets at equal token budgets. After a base model passes its evaluation, evaluate structured instruction examples, then coding and mathematics, then tool calls and personal or agentic capabilities. Alternate architectures and objectives need their own versioned identities, restart tests and baseline comparisons. ARJUN remains the experimental display name.

## Founder decisions and physical verification

- Retain the original 705K gate until a replacement implementation and its new acceptance evidence are reviewed.
- Use the checklist once two consenting physical participants are available. It covers the exact five-round debug pilot, distinct slot contributions, sanitized export and read-only audit, plus prerequisites for 705K, native onboarding, cross-host handoff and more devices. [Physical verification checklist](../../documentation/ADVANCED_SPRINT_PHYSICAL_VERIFICATION.md)

## Verification and Git

- The starting Windows suite recorded 177 passes and one timeout in the existing local migration case. The Windows rerun passed all 180 tests. Ruff, dependency consistency and the relevant JavaScript syntax checks passed.
- GitHub CPU CI passed 176 tests with four deselected on source commit `9c1327ad05839f2bd9e17b829fb3577db1c9d374` on the private `feature/rudra-advanced-development` branch. [CPU CI run](https://github.com/PAIN09x/RUDRA/actions/runs/48297765954)
- The review ZIP is a local artifact with SHA-256 checksums. It contains selected changed source, tests, sanitized measurements and Studio screenshots. The pre-push audit covered changed paths, expected private repository visibility and common credential patterns. Existing historical report modifications and deletions stayed outside the sprint commits.
