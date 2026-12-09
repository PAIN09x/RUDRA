# TEAM HIND · RUDRA Phase 06 review

2026-12-09 · Distributed scratch Transformer training

RUDRA Connect committed five rounds of actual debug Transformer training in Chrome. Two independent browser workers on one workstation contributed 266 valid training tokens across ten accepted and committed updates. The 22,624-parameter scratch decoder used causal attention, RoPE, RMSNorm, SwiGLU, tied embeddings and the persistent RUDRA AdamW coordinator.

The original 705,408-parameter pooled FP32 state criterion remains **FAIL** at `atol=2e-5, rtol=0.001`. The reproduced three-round seed-101 final weight difference is `5.929451435804367e-5`. The corresponding FP64 comparison measured `2.10675227263479e-13`. Physical 705K training remains **BLOCKED** by the numerical gate. [Numerical contract](../../documentation/PHASE_06_NUMERICAL_CONTRACT.md)

## Local browser evidence

| Leased slot | Committed updates | Valid tokens | Compute | Artifact transfer |
| --- | ---: | ---: | ---: | ---: |
| Worker A, loopback | 5 | 109 | 116.4 ms | 6,200.4 ms |
| Worker B, loopback | 5 | 157 | 170.5 ms | 5,650.6 ms |

Scheduling resume through observation of the completed ledger took 11.65 s, or 22.8 valid tokens/s on this workload. The coordinator recorded 1,939,228 application payload bytes across both workers. Transfer times include request latency and local processing, and concurrent workers' times can overlap. The last round recorded training loss 5.884518 and validation loss 5.907138 on the debug fixture.

The final checkpoint reference was `470e201ef506aecc3096364c246056229a5aac32ae00d2b7586fb77803b9d05e`. Every generation and replica verified. Replaying the exact accepted gradients reproduced model, AdamW moments and metadata, scheduler, RNG and cursor exactly. The largest same-weight aggregate gradient error against PyTorch was `6.71e-8`. The maximum partition-matched model and AdamW moment differences across the five rounds were `5.22e-7` and `6.75e-9`. The maximum pooled-reference state criterion ratio was 0.01147. The debug model passed both comparisons. [Per-tensor reference audit](browser_reference.json) · [Browser measurements](browser_measurements.json)

Separate tests exercised a solo worker, a compatible join at the committed boundary, interruption during gradient staging, reassignment of the identical batch, stale submission rejection, an idempotent final receipt and restart with accepted updates pending. The HTTPS test carried real decoder weights and gradients through the existing TLS Gateway. It verified exact origin scoping, bounded routes and binary media type validation.

## Native and WebGPU measurements

| Installed backend | Rounds | Valid tokens | Compute | Minimum sampled available RAM | Process-tree RSS at completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch CPU | 3 | 159 | 169.9 ms | 814 MiB | 355.6 MiB |
| PyTorch CUDA | 3 | 159 | 795.6 ms | 587.8 MiB | 707.0 MiB |

CUDA on the GTX 1650 peaked at 16.876 MiB allocated and 22 MiB reserved. The final native telemetry sample recorded 59 °C and 0% device-wide GPU utilization after compute. The CPU and CUDA verification harness used the installed workspace runtime and local HTTP pairing. It transferred 869,696 and 869,750 application bytes. The installed Windows CUDA PyTorch directory measured 4,210.6 MiB. Browser participants need no native runtime. Remote native packaging and enrollment are unverified. [CPU measurements](native_cpu.json) · [CUDA measurements](native_cuda.json)

CPU matched the partition-matched reference exactly. The CUDA run's largest same-weight aggregate gradient difference was `7.45e-8`. Its final AdamW moment and effective update differences were `4.66e-9` and `1.58e-8`. The debug CUDA state passed both reference comparisons. [CPU reference](native_cpu_reference.json) · [CUDA reference](native_cuda_reference.json)

Chrome used a real Intel WebGPU adapter for the debug model's QKV projection. Forward output, input gradient and weight gradient matched the PyTorch fixture with zero observed absolute difference. The benchmark measured 0.065536 ms in the GPU pass, 3.7 ms for upload, 34 ms for readback and 265.2 ms end to end, including pipeline setup. It allocated 86,048 bytes of explicit buffers and verified cancellation before dispatch. Hardware device-loss testing was skipped. Complete browser training ran on CPU. [WebGPU measurements](webgpu.json)

## Physical acceptance

The first fixed-slot debug pilot reached public HTTPS readiness with scheduling paused. Both invitations expired before redemption. A read-only audit found zero enrolled devices, accepted updates, committed rounds and valid tokens. The pilot shut down. Physical acceptance requires two consenting laptops and five jointly committed debug Transformer rounds. [Physical attempt evidence](physical_acceptance.json)

## Studio and founder launch

The White Emerald interface shows the configured shared workload, committed valid tokens, per-device contributions, validation loss and checkpoint identity. The debug pilot uses the existing browser invitation flow. The launcher selects either Linear FP64 or the debug Transformer for a dedicated run. Studio exposes shared pause, resume and checkpoint inspection. The 705K option is gated. [Studio Overview](screenshots/studio-overview.png) · [Devices](screenshots/studio-devices.png) · [Participant](screenshots/participant.png)

```powershell
.\scripts\start_rudra_connect.ps1 -Run debug_wan_review -Rounds 5 -DebugTransformer -FixedSlots -InternetPilot
```

Pause scheduling, start Internet Pilot and invite Worker A through **This computer** and Worker B through **Approved HTTPS gateway**. Approve both enrollments and resume once both consented sessions are connected. Keep both participant tabs visible. The pilot window is 20 minutes. [Full launch and verification procedure](../../documentation/PHASE_06_DISTRIBUTED_TRANSFORMER.md)

All 175 Windows regression tests passed. Ruff and pip check passed. The private CPU CI completed against implementation commit `7a07c7c`, and the remote branch SHA matched. The local review ZIP contains the relevant source, tests, sanitized results, screenshots and a verified SHA-256 manifest. [Acceptance summary](phase06_summary.json) · [Private CPU CI](https://github.com/PAIN09x/RUDRA/actions/runs/48245690455)
