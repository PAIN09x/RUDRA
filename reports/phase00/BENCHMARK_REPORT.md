# Benchmark Report — Phase 00

**PyTorch:** `2.11.0+cu128` (CUDA runtime `12.8`)
**CPU:** Intel64 Family 6 Model 140 Stepping 1, GenuineIntel
**Thermal Guard:** GPU temperature 58.0C < limit 82.0C.

> [!NOTE]
> Measured micro-benchmarks on small bounded tensors. Synthetic matrix throughput does NOT represent LLM token generation or training throughput.

## CPU Measurements
- **MatMul ([512, 512] FP32):** median `1.306 ms` (IQR `0.3161 ms`, `205.54 GFLOP/s`)
- **Small MLP Train Step (batch 64 FP32):** median `2.5018 ms` (`25581.581 samples/s`)

## GPU Measurements
- **Device:** `NVIDIA GeForce GTX 1650`
- **MatMul ([1024, 1024] FP32):** median `1.1212 ms` (IQR `0.0925 ms`, `1915.344 GFLOP/s`)
- **MatMul ([1024, 1024] FP16):** median `7.0584 ms` (IQR `0.0829 ms`, `304.247 GFLOP/s`)
- **Small MLP Train Step (batch 64 FP32):** median `1.9071 ms` (`33559.686 samples/s`)
- **Host-to-Device (16.0 MiB):** median `7.7108 ms` (`2.026 GiB/s`)
- **Device-to-Host (16.0 MiB):** median `5.9747 ms` (`2.615 GiB/s`)
- **Peak Allocated / Reserved VRAM:** `49.25 MiB` / `58.0 MiB`
