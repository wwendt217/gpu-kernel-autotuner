# GPU Kernel Autotuner

Cross-architecture CUDA kernel autotuner with an inline annotation language for parameter search, roofline performance modeling, and Bayesian optimization across NVIDIA and AMD GPUs.

**[Live demo](https://yourusername.github.io/gpu-kernel-autotuner)**

![screenshot](screenshot.png)

## What it does

Write a CUDA kernel with `?PARAM` annotations and `@directives`, draw your GPU architecture, click **▶ Run Tuner**. The tool searches the parameter space analytically — predicting TFLOP/s, occupancy, and memory vs compute bound for each configuration — without needing physical hardware.

```cuda
// @arch(h100, mi355x)
// @objective(efficiency)
// @search(bayesian, budget=128)

__global__ void sgemm(float* A, float* B, float* C, int M, int K, int N)
{
    const int BM = ?BLOCK_M in [32,64,128,256] where BLOCK_M * BLOCK_K * 4 < LDS_KB * 512;
    const int BN = ?BLOCK_N = ?BLOCK_M;        // tied param
    const int BK = ?BLOCK_K in [16,32,64];
    const int WARPS  = ?NUM_WARPS in [2,4,8];
    const int STAGES = ?STAGES in [1,2,3] where STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K * 4 < LDS_BYTES;
    const int THREADS = ?NTHREADS derived NUM_WARPS * 32;  // derived param
}
```

## Annotation language

| Syntax | Meaning |
|--------|---------|
| `?NAME` | Tunable parameter, auto-detected default values |
| `?NAME in [v1, v2, ...]` | Explicit value list |
| `?NAME in [lo..hi step s]` | Range shorthand |
| `?NAME = ?OTHER` | Tied param — always matches OTHER |
| `?NAME derived <expr>` | Computed from other params, not searched |
| `?NAME in [...] where <expr>` | Values filtered by constraint expression |
| `// @arch(id1, id2)` | Target architectures for simultaneous search |
| `// @objective(expr)` | Optimization target: `tflops`, `tokens_sec`, `efficiency`, or custom expression |
| `// @search(bayesian, budget=N)` | Search strategy: `grid`, `bayesian`, `random` |
| `// @perf_model(expr)` | Override built-in performance model entirely |
| `// @bound(memory\|compute)` | Pre-screen hint to skip infeasible configs |
| `// @group(name) ?A ?B` | Search params jointly instead of crossing |
| `// @export(cuda\|triton)` | Output format for filled kernel export |
| `// @pragma_unroll(?N)` | Emit `#pragma unroll N` in exported source |

## Performance model

For each configuration the model computes:

**LDS constraint**
```
LDS = stages × (BM×BK + BK×BN) × element_bytes
```

**Register constraint**
```
regs_per_thread = ceil(BM/warps) × BN/32 × 2 + stages × BK × (ceil(BM/warps) + BN) / 32
```

**Occupancy**
```
occupancy = min(LDS_cap/LDS_used, Reg_cap/Reg_used, warps_max/warps)
```

**Arithmetic intensity (problem-level)**
```
AI = 2×M×N×K / ((M×K + K×N) × element_bytes)
```

**Roofline bound**
```
ridge = peak_TFLOPS_fp16 / HBM_bandwidth
memory-bound if AI < ridge, compute-bound otherwise
```

## Hardware profiles

| Hardware | LDS | Regs | Peak FP16 | HBM BW | Ridge |
|---------|-----|------|-----------|--------|-------|
| NVIDIA A100 | 164 KB | 256 KB | 312 TFLOP/s | 2.0 TB/s | 156 FLOP/B |
| NVIDIA H100 | 228 KB | 256 KB | 989 TFLOP/s | 3.35 TB/s | 295 FLOP/B |
| AMD MI300X | 64 KB | 512 KB | 1307 TFLOP/s | 5.3 TB/s | 247 FLOP/B |
| AMD MI355X | 64 KB | 512 KB | 1550 TFLOP/s | 5.3 TB/s | 292 FLOP/B |
| RTX 4090 | 100 KB | 256 KB | 165 TFLOP/s | 1.0 TB/s | 165 FLOP/B |

## Kernel snippets included

- **SGEMM** — tiled matrix multiplication with full annotation language demo
- **MLA decode** — DeepSeek R1 `forward_absorb` path, targeting AMD MI355X (GPU MODE competition kernel)
- **Reduce** — parallel reduction with coarsening
- **Custom perf model** — demonstrates `@perf_model` and `@objective` overrides

## Usage

Open `index.html` in any modern browser. No build step, no dependencies, no server required.

```bash
git clone https://github.com/yourusername/gpu-kernel-autotuner
open index.html
```

Or deploy to GitHub Pages — push to `main`, enable Pages from the repo settings, done.

## Relation to existing tools

| Feature | This tool | Triton `@triton.autotune` | KernelTuner |
|---------|-----------|--------------------------|-------------|
| Cross-architecture (single search) | ✓ | ✗ (single device) | Partial |
| Inline constraint expressions | ✓ | ✗ | Separate Python |
| Custom objective function | ✓ | ✗ | ✗ |
| Analytical model (no hardware) | ✓ | ✗ | ✗ |
| Bayesian search | ✓ | ✗ | ✓ |
| Export to `.cu` / `.py` | ✓ | N/A | ✗ |

## Examples

See `examples/` for annotated kernel files demonstrating the annotation language.

## References

- [Roofline model](https://crd.lbl.gov/assets/pubs_presos/parlab08-roofline.pdf)
- [Triton autotuner](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
- [CUTLASS tile shapes](https://github.com/NVIDIA/cutlass/blob/main/media/docs/efficient_gemm.md)
- [GPU MODE competition](https://github.com/gpu-mode/discord-cluster-manager)
- [DeepSeek R1](https://arxiv.org/abs/2501.12948)
