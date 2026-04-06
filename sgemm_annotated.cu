// examples/sgemm_annotated.cu
// SGEMM with full annotation language demonstration
// Load this in the kernel editor via the SGEMM snippet button

// @arch(h100, mi355x)                    — search both GPUs simultaneously
// @tune(M=4096, K=4096, N=4096)          — problem shape for roofline
// @objective(efficiency)                  — maximize TFLOP/s × occupancy
// @search(bayesian, budget=128)           — Bayesian search, 128-sample budget
// @bound(compute)                         — expect compute-bound
// @export(cuda)                           — generate filled .cu on export
// @group(tile) ?BLOCK_M ?BLOCK_N         — search M and N jointly (square tiles)
// @pragma_unroll(?STAGES)                 — emit #pragma unroll on k-loop

__global__ void sgemm(float* A, float* B, float* C, int M, int K, int N)
{
    // Tile dimensions with LDS constraint
    const int BM = ?BLOCK_M in [32,64,128,256] where BLOCK_M * BLOCK_K * 4 < LDS_KB * 512;
    const int BN = ?BLOCK_N = ?BLOCK_M;           // tied: always square tiles
    const int BK = ?BLOCK_K in [16,32,64];

    __shared__ float sA[?BLOCK_M][?BLOCK_K];
    __shared__ float sB[?BLOCK_K][?BLOCK_N];

    // Warp layout and pipeline depth with combined LDS constraint
    const int WARPS  = ?NUM_WARPS in [2,4,8];
    const int STAGES = ?STAGES in [1,2,3] where STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K * 4 < LDS_BYTES;

    // Derived param: not searched, computed from warps
    const int THREADS = ?NTHREADS derived NUM_WARPS * 32;

    float acc[?BLOCK_M / 32][?BLOCK_N / 32] = {};

    for (int k = 0; k < K; k += BK) {
        // Load A tile: [BM, BK] from global memory
        // Load B tile: [BK, BN] from global memory
        // ... MFMA/HMMA tiled k-loop (unrolled by @pragma_unroll)
        __syncthreads();
    }

    // Store accumulator to C
}
