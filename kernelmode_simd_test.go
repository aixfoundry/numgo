//go:build goexperiment.simd

package numgo

// Mode knobs for the parallel-kernel bit tests. GOEXPERIMENT=simd build:
// matmul f64/f32 accumulate fused MulAdd lanes and Sum whole-array merges
// lanes — the documented last-ulp exceptions, so those oracles relax to ulp
// bounds; axis-0 Sum keeps strict bits (lanes span columns only).
const (
	fmaKernelBits = true
	sumLaneMerge  = true
)
