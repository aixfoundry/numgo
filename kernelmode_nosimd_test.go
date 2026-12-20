//go:build !goexperiment.simd

package numgo

// Mode knobs for the parallel-kernel bit tests. Default build: matmul f64
// accumulates plain mul+add (naive k-ascending oracle is bit-exact) and Sum
// is the plain sequential fold (strict bit oracle everywhere).
const (
	fmaKernelBits = false // matmul f64 fuses (naive oracle not bit-exact)
	sumLaneMerge  = false // Sum whole-array merges lanes (strict oracle off)
)
