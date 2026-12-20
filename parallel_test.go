package numgo

import (
	"math"
	"math/rand"
	"sync"
	"testing"
)

// parFor unit tests: full coverage, disjoint chunks, threshold behavior and
// the override knob.

func TestParForCoversEveryIndexOnce(t *testing.T) {
	for _, n := range []int{0, 1, 7, 64, 257, 1024} {
		for _, threshold := range []int{1, 2, 16, 1 << 30} {
			seen := make([]int, n)
			var mu sync.Mutex
			calls := 0
			parFor(n, threshold, func(lo, hi int) {
				mu.Lock()
				defer mu.Unlock()
				calls++
				for i := lo; i < hi; i++ {
					seen[i]++
				}
			})
			if n == 0 {
				if calls != 0 {
					t.Fatalf("n=0: f called %d times, want 0", calls)
				}
				continue
			}
			for i, c := range seen {
				if c != 1 {
					t.Fatalf("n=%d thr=%d: index %d covered %d times", n, threshold, i, c)
				}
			}
		}
	}
}

func TestParForWorkerOverride(t *testing.T) {
	t.Cleanup(func() { parallelWorkersOverride = 0 })
	for _, workers := range []int{1, 2, 4, 16} {
		parallelWorkersOverride = workers
		var mu sync.Mutex
		loSet := map[int]bool{}
		parFor(1000, 2, func(lo, hi int) {
			mu.Lock()
			defer mu.Unlock()
			loSet[lo] = true
			if hi <= lo {
				t.Fatalf("workers=%d: empty chunk [%d,%d)", workers, lo, hi)
			}
		})
		if len(loSet) > workers {
			t.Fatalf("workers=%d: got %d chunks", workers, len(loSet))
		}
		if workers == 1 && !loSet[0] {
			t.Fatalf("workers=1: chunk must start at 0, got %v", loSet)
		}
	}
	parallelWorkersOverride = 0
}

func chunksOf(n, threshold int) [][]int {
	var out [][]int
	parFor(n, threshold, func(lo, hi int) { out = append(out, []int{lo, hi}) })
	return out
}

func TestParForSerialBelowThreshold(t *testing.T) {
	if got := chunksOf(8, 9); len(got) != 1 || got[0][0] != 0 || got[0][1] != 8 {
		t.Fatalf("n<threshold must be one full-range chunk, got %v", got)
	}
	t.Cleanup(func() { parallelWorkersOverride = 0 })
	parallelWorkersOverride = 1
	if got := chunksOf(1000, 2); len(got) != 1 || got[0][0] != 0 || got[0][1] != 1000 {
		t.Fatalf("workers=1 must be one full-range chunk, got %v", got)
	}
}

// randValues fills n values deterministically, narrowed to T's precision so
// float32/complex64 keep exact conversions.
func randValues[T Number](rng *rand.Rand, n int) []T {
	out := make([]T, n)
	for i := range out {
		v := rng.NormFloat64()
		switch d := any(&out[i]).(type) {
		case *float32:
			*d = float32(v)
		case *float64:
			*d = v
		case *complex64:
			*d = complex(float32(v), float32(-v))
		case *complex128:
			*d = complex(v, -v)
		}
	}
	return out
}

// matmulBitsAt runs matmulKernel with the worker override set and returns a
// comparable per-element bit representation.
func matmulBitsAt[T Number](a, b []T, M, K, N, override int) []any {
	c := make([]T, M*N)
	parallelWorkersOverride = override
	matmulKernel(a, b, c, M, K, N)
	parallelWorkersOverride = 0
	out := make([]any, len(c))
	var z T
	switch any(z).(type) {
	case float64:
		for i, v := range c {
			out[i] = math.Float64bits(any(v).(float64))
		}
	case float32:
		for i, v := range c {
			out[i] = math.Float32bits(any(v).(float32))
		}
	default:
		for i, v := range c {
			cx := any(v).(complex128)
			out[i] = [2]uint64{math.Float64bits(real(cx)), math.Float64bits(imag(cx))}
		}
	}
	return out
}

func bitsSliceEqual(a, b []any) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestMatmulParallelBitsAcrossWorkers(t *testing.T) {
	// (M, K, N): tiny, M%4≠0 with N<8 tails, threshold-1 (serial branch),
	// threshold (parallel branch), tail rows+cols in the parallel branch, a
	// production size, and f64/f32/complex128 to cover all three kernels.
	shapes := [][3]int{
		{1, 1, 1}, {2, 3, 4}, {5, 7, 3}, {17, 31, 13},
		{255, 64, 64}, {256, 64, 64}, {129, 257, 65}, {200, 200, 200},
	}
	rng := rand.New(rand.NewSource(11))
	for _, s := range shapes {
		M, K, N := s[0], s[1], s[2]
		ad := randValues[float64](rng, M*K)
		bd := randValues[float64](rng, K*N)
		af := randValues[float32](rng, M*K)
		bf := randValues[float32](rng, K*N)
		ac := randValues[complex128](rng, M*K)
		bc := randValues[complex128](rng, K*N)
		for name, pair := range map[string]struct {
			run func(int) []any
		}{
			"float64":    {func(w int) []any { return matmulBitsAt(ad, bd, M, K, N, w) }},
			"float32":    {func(w int) []any { return matmulBitsAt(af, bf, M, K, N, w) }},
			"complex128": {func(w int) []any { return matmulBitsAt(ac, bc, M, K, N, w) }},
		} {
			var ref []any
			for _, w := range []int{1, 2, 4, 16} {
				got := pair.run(w)
				if w == 1 {
					ref = got
					continue
				}
				if !bitsSliceEqual(ref, got) {
					t.Fatalf("%s M=%d K=%d N=%d: workers=%d bits differ from workers=1", name, M, K, N, w)
				}
			}
		}
	}
}

func TestMatmulParallelThresholdBoundary(t *testing.T) {
	// MACs straddling 1<<20: M=255 → 255*64*64 < 1<<20 (serial branch), M=256
	// → exactly 1<<20 (parallel branch). Both sides must agree with the
	// single-chunk run; the default build additionally pins the naive
	// k-ascending oracle (plain mul+add) on both sides of the branch.
	K, N := 64, 64
	rng := rand.New(rand.NewSource(12))
	for _, M := range []int{255, 256} {
		a := randValues[float64](rng, M*K)
		b := randValues[float64](rng, K*N)
		ref := matmulBitsAt(a, b, M, K, N, 1)
		for _, w := range []int{2, 4, 16} {
			if !bitsSliceEqual(ref, matmulBitsAt(a, b, M, K, N, w)) {
				t.Fatalf("M=%d: workers=%d bits differ from workers=1", M, w)
			}
		}
		if !fmaKernelBits {
			naive := make([]any, M*N)
			for i := range M {
				for j := range N {
					sum := 0.0
					for k := range K {
						sum += a[i*K+k] * b[k*N+j]
					}
					naive[i*N+j] = math.Float64bits(sum)
				}
			}
			if !bitsSliceEqual(ref, naive) {
				t.Fatalf("M=%d: kernel bits differ from naive k-ascending oracle", M)
			}
		}
	}
}

func TestMatmulEndToEndParallelBits(t *testing.T) {
	// Full Matmul path with batch + broadcast-shaped leads: worker count must
	// not move a single bit.
	t.Cleanup(func() { parallelWorkersOverride = 0 })
	rng := rand.New(rand.NewSource(13))
	ad := randValues[float64](rng, 4*9*13*7)
	bd := randValues[float64](rng, 4*1*7*11)
	a := FromSlice(ad, 4, 9, 13, 7)
	b := FromSlice(bd, 4, 1, 7, 11)
	parallelWorkersOverride = 1
	ref := a.Matmul(b).Ravel().Data()
	parallelWorkersOverride = 16
	got := a.Matmul(b).Ravel().Data()
	parallelWorkersOverride = 0
	for i := range ref {
		if math.Float64bits(ref[i]) != math.Float64bits(got[i]) {
			t.Fatalf("element %d: workers=1 %v vs workers=16 %v", i, ref[i], got[i])
		}
	}
}
