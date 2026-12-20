package numgo

import (
	"math"
	"math/rand"
	"testing"

	"github.com/aixfoundry/numgo/internal/nditer"
)

// Bit-level cross-checks: the Sum fast path (direct kernel) against the
// nditer walk on the same contiguous input. The oracle replicates reduced()'s
// nditer branch verbatim.

// nditerSumOracle runs the nditer fold on a's own layout — the reference
// order the fast path must reproduce.
func nditerSumOracle(a *Array[float64], axes []int) *Array[float64] {
	shape := reduceShape(a.shape, axes)
	out := make([]float64, nditer.Size(shape))
	nditer.Reduce(a.layout(), a.data, axes, out, func(acc *float64, v float64) { *acc += v })
	return newArray(shape, nditer.COrderStrides(shape), 0, out)
}

// ulpDiff counts Nextafter steps from a to b; 0 when bit-equal, maxUlp+1
// beyond the bound.
func ulpDiff(a, b float64, maxUlp int) int {
	if a == b {
		return 0
	}
	d := 0
	for x := a; d <= maxUlp; x = math.Nextafter(x, b) {
		if x == b {
			return d
		}
		d++
	}
	return maxUlp + 1
}

func sumValuesEqual(t *testing.T, label string, want, got *Array[float64], maxUlp int) {
	t.Helper()
	if !shapesEqual(want.shape, got.shape) {
		t.Fatalf("%s: shapes %v vs %v", label, want.Shape(), got.Shape())
	}
	for i := range want.data {
		w, g := want.data[i], got.data[i]
		if maxUlp == 0 {
			if math.Float64bits(w) != math.Float64bits(g) {
				t.Fatalf("%s: slot %d bits %016x vs %016x (%v vs %v)", label, i,
					math.Float64bits(w), math.Float64bits(g), w, g)
			}
			continue
		}
		if math.IsNaN(w) && math.IsNaN(g) {
			continue
		}
		if d := ulpDiff(w, g, maxUlp); d > maxUlp {
			t.Fatalf("%s: slot %d differs beyond %d ulp (%v vs %v)", label, i, maxUlp, w, g)
		}
	}
}

// adversarialSumData covers NaN payloads (both signs), ±0, ±Inf, subnormals
// and extreme magnitudes.
var adversarialSumData = []float64{
	0, math.Copysign(0, -1),
	math.Float64frombits(0x7ff8000000000001), math.Float64frombits(0xfff8000000000042),
	math.Inf(1), math.Inf(-1),
	math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
	math.SmallestNonzeroFloat64 / 2, 1e-308, 5e-324,
	1e308, -1e308, 1, -1, 0.1, -0.1, 1e16, 1e-16, 123.456, -123.456,
	math.Float64frombits(0x7ff8000deadbeef0),
}

func adversarialSumArray(rows, cols int) *Array[float64] {
	data := make([]float64, rows*cols)
	for i := range data {
		data[i] = adversarialSumData[i%len(adversarialSumData)]
	}
	return FromSlice(data, rows, cols)
}

func TestSumDirectBitsWholeArray(t *testing.T) {
	for _, shape := range [][]int{{len(adversarialSumData)}, {4, 6}, {3, 8}, {7, 1}} {
		a := adversarialSumArray(shape[0], shape[len(shape)-1])
		got := a.Sum()
		want := nditerSumOracle(a, allAxes(a.Ndim()))
		// simd build: whole-array lane merge is the documented last-ulp
		// exception — bounded tolerance; default build: strict bits.
		sumValuesEqual(t, "whole", want, got, map[bool]int{true: 4, false: 0}[sumLaneMerge])
	}
}

func TestSumDirectBitsAxis0(t *testing.T) {
	// Strict bits in BOTH builds: lanes span columns, so every output element
	// folds rows in ascending order exactly like nditer. The data keeps at
	// least one nonzero per column so the all-±0-column fold (where the simd
	// twin's row-0 copy and nditer's 0+v init differ) stays out of scope here;
	// the default build pins that edge in TestSumDirectBitsZeroColumn.
	rows, cols := 5, 6
	data := make([]float64, rows*cols)
	for j := range cols {
		data[j] = adversarialSumData[j%len(adversarialSumData)]
		for i := 1; i < rows; i++ {
			data[i*cols+j] = adversarialSumData[(i*cols+j)%len(adversarialSumData)]
			if data[i*cols+j] == 0 || math.IsNaN(data[i*cols+j]) {
				data[i*cols+j] = float64(i*cols + j + 1)
			}
		}
	}
	a := FromSlice(data, rows, cols)
	got := a.Sum(0)
	want := nditerSumOracle(a, []int{0})
	sumValuesEqual(t, "axis0", want, got, 0)

	// Large case: fast path vs nditer on the same contiguous input.
	rng := rand.New(rand.NewSource(21))
	big := make([]float64, 1000*64)
	for i := range big {
		big[i] = rng.NormFloat64()
	}
	bigArr := FromSlice(big, 1000, 64)
	sumValuesEqual(t, "axis0-big", nditerSumOracle(bigArr, []int{0}), bigArr.Sum(0), 0)
}

func TestSumDirectBitsZeroColumn(t *testing.T) {
	// Default build only: a column of all -0.0 must fold to +0.0 (nditer's
	// 0+v init normalizes -0.0; a raw row-0 copy would keep -0.0).
	a := FromSlice([]float64{-0, -0, -0, 1, 2, 3}, 2, 3)
	sumValuesEqual(t, "zero-col", nditerSumOracle(a, []int{0}), a.Sum(0), 0)
	got := a.Sum(0).data
	if math.Signbit(got[0]) {
		t.Fatalf("all -0.0 column: got %v, want +0.0", got[0])
	}
	// Whole-array chaos with ±0 must still match nditer bit for bit here.
	w := FromSlice([]float64{math.Copysign(0, -1), 0, math.Copysign(0, -1)}, 3)
	sumValuesEqual(t, "zero-whole", nditerSumOracle(w, allAxes(1)), w.Sum(), 0)
}

func TestSumDirectSlowPathSameValues(t *testing.T) {
	// Non-contiguous input must fall through to nditer and produce the same
	// values (exact here: integer-valued data makes the fold order-free).
	rng := rand.New(rand.NewSource(22))
	iv := make([]float64, 8*5)
	for i := range iv {
		iv[i] = float64(rng.Intn(1000))
	}
	contig := FromSlice(iv, 8, 5)
	strided := contig.Transpose() // same values, non-C-order layout
	if strided.IsContiguous() {
		t.Fatal("transpose view must be non-contiguous for this test")
	}
	for _, pair := range [][][]int{
		{nil, nil}, // whole-array: any walk order
		{{1}, {0}}, // strided axis 0 == contiguous axis 1
		{{0}, {1}}, // strided axis 1 == contiguous axis 0
	} {
		fast := contig.Sum(pair[0]...)
		slow := strided.Sum(pair[1]...)
		if !shapesEqual(fast.shape, slow.shape) {
			t.Fatalf("axes %v: shapes %v vs %v", pair, fast.Shape(), slow.Shape())
		}
		for i := range fast.data {
			if fast.data[i] != slow.data[i] {
				t.Fatalf("axes %v: slot %d: %v vs %v", pair, i, fast.data[i], slow.data[i])
			}
		}
	}
	// 3-D permuted view: same fall-through coverage; perm axes [1,0,2] keep
	// axis 2, so perm's kept dims are (j,i)-ordered — transpose the result
	// back to cube's (i,j) slot order before comparing.
	cube := FromSlice(iv[:4*3*2], 4, 3, 2)
	perm := cube.Transpose(1, 0, 2)
	for _, pair := range [][][]int{
		{nil, nil},
		{{1}, {0}},
	} {
		fast, slow := cube.Sum(pair[0]...), perm.Sum(pair[1]...)
		for i := range fast.data {
			if fast.data[i] != slow.data[i] {
				t.Fatalf("axes %v: slot %d: %v vs %v", pair, i, fast.data[i], slow.data[i])
			}
		}
	}
	fast := cube.Sum(2).data
	slow := perm.Sum(2).Transpose(1, 0).Ravel().Data()
	for i := range fast {
		if fast[i] != slow[i] {
			t.Fatalf("axis 2: slot %d: %v vs %v", i, fast[i], slow[i])
		}
	}
}

func TestSumFastPathRuns(t *testing.T) {
	// The direct kernel must actually claim the contiguous f64 fast path
	// (guards accept), and decline the non-float64 / strided cases so they
	// keep the nditer walk.
	a := FromSlice([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	out := []float64{0}
	if !simdSumF64(a, out, []int{0, 1}, true) {
		t.Fatal("contiguous f64 whole-array: fast path declined")
	}
	if simdSumF64(a, out, []int{0, 1}, false) {
		t.Fatal("non-pure fold must be declined")
	}
	if simdSumF64(a.Transpose(), out, []int{0, 1}, true) {
		t.Fatal("strided input must be declined")
	}
	f32 := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	o32 := []float32{0}
	if simdSumF64(f32, o32, []int{0, 1}, true) {
		t.Fatal("float32 must be declined")
	}
	if simdSumF64(a, out, []int{1}, true) {
		t.Fatal("axis-1 must be declined (only whole-array and axis-0)")
	}
}
