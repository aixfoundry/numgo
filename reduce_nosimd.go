//go:build !goexperiment.simd

package numgo

// simdSumF64 is the default-build twin of reduce_simd.go: the same guards,
// but the folds are plain sequential walks that reproduce nditer.Reduce's
// fast-path op sequences bit for bit — whole-array sums src ascending from
// the identity, axis-0 folds row 0 into the identity-filled out and adds rows
// 1.. in ascending row order (row-outer, column-inner for cache locality;
// each output element still sees its rows in ascending order). Gated to the
// plain-add Sum fold ONLY: callers with any other fold function (NanSum's NaN
// skip, Mean/Var's reuse) must pass isPureSum — Mean keeps the nditer walk so
// the simd build's documented last-ulp exception list stays Sum-only.
func simdSumF64[T Number](a *Array[T], out []T, axes []int, isPureSum bool) bool {
	if !isPureSum || len(axes) == 0 || len(out) == 0 {
		return false
	}
	d, ok := any(a.data).([]float64)
	if !ok {
		return false
	}
	o, ook := any(out).([]float64)
	if !ook || !a.IsContiguous() || len(a.data) < a.Size()+a.offset {
		return false
	}
	n := a.Size()
	src := d[a.offset : a.offset+n]
	if len(axes) == a.Ndim() {
		// Whole-array fold, ascending, straight into the identity-prefilled
		// out[0]: the same fold shape as nditer's contiguous whole-array fast
		// path — accumulate through the out slot, NOT a local register (a
		// register accumulator picks the other NaN operand on payload-carrying
		// NaN input, changing bits).
		for _, v := range src {
			o[0] += v
		}
		return true
	}
	if a.Ndim() > 1 && a.shape[0] > 0 && len(axes) == 1 && axes[0] == 0 {
		// Axis-0 fold: row 0 folds into the identity-prefilled out — 0+v, not
		// a raw copy, so -0.0 normalizes to +0.0 exactly like nditer — then
		// rows 1.. add in ascending order, the nditer fast path's per-slot
		// sequence.
		w := n / a.shape[0]
		if len(out) < w {
			return false
		}
		ow := o[:w]
		for j := range ow {
			ow[j] = 0 + src[j]
		}
		for row := 1; row < a.shape[0]; row++ {
			for j, v := range src[row*w : row*w+w] {
				ow[j] += v
			}
		}
		return true
	}
	return false
}
