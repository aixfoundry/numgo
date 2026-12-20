package numgo

import (
	"runtime"
	"sync"
)

// parallelWorkersOverride is a test knob for parFor: 0 = auto (GOMAXPROCS
// workers), > 0 caps the worker count (1 = one chunk, the serial order).
var parallelWorkersOverride int

// parFor splits [0, n) into one contiguous chunk per worker and runs f on
// each chunk concurrently; n below threshold runs f(0, n) in the caller.
// Chunks are disjoint, so f must be safe to run concurrently and must not
// depend on cross-chunk ordering (callers keep per-output-element fold order
// inside a single chunk). No new exported API: numpy does not expose a
// parallel-for, so neither does numgo.
func parFor(n, threshold int, f func(lo, hi int)) {
	if n < threshold {
		if n > 0 {
			f(0, n)
		}
		return
	}
	workers := runtime.GOMAXPROCS(0)
	if parallelWorkersOverride > 0 && parallelWorkersOverride < workers {
		workers = parallelWorkersOverride
	}
	if workers > n {
		workers = n
	}
	chunk := (n + workers - 1) / workers
	var wg sync.WaitGroup
	for lo := 0; lo < n; lo += chunk {
		hi := min(lo+chunk, n)
		wg.Add(1)
		go func() {
			defer wg.Done()
			f(lo, hi)
		}()
	}
	wg.Wait()
}
