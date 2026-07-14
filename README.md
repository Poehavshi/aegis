# aegis

A vector database built from scratch — a learning project focused on the
systems side: SIMD kernels, cache-friendly data layout, index structures,
and storage engines.

## Roadmap

1. **Distance kernels + brute-force search** *(current)* — flat f32 storage,
   scalar vs SIMD dot product, `criterion` benchmarks proving the speedup.
2. **HNSW index** — approximate nearest-neighbor graph; arenas, interior
   mutability, recall-vs-latency tradeoffs.
3. **Persistence** — mmap-backed vector storage, index serialization,
   crash-safe writes.
4. **Query engine** — concurrent reads during inserts, metadata filtering.

## Commands

```sh
cargo test            # correctness: all kernels agree with the scalar baseline
cargo run --release   # brute-force demo with throughput numbers
cargo bench           # scalar vs unrolled vs AVX2, across embedding sizes
```

Criterion writes an HTML report to `target/criterion/report/index.html`.

## Things to try (milestone 1)

- `RUSTFLAGS="-C target-cpu=native" cargo bench` — lets LLVM assume AVX2/FMA
  everywhere. How close does `unrolled` get to the hand-written kernel?
- Write `l2_squared_avx2` (see the exercise note in `src/distance.rs`).
- Use 4 independent `__m256` accumulators in `dot_avx2`: an FMA's result
  isn't ready for ~4 cycles, so independent chains keep the FMA units busy.
  Measure at dim ≥ 768.
- Hoist the runtime CPU-feature check out of the per-call path: resolve the
  kernel once into a `fn` pointer (e.g. with `std::sync::OnceLock`).
- Profile the demo with `perf record --call-graph dwarf` + `perf report`
  (the release profile keeps debug symbols for exactly this).
