//! Scalar vs unrolled vs AVX2 dot product, across common embedding sizes:
//! 128 (SIFT), 384 (MiniLM), 768 (BERT-family), 1536 (OpenAI ada-002).

use std::hint::black_box;

use aegis::distance::{dot, dot_scalar, dot_unrolled};
use aegis::util::pseudo_random_vec;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

fn bench_dot(c: &mut Criterion) {
    let mut group = c.benchmark_group("dot");
    for dim in [128usize, 384, 768, 1536] {
        let a = pseudo_random_vec(dim, 1);
        let b = pseudo_random_vec(dim, 2);
        group.throughput(Throughput::Bytes((2 * dim * size_of::<f32>()) as u64));
        group.bench_with_input(BenchmarkId::new("scalar", dim), &dim, |ben, _| {
            ben.iter(|| dot_scalar(black_box(&a), black_box(&b)))
        });
        group.bench_with_input(BenchmarkId::new("unrolled", dim), &dim, |ben, _| {
            ben.iter(|| dot_unrolled(black_box(&a), black_box(&b)))
        });
        group.bench_with_input(BenchmarkId::new("simd", dim), &dim, |ben, _| {
            ben.iter(|| dot(black_box(&a), black_box(&b)))
        });
    }
    group.finish();
}

criterion_group!(benches, bench_dot);
criterion_main!(benches);
