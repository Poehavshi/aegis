//! Brute-force nearest-neighbor demo over a flat, contiguous dataset.
//!
//! Run with `--release` or the numbers mean nothing.

use std::time::Instant;

use aegis::distance::{dot, dot_scalar};
use aegis::util::pseudo_random_vec;

const N: usize = 100_000;
const DIM: usize = 768;
const K: usize = 5;

fn main() {
    println!("aegis demo: brute-force top-{K} over {N} x {DIM} f32 vectors\n");

    // One contiguous allocation; row i lives at data[i * DIM..(i + 1) * DIM].
    let data = pseudo_random_vec(N * DIM, 42);
    let query = pseudo_random_vec(DIM, 7);

    let kernels: [(&str, fn(&[f32], &[f32]) -> f32); 2] = [("scalar", dot_scalar), ("simd", dot)];
    for (name, kernel) in kernels {
        let start = Instant::now();
        let scores: Vec<f32> = data
            .chunks_exact(DIM)
            .map(|row| kernel(&query, row))
            .collect();
        let elapsed = start.elapsed();

        let mut order: Vec<usize> = (0..N).collect();
        order.sort_unstable_by(|&i, &j| scores[j].total_cmp(&scores[i]));

        let gb = (N * DIM * size_of::<f32>()) as f64 / 1e9;
        println!(
            "{name:>6}: scored {N} vectors in {elapsed:.2?} ({:.2} GB/s)",
            gb / elapsed.as_secs_f64()
        );
        let top: Vec<String> = order[..K]
            .iter()
            .map(|&i| format!("#{i} ({:.3})", scores[i]))
            .collect();
        println!("        top-{K}: {}\n", top.join(", "));
    }
}
