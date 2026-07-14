//! Distance kernels — the innermost loop of a vector database.
//!
//! Everything a vector DB does eventually bottoms out in comparing two
//! vectors, millions of times per query. Milestone 1 is making that fast
//! and proving it with `cargo bench`.
//!
//! Three dot-product implementations, so the benchmark can show *why*
//! each step matters:
//!
//! 1. [`dot_scalar`]   — the obvious loop. LLVM will not auto-vectorize the
//!    reduction, because float addition is not associative and reordering
//!    it would change the result. This stays truly scalar.
//! 2. [`dot_unrolled`] — same math with 8 independent accumulators. By
//!    choosing a different summation order ourselves we free the compiler
//!    to vectorize, and the CPU to overlap the adds (instruction-level
//!    parallelism).
//! 3. [`dot_avx2`]     — hand-written AVX2 + FMA intrinsics, picked at
//!    runtime by [`dot`] when the CPU supports it.

/// Baseline dot product. Everything else is measured against this.
pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Dot product with 8 independent accumulator lanes.
pub fn dot_unrolled(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let split = a.len() - a.len() % 8;
    let mut acc = [0.0f32; 8];
    for (ca, cb) in a[..split].chunks_exact(8).zip(b[..split].chunks_exact(8)) {
        for lane in 0..8 {
            acc[lane] += ca[lane] * cb[lane];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for i in split..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// Dot product dispatching to the fastest kernel this CPU supports.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: we just verified the CPU features `dot_avx2` requires.
        return unsafe { dot_avx2(a, b) };
    }
    dot_unrolled(a, b)
}

/// AVX2 + FMA dot product: 8 f32 multiply-adds per instruction.
///
/// # Safety
///
/// The CPU must support AVX2 and FMA (check with `is_x86_feature_detected!`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n, so reading 8 f32s at offset i is in bounds.
        // loadu = unaligned load; Vec<f32> guarantees only 4-byte alignment.
        let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        let vb = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
        acc = _mm256_fmadd_ps(va, vb, acc); // acc += va * vb, one instruction
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` is exactly 8 f32s, matching the __m256 register width.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let mut sum: f32 = lanes.iter().sum();
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Squared L2 distance. Skipping the final `sqrt` preserves ordering, so
/// nearest-neighbor search never needs it.
///
/// Exercise: write `l2_squared_avx2` following the [`dot_avx2`] pattern
/// (`_mm256_sub_ps`, then `_mm256_fmadd_ps` of the difference with itself),
/// wire it into a `l2_squared` dispatcher and the benchmark, and check the
/// speedup matches dot's. Cosine needs no kernel of its own: normalize
/// vectors at insert time and it *is* the dot product.
pub fn l2_squared_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        acc += d * d;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::pseudo_random_vec;

    fn assert_close(got: f32, want: f32) {
        let tol = 1e-4 * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= tol,
            "got {got}, want {want} (tolerance {tol})"
        );
    }

    #[test]
    fn all_dot_impls_agree_with_scalar() {
        // Lengths straddling the 8-lane boundary, plus empty.
        for n in [0usize, 1, 7, 8, 9, 64, 100, 384, 1000] {
            let a = pseudo_random_vec(n, 1);
            let b = pseudo_random_vec(n, 2);
            let want = dot_scalar(&a, &b);
            assert_close(dot_unrolled(&a, &b), want);
            assert_close(dot(&a, &b), want);
        }
    }

    #[test]
    fn dot_of_orthogonal_axes_is_zero() {
        let x = [1.0, 0.0, 0.0];
        let y = [0.0, 1.0, 0.0];
        assert_eq!(dot(&x, &y), 0.0);
        assert_eq!(dot(&x, &x), 1.0);
    }

    #[test]
    fn l2_squared_of_identical_vectors_is_zero() {
        let a = pseudo_random_vec(100, 3);
        assert_eq!(l2_squared_scalar(&a, &a), 0.0);
        assert_close(l2_squared_scalar(&a, &[0.0; 100]), dot_scalar(&a, &a));
    }
}
