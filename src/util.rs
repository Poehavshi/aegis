//! Deterministic pseudo-random data for tests, benches and demos.
//! Deliberately not the `rand` crate: reproducible across runs and
//! platforms, zero dependencies.

/// Fill a `Vec<f32>` with xorshift32 noise in `[-1.0, 1.0)`.
pub fn pseudo_random_vec(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1; // xorshift state must never be zero
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}
