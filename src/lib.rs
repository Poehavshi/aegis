//! aegis — a vector database built from scratch, one milestone at a time.
//!
//! Roadmap (details in README.md):
//! 1. `distance` — SIMD distance kernels + brute-force search (current)
//! 2. `index`    — HNSW approximate nearest-neighbor index
//! 3. `storage`  — mmap-backed persistence
//! 4. query engine — concurrent + filtered search

pub mod distance;
pub mod util;
