pub mod transformer;
pub mod sampling;
pub mod kv_cache;

pub use transformer::TransformerLayer;
pub use sampling::{Sampler, SamplingParams};
pub use kv_cache::KvCache;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("Inference error: {0}")]
    InferenceError(String),
    #[error("KV cache error: {0}")]
    KvCacheError(String),
    #[error("Sampling error: {0}")]
    SamplingError(String),
}