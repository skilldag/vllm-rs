pub mod config;
pub mod weights;
pub mod loader;
pub mod tokenizer;

pub use config::{ModelConfig, LlamaConfig};
pub use weights::ModelWeights;
pub use loader::load_model;
pub use tokenizer::Tokenizer;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Safetensors error: {0}")]
    Safetensors(String),
    #[error("Model not found: {0}")]
    ModelNotFound(String),
    #[error("Unsupported architecture: {0}")]
    UnsupportedArch(String),
}