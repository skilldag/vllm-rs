//! vLLM Core - Foundation Layer
//! 
//! This module provides the core types and configuration for vLLM.
//! 
//! ## Architecture
//! 
//! Layer 0: Foundation
//! - Configuration (VllmConfig)
//! - Logging (tracing)  
//! - Error types (VllmError)
//! 
//! ## Quick Start
//! 
//! ```rust
//! use vllm_core::VllmConfig;
//! 
//! let yaml = r#"
//! model:
//!   model: "meta-llama/Llama-2-7b-hf"
//!   tokenizer: "meta-llama/Llama-2-7b-hf"
//!   dtype: "fp16"
//!   trust_remote_code: true
//! cache:
//!   kv_cache_dtype: "fp8"
//!   max_num_blocks: 8192
//!   block_size: 16
//! scheduler:
//!   max_num_seqs: 256
//!   max_model_len: 4096
//! parallel:
//!   tensor_parallel_size: 1
//!   pipeline_parallel_size: 1
//! "#;
//! let config = VllmConfig::from_yaml(yaml).unwrap();
//! ```

pub mod config;
pub mod error;
pub mod logger;

pub use config::{VllmConfig, ModelConfig, CacheConfig, SchedulerConfig, ParallelConfig};
pub use error::VllmError;
pub use logger::init_logger;