use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub model: String,
    pub tokenizer: String,
    pub dtype: String,
    pub trust_remote_code: bool,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            model: "meta-llama/Llama-2-7b-hf".to_string(),
            tokenizer: "meta-llama/Llama-2-7b-hf".to_string(),
            dtype: "fp16".to_string(),
            trust_remote_code: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheConfig {
    pub kv_cache_dtype: String,
    pub max_num_blocks: usize,
    pub block_size: usize,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            kv_cache_dtype: "fp8".to_string(),
            max_num_blocks: 8192,
            block_size: 16,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub max_num_seqs: usize,
    pub max_model_len: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_num_seqs: 256,
            max_model_len: 4096,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelConfig {
    pub tensor_parallel_size: usize,
    pub pipeline_parallel_size: usize,
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self {
            tensor_parallel_size: 1,
            pipeline_parallel_size: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VllmConfig {
    #[serde(default)]
    pub model: ModelConfig,
    #[serde(default)]
    pub cache: CacheConfig,
    #[serde(default)]
    pub scheduler: SchedulerConfig,
    #[serde(default)]
    pub parallel: ParallelConfig,
}

impl VllmConfig {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, crate::VllmError> {
        let content = fs::read_to_string(path)
            .map_err(|e| crate::VllmError::InvalidInput(e.to_string()))?;
        
        let config: VllmConfig = serde_yaml::from_str(&content)
            .map_err(|e| crate::VllmError::InvalidInput(e.to_string()))?;
        
        config.validate()?;
        Ok(config)
    }

    pub fn from_yaml(yaml: &str) -> Result<Self, crate::VllmError> {
        let config: VllmConfig = serde_yaml::from_str(yaml)
            .map_err(|e| crate::VllmError::InvalidInput(e.to_string()))?;
        
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), crate::VllmError> {
        if self.cache.block_size != 16 {
            return Err(crate::VllmError::InvalidInput(
                "block_size must be 16 (PagedAttention standard)".to_string(),
            ));
        }
        
        if self.cache.max_num_blocks == 0 {
            return Err(crate::VllmError::InvalidInput(
                "max_num_blocks must be > 0".to_string(),
            ));
        }
        
        if self.scheduler.max_model_len == 0 || self.scheduler.max_model_len > 8192 {
            return Err(crate::VllmError::InvalidInput(
                "max_model_len must be between 1 and 8192".to_string(),
            ));
        }
        
        let valid_dtypes = ["fp32", "fp16", "bf16", "fp8"];
        if !valid_dtypes.contains(&self.model.dtype.as_str()) {
            return Err(crate::VllmError::InvalidInput(
                format!("dtype must be one of: {:?}", valid_dtypes),
            ));
        }
        
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = VllmConfig::default();
        assert_eq!(config.cache.block_size, 16);
        assert_eq!(config.cache.max_num_blocks, 8192);
        assert_eq!(config.scheduler.max_model_len, 4096);
    }

    #[test]
    fn test_valid_block_size() {
        let config = VllmConfig::from_yaml(
            r#"
cache:
  block_size: 16
  max_num_blocks: 100
  kv_cache_dtype: "fp8"
model:
  model: "test-model"
  tokenizer: "test-tokenizer"
  dtype: "fp16"
  trust_remote_code: false
scheduler:
  max_num_seqs: 10
  max_model_len: 2048
parallel:
  tensor_parallel_size: 1
  pipeline_parallel_size: 1
            "#
        ).unwrap();
        assert_eq!(config.cache.block_size, 16);
    }

    #[test]
    fn test_invalid_block_size() {
        let result = VllmConfig::from_yaml(
            r#"
cache:
  block_size: 32
  max_num_blocks: 100
  kv_cache_dtype: "fp8"
model:
  model: "test"
  tokenizer: "test"
  dtype: "fp16"
  trust_remote_code: false
scheduler:
  max_num_seqs: 10
  max_model_len: 2048
parallel:
  tensor_parallel_size: 1
  pipeline_parallel_size: 1
            "#
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_invalid_dtype() {
        let result = VllmConfig::from_yaml(
            r#"
cache:
  block_size: 16
  max_num_blocks: 100
  kv_cache_dtype: "fp8"
model:
  model: "test"
  tokenizer: "test"
  dtype: "invalid"
  trust_remote_code: false
scheduler:
  max_num_seqs: 10
  max_model_len: 2048
parallel:
  tensor_parallel_size: 1
  pipeline_parallel_size: 1
            "#
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_parallel_config_defaults() {
        let config = ParallelConfig::default();
        assert_eq!(config.tensor_parallel_size, 1);
        assert_eq!(config.pipeline_parallel_size, 1);
    }
}