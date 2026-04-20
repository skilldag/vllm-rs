use vllm_device::{Tensor, DataType};

#[derive(Debug, Clone)]
pub struct ModelWeights {
    pub dtype: DataType,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub q_proj: Tensor,
    pub k_proj: Tensor,
    pub v_proj: Tensor,
    pub o_proj: Tensor,
    pub gate_proj: Tensor,
    pub up_proj: Tensor,
    pub down_proj: Tensor,
    pub input_layernorm: Tensor,
    pub post_attention_layernorm: Tensor,
    pub final_layernorm: Tensor,
}

impl ModelWeights {
    pub fn num_parameters(&self) -> usize {
        let linear_params = (self.hidden_size * self.hidden_size) * 7;
        let norm_params = self.hidden_size * 2;
        linear_params + norm_params
    }
}