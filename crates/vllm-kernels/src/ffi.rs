use libc::{c_int, c_float};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum KernelsError {
    Success = 0,
    InvalidInput = 1,
    OutOfMemory = 2,
    KernelNotFound = 3,
    Unknown = 999,
}

impl KernelsError {
    pub fn from_raw(err: c_int) -> Self {
        match err {
            0 => KernelsError::Success,
            1 => KernelsError::InvalidInput,
            2 => KernelsError::OutOfMemory,
            3 => KernelsError::KernelNotFound,
            _ => KernelsError::Unknown,
        }
    }
}

// vLLM kernels FFI signatures - these match the C headers
#[link(name = "vllm")]
extern "C" {
    pub fn vllm_paged_attention_forward(
        query: *const c_float,
        key_cache: *const c_float,
        value_cache: *const c_float,
        block_table: *const c_int,
        context_lens: *const c_int,
        max_context_len: c_int,
        head_dim: c_int,
        block_size: c_int,
        output: *mut c_float,
    ) -> c_int;

    pub fn vllm_gemm_forward(
        a: *const c_float,
        b: *const c_float,
        c: *mut c_float,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: c_float,
        beta: c_float,
    ) -> c_int;

    pub fn vllm_softmax_forward(
        input: *const c_float,
        output: *mut c_float,
        batch: c_int,
        seq_len: c_int,
    ) -> c_int;
}