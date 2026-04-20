use vllm_device::Tensor;
use crate::ffi::{self, KernelsError};

pub fn paged_attention(
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_table: &[i32],
    context_lens: &[i32],
    max_context_len: i32,
    output: &mut Tensor,
) -> Result<(), KernelsError> {
    let result = unsafe {
        ffi::vllm_paged_attention_forward(
            query.ptr.as_ptr() as *const f32,
            key_cache.ptr.as_ptr() as *const f32,
            value_cache.ptr.as_ptr() as *const f32,
            block_table.as_ptr(),
            context_lens.as_ptr(),
            max_context_len,
            query.elements as i32,
            16i32,
            output.ptr.as_ptr() as *mut f32,
        )
    };
    
    if result == 0 {
        Ok(())
    } else {
        Err(KernelsError::from_raw(result))
    }
}