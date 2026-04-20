use vllm_device::Tensor;
use crate::ffi::{self, KernelsError};

pub fn softmax(
    input: &Tensor,
    output: &mut Tensor,
) -> Result<(), KernelsError> {
    let batch = input.shape()[0] as i32;
    let seq_len = input.shape()[1] as i32;
    
    let result = unsafe {
        ffi::vllm_softmax_forward(
            input.ptr.as_ptr() as *const f32,
            output.ptr.as_ptr() as *mut f32,
            batch,
            seq_len,
        )
    };
    
    if result == 0 {
        Ok(())
    } else {
        Err(KernelsError::from_raw(result))
    }
}