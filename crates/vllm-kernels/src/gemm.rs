use vllm_device::Tensor;
use crate::ffi::{self, KernelsError};

pub fn matmul(
    a: &Tensor,
    b: &Tensor,
    c: &mut Tensor,
    alpha: f32,
    beta: f32,
) -> Result<(), KernelsError> {
    let (m, k) = {
        let shape = a.shape();
        (shape[0] as i32, shape[1] as i32)
    };
    let n = b.shape()[1] as i32;
    
    let result = unsafe {
        ffi::vllm_gemm_forward(
            a.ptr.as_ptr() as *const f32,
            b.ptr.as_ptr() as *const f32,
            c.ptr.as_ptr() as *mut f32,
            m, n, k,
            alpha,
            beta,
        )
    };
    
    if result == 0 {
        Ok(())
    } else {
        Err(KernelsError::from_raw(result))
    }
}