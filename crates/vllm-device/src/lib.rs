pub mod ffi;
pub mod device;
pub mod tensor;

pub use device::{Device, DevicePtr, DeviceType, CudaDevice};
pub use tensor::{Tensor, DataType};

#[derive(Debug, thiserror::Error)]
pub enum VllmError {
    #[error("CUDA error: {0}")]
    CudaError(String),
    #[error("Device error: {0}")]
    DeviceError(String),
    #[error("Tensor error: {0}")]
    TensorError(String),
    #[error("OOM: {0}")]
    OutOfMemory(String),
}