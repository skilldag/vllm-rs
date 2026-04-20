use crate::ffi::cuda::{self, CudaPtr};
use crate::VllmError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    Cpu,
    Cuda,
    Metal,
    Vulkan,
}

pub struct DevicePtr {
    pub inner: CudaPtr,
}

impl Clone for DevicePtr {
    fn clone(&self) -> Self {
        Self {
            inner: CudaPtr {
                ptr: self.inner.ptr,
                size: self.inner.size,
            },
        }
    }
}

impl std::fmt::Debug for DevicePtr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DevicePtr")
            .field("ptr", &self.inner.as_ptr())
            .field("size", &self.inner.size())
            .finish()
    }
}

impl DevicePtr {
    pub fn null() -> Self {
        Self {
            inner: CudaPtr::null(),
        }
    }

    pub fn is_null(&self) -> bool {
        self.inner.is_null()
    }

    pub fn as_ptr(&self) -> *mut libc::c_void {
        self.inner.as_ptr()
    }

    pub fn size(&self) -> usize {
        self.inner.size()
    }
}

pub trait Device: Send + Sync {
    fn allocate(&self, size: usize) -> DevicePtr;
    fn deallocate(&self, ptr: DevicePtr);
    fn synchronize(&self) -> Result<(), VllmError>;
    fn device_type(&self) -> DeviceType;
    fn device_id(&self) -> usize;
}

pub struct CudaDevice {
    device_id: usize,
}

impl CudaDevice {
    pub fn new(device_id: usize) -> Self {
        unsafe {
            cuda::cudaSetDevice(device_id as libc::c_int);
        }
        Self { device_id }
    }

    pub fn current() -> Self {
        let mut id: libc::c_int = 0;
        unsafe {
            cuda::cudaGetDevice(&mut id);
        }
        Self {
            device_id: id as usize,
        }
    }
}

impl Device for CudaDevice {
    fn allocate(&self, size: usize) -> DevicePtr {
        match cuda::cuda_alloc(size) {
            Ok(ptr) => DevicePtr { inner: ptr },
            Err(e) => panic!("CUDA allocation failed: {:?}", e),
        }
    }

    fn deallocate(&self, ptr: DevicePtr) {
        let _ = cuda::cuda_free(ptr.inner);
    }

    fn synchronize(&self) -> Result<(), VllmError> {
        cuda::cuda_synchronize()
            .map_err(|e| VllmError::DeviceError(format!("{:?}", e)))
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cuda
    }

    fn device_id(&self) -> usize {
        self.device_id
    }
}