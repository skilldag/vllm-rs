use libc::{c_int, c_void, size_t};
use std::ptr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum CudaError {
    Success = 0,
    InvalidValue = 1,
    OutOfMemory = 2,
    NotInitialized = 3,
    Deinitialized = 4,
    ProfilerDisabled = 5,
    ApiRaceMargin = 6,
    Unknown = 999,
}

impl CudaError {
    pub fn from_raw(err: c_int) -> Self {
        match err {
            0 => CudaError::Success,
            1 => CudaError::InvalidValue,
            2 => CudaError::OutOfMemory,
            3 => CudaError::NotInitialized,
            4 => CudaError::Deinitialized,
            5 => CudaError::ProfilerDisabled,
            6 => CudaError::ApiRaceMargin,
            _ => CudaError::Unknown,
        }
    }
}

#[link(name = "cudart")]
extern "C" {
    pub fn cudaMalloc(ptr: *mut *mut c_void, size: size_t) -> c_int;
    pub fn cudaFree(ptr: *mut c_void) -> c_int;
    pub fn cudaMemcpy(
        dst: *mut c_void,
        src: *const c_void,
        size: size_t,
        kind: c_int,
    ) -> c_int;
    pub fn cudaSetDevice(device: c_int) -> c_int;
    pub fn cudaGetDevice(device: *mut c_int) -> c_int;
    pub fn cudaDeviceSynchronize() -> c_int;
}

/// Copies memory from host to device
/// # Safety
/// Caller must ensure valid pointers and size
pub unsafe fn cuda_memcpy_to_device(dst: *mut c_void, src: *const c_void, size: size_t) -> c_int {
    cudaMemcpy(dst, src, size, 1)
}

/// Copies memory from device to host
/// # Safety
/// Caller must ensure valid pointers and size
pub unsafe fn cuda_memcpy_to_host(dst: *mut c_void, src: *const c_void, size: size_t) -> c_int {
    cudaMemcpy(dst, src, size, 2)
}

pub struct CudaPtr {
    pub ptr: *mut c_void,
    pub size: usize,
}

impl CudaPtr {
    pub fn null() -> Self {
        Self {
            ptr: ptr::null_mut(),
            size: 0,
        }
    }

    pub fn is_null(&self) -> bool {
        self.ptr.is_null()
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }
}

impl Drop for CudaPtr {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }
}

pub fn cuda_alloc(size: usize) -> Result<CudaPtr, CudaError> {
    let mut ptr: *mut c_void = ptr::null_mut();
    let result = unsafe { cudaMalloc(&mut ptr, size) };
    
    if result == 0 {
        Ok(CudaPtr { ptr, size })
    } else {
        Err(CudaError::from_raw(result))
    }
}

pub fn cuda_free(ptr: CudaPtr) -> Result<(), CudaError> {
    let result = unsafe { cudaFree(ptr.ptr) };
    if result == 0 {
        Ok(())
    } else {
        Err(CudaError::from_raw(result))
    }
}

pub fn cuda_synchronize() -> Result<(), CudaError> {
    let result = unsafe { cudaDeviceSynchronize() };
    if result == 0 {
        Ok(())
    } else {
        Err(CudaError::from_raw(result))
    }
}