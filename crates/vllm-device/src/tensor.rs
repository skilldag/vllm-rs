use crate::ffi::cuda::{self, CudaPtr};
use crate::device::{Device, DevicePtr, DeviceType};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DataType {
    FP32,
    FP16,
    BF16,
    INT8,
    INT32,
}

impl DataType {
    pub fn size(&self) -> usize {
        match self {
            DataType::FP32 => 4,
            DataType::FP16 => 2,
            DataType::BF16 => 2,
            DataType::INT8 => 1,
            DataType::INT32 => 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub ptr: DevicePtr,
    pub shape: Vec<usize>,
    pub dtype: DataType,
    pub device_type: DeviceType,
    pub elements: usize,
}

impl Tensor {
    pub fn zeros<D: Device>(shape: &[usize], dtype: DataType, device: &D) -> Self {
        let elements: usize = shape.iter().product();
        let size = elements * dtype.size();
        
        let ptr = device.allocate(size);
        
        Self {
            ptr,
            shape: shape.to_vec(),
            dtype,
            device_type: device.device_type(),
            elements,
        }
    }

    pub fn from_slice<T: Clone, D: Device>(data: &[T], shape: &[usize], dtype: DataType, device: &D) -> Self {
        let elements: usize = shape.iter().product();
        let size = elements * dtype.size();
        
        let ptr = device.allocate(size);
        
        let host_ptr = data.as_ptr() as *const libc::c_void;
        let dev_ptr = ptr.as_ptr();
        
        unsafe {
            cuda::cuda_memcpy_to_device(dev_ptr, host_ptr, size);
        }
        
        Self {
            ptr,
            shape: shape.to_vec(),
            dtype,
            device_type: device.device_type(),
            elements,
        }
    }

    pub fn to_vec(&self) -> Vec<u8> {
        if self.elements == 0 {
            return Vec::new();
        }
        
        let size = self.elements * self.dtype.size();
        let mut host_buf: Vec<u8> = vec![0; size];
        
        let src = self.ptr.as_ptr();
        let dst = host_buf.as_mut_ptr() as *mut libc::c_void;
        unsafe {
            cuda::cuda_memcpy_to_host(dst, src, size);
        }
        
        host_buf
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn elements(&self) -> usize {
        self.elements
    }

    pub fn bytes(&self) -> usize {
        self.elements * self.dtype.size()
    }

    pub fn device_type(&self) -> DeviceType {
        self.device_type
    }

    pub fn is_contiguous(&self) -> bool {
        true
    }

    pub fn reshape(&self, new_shape: &[usize]) -> Option<Self> {
        let new_elements: usize = new_shape.iter().product();
        if new_elements != self.elements {
            return None;
        }
        
        Some(Self {
            ptr: DevicePtr {
                inner: CudaPtr {
                    ptr: self.ptr.inner.ptr,
                    size: self.ptr.inner.size,
                },
            },
            shape: new_shape.to_vec(),
            dtype: self.dtype,
            device_type: self.device_type,
            elements: self.elements,
        })
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        // DevicePtr handles cleanup
    }
}