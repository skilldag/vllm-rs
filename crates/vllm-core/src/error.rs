use thiserror::Error;

#[derive(Error, Debug)]
pub enum VllmError {
    #[error("Out of memory: {0}")]
    OutOfMemory(String),
    
    #[error("Model not found: {0}")]
    ModelNotFound(String),
    
    #[error("Invalid input: {0}")]
    InvalidInput(String),
    
    #[error("Runtime error: {0}")]
    RuntimeError(String),
    
    #[error("Not supported: {0}")]
    NotSupported(String),
    
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),
    
    #[error("Serialization error: {0}")]
    SerializationError(String),
}