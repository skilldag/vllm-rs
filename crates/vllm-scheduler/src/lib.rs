pub mod request;
pub mod scheduler;
pub mod batcher;

pub use request::{Request, RequestState};
pub use scheduler::Scheduler;
pub use batcher::Batcher;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SchedulerError {
    #[error("OOM: {0}")]
    OutOfMemory(String),
    #[error("Request not found: {0}")]
    RequestNotFound(String),
}