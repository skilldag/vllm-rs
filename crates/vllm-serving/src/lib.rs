pub mod serve;
pub mod api;

pub use serve::{GenerateRequest, GenerateResponse, run_inference, start_server};

#[allow(dead_code)]
pub enum ServeError {
    ServerError(String),
}