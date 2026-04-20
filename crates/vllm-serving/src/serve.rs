use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_tokens: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResponse {
    pub text: String,
    pub tokens: usize,
}

#[allow(dead_code)]
pub async fn run_inference(
    prompt: String,
    max_tokens: usize,
) -> Result<GenerateResponse, String> {
    Ok(GenerateResponse {
        text: format!("Generated: {}", prompt),
        tokens: max_tokens,
    })
}

#[allow(dead_code)]
pub async fn start_server() -> Result<(), String> {
    Ok(())
}