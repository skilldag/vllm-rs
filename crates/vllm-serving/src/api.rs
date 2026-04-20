use crate::serve::{GenerateRequest, GenerateResponse, run_inference};

#[allow(dead_code)]
pub async fn handle_v1_completions(
    req: GenerateRequest,
) -> Result<GenerateResponse, String> {
    let max_tokens = req.max_tokens.unwrap_or(100);
    run_inference(req.prompt, max_tokens).await
}