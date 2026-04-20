use clap::Parser;
use vllm_serving::GenerateRequest;

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    #[arg(short, long, default_value = "8000")]
    port: u16,
    
    #[arg(short, long)]
    model: Option<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    
    println!("vLLM API Server starting on port {}", args.port);
    println!("Model: {:?}", args.model);
    
    let request = GenerateRequest {
        prompt: "Hello world".to_string(),
        max_tokens: Some(100),
    };
    
    let result = vllm_serving::run_inference(
        request.prompt,
        request.max_tokens.unwrap_or(100),
    ).await?;
    
    println!("Response: {}", result.text);
    println!("Tokens: {}", result.tokens);
    
    Ok(())
}