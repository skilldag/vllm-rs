# vLLM Rust

Rust implementation of vLLM (Very Large Language Model serving).

## Architecture

8 layers implementing different components:

- **vllm-core**: Configuration, logging, errors (Foundation)
- **vllm-device**: GPU memory abstraction, CUDA FFI
- **vllm-kernels**: CUDA kernel bindings
- **vllm-model**: HuggingFace model loader
- **vllm-engine**: Transformer forward pass + sampling
- **vllm-scheduler**: Request batching
- **vllm-serving**: API types
- **vllm-api-server**: HTTP server

## Building

```bash
cargo build --workspace
cargo test --workspace
```

## License

Apache 2.0