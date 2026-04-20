fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    
    // Link against the vLLM shared library
    // Path will be discovered at runtime or set by vLLM build
    if let Ok(vllm_path) = std::env::var("VLLM_LIB_PATH") {
        println!("cargo:rustc-link-search=native={}", vllm_path);
    }
    
    #[cfg(target_os = "linux")]
    {
        println!("cargo:rustc-link-search=native=/usr/local/lib");
        println!("cargo:rustc-link-lib=dl");
    }
    
    println!("cargo:rustc-link-lib=vllm");
}