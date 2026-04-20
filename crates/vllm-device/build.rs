fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    
    #[cfg(target_os = "linux")]
    {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=cudart");
    }
    
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib");
        println!("cargo:rustc-link-lib=cudart");
    }
    
    #[cfg(target_os = "windows")]
    {
        println!("cargo:rustc-link-search=native=C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.4\\lib\\x64");
        println!("cargo:rustc-link-lib=cudart");
    }
}