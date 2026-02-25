#[cfg(target_os = "macos")]
mod metal_runtime;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Sha256MetalError {
    #[error("no Metal device available")]
    NoMetalDevice,
    #[error("failed to compile Metal library: {0}")]
    LibraryCompile(String),
    #[error("Metal SHA-256 kernel function not found")]
    FunctionNotFound,
    #[error("failed to create compute pipeline: {0}")]
    PipelineCreation(String),
    #[error("failed to allocate Metal buffer")]
    BufferAllocation,
    #[error("failed to encode Metal command buffer")]
    CommandEncoding,
    #[error("Metal command buffer execution failed: {0}")]
    ExecutionFailed(String),
    #[error("input length is too large")]
    InputTooLarge,
    #[error("this crate currently supports only macOS")]
    UnsupportedPlatform,
}

/// Computes SHA-256 using a pure Metal compute kernel.
pub fn sha256_metal(input: &[u8]) -> Result<[u8; 32], Sha256MetalError> {
    #[cfg(target_os = "macos")]
    {
        metal_runtime::sha256_metal_impl(input)
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = input;
        Err(Sha256MetalError::UnsupportedPlatform)
    }
}

/// Computes SHA-256 for many inputs in one GPU dispatch (one Metal thread per input).
pub fn sha256_metal_batch(inputs: &[&[u8]]) -> Result<Vec<[u8; 32]>, Sha256MetalError> {
    #[cfg(target_os = "macos")]
    {
        metal_runtime::sha256_metal_batch_impl(inputs)
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = inputs;
        Err(Sha256MetalError::UnsupportedPlatform)
    }
}