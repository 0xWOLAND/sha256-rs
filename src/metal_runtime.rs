#![cfg(target_os = "macos")]

use core::mem::size_of;

use objc2::rc::autoreleasepool;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSString, NSUInteger};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLResourceOptions, MTLSize,
};

use crate::Sha256MetalError;

const SHA256_KERNEL_SRC: &str = include_str!("kernel.metal");
const KERNEL_FUNCTION_NAME: &str = "sha256_kernel_batch";
const DIGEST_LEN: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct InputMeta {
    offset: u64,
    len: u64,
}

pub(crate) fn sha256_metal_impl(input: &[u8]) -> Result<[u8; DIGEST_LEN], Sha256MetalError> {
    let one = [input];
    let mut out = sha256_metal_batch_impl(&one)?;
    Ok(out.remove(0))
}

pub(crate) fn sha256_metal_batch_impl(inputs: &[&[u8]]) -> Result<Vec<[u8; DIGEST_LEN]>, Sha256MetalError> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }

    let packed = pack_inputs(inputs)?;
    let count = u64::try_from(inputs.len()).map_err(|_| Sha256MetalError::InputTooLarge)?;

    autoreleasepool(|_| {
        let device = MTLCreateSystemDefaultDevice().ok_or(Sha256MetalError::NoMetalDevice)?;
        let queue = device
            .newCommandQueue()
            .ok_or(Sha256MetalError::CommandEncoding)?;
        let pipeline = create_pipeline(&device)?;

        let input_buffer = create_shared_buffer(&device, packed.bytes.len().max(1))?;
        write_bytes(&input_buffer, &packed.bytes);

        let meta_buffer = create_shared_buffer(&device, packed.metas.len() * size_of::<InputMeta>())?;
        write_metas(&meta_buffer, &packed.metas);

        let output_bytes_len = inputs
            .len()
            .checked_mul(DIGEST_LEN)
            .ok_or(Sha256MetalError::InputTooLarge)?;
        let output_buffer = create_shared_buffer(&device, output_bytes_len)?;

        let count_buffer = create_shared_buffer(&device, size_of::<u64>())?;
        write_bytes(&count_buffer, &count.to_ne_bytes());

        encode_and_run_batch(
            &queue,
            &pipeline,
            &input_buffer,
            &meta_buffer,
            &output_buffer,
            &count_buffer,
            inputs.len(),
        )?;

        read_digests(&output_buffer, inputs.len())
    })
}

struct PackedInputs {
    bytes: Vec<u8>,
    metas: Vec<InputMeta>,
}

fn pack_inputs(inputs: &[&[u8]]) -> Result<PackedInputs, Sha256MetalError> {
    let total_bytes = inputs
        .iter()
        .try_fold(0usize, |acc, item| acc.checked_add(item.len()))
        .ok_or(Sha256MetalError::InputTooLarge)?;

    let mut bytes = Vec::with_capacity(total_bytes);
    let mut metas = Vec::with_capacity(inputs.len());

    for input in inputs {
        let offset = u64::try_from(bytes.len()).map_err(|_| Sha256MetalError::InputTooLarge)?;
        let len = u64::try_from(input.len()).map_err(|_| Sha256MetalError::InputTooLarge)?;
        metas.push(InputMeta { offset, len });
        bytes.extend_from_slice(input);
    }

    Ok(PackedInputs { bytes, metas })
}

fn create_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, Sha256MetalError> {
    let source = NSString::from_str(SHA256_KERNEL_SRC);
    let library = device
        .newLibraryWithSource_options_error(&source, None)
        .map_err(|err| Sha256MetalError::LibraryCompile(err.to_string()))?;

    let kernel_name = NSString::from_str(KERNEL_FUNCTION_NAME);
    let function = library
        .newFunctionWithName(&kernel_name)
        .ok_or(Sha256MetalError::FunctionNotFound)?;

    device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|err| Sha256MetalError::PipelineCreation(err.to_string()))
}

fn create_shared_buffer(
    device: &ProtocolObject<dyn MTLDevice>,
    len: usize,
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, Sha256MetalError> {
    device
        .newBufferWithLength_options(len as NSUInteger, MTLResourceOptions::StorageModeShared)
        .ok_or(Sha256MetalError::BufferAllocation)
}

fn write_bytes(buffer: &ProtocolObject<dyn MTLBuffer>, data: &[u8]) {
    debug_assert!(data.len() <= buffer.length());
    if data.is_empty() {
        return;
    }

    unsafe {
        let dst = core::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<u8>(), data.len());
        dst.copy_from_slice(data);
    }
}

fn write_metas(buffer: &ProtocolObject<dyn MTLBuffer>, metas: &[InputMeta]) {
    let byte_len = metas.len() * size_of::<InputMeta>();
    if byte_len == 0 {
        return;
    }

    let bytes = unsafe { core::slice::from_raw_parts(metas.as_ptr().cast::<u8>(), byte_len) };
    write_bytes(buffer, bytes);
}

fn read_digests(
    buffer: &ProtocolObject<dyn MTLBuffer>,
    count: usize,
) -> Result<Vec<[u8; DIGEST_LEN]>, Sha256MetalError> {
    let byte_len = count
        .checked_mul(DIGEST_LEN)
        .ok_or(Sha256MetalError::InputTooLarge)?;

    let bytes = unsafe { core::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u8>(), byte_len) };

    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(DIGEST_LEN) {
        let mut digest = [0u8; DIGEST_LEN];
        digest.copy_from_slice(chunk);
        out.push(digest);
    }
    Ok(out)
}

fn encode_and_run_batch(
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    input_bytes: &ProtocolObject<dyn MTLBuffer>,
    metas: &ProtocolObject<dyn MTLBuffer>,
    output: &ProtocolObject<dyn MTLBuffer>,
    count_buffer: &ProtocolObject<dyn MTLBuffer>,
    count: usize,
) -> Result<(), Sha256MetalError> {
    let command_buffer = queue
        .commandBuffer()
        .ok_or(Sha256MetalError::CommandEncoding)?;
    let encoder = command_buffer
        .computeCommandEncoder()
        .ok_or(Sha256MetalError::CommandEncoding)?;

    encoder.setComputePipelineState(pipeline);
    set_buffer(&encoder, 0, input_bytes);
    set_buffer(&encoder, 1, metas);
    set_buffer(&encoder, 2, output);
    set_buffer(&encoder, 3, count_buffer);

    let grid = MTLSize {
        width: count as NSUInteger,
        height: 1,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: best_threadgroup_width(pipeline, count) as NSUInteger,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreads_threadsPerThreadgroup(grid, threads_per_group);
    encoder.endEncoding();

    command_buffer.commit();
    command_buffer.waitUntilCompleted();

    if command_buffer.status() == MTLCommandBufferStatus::Completed {
        return Ok(());
    }

    let message = command_buffer
        .error()
        .map(|e| e.to_string())
        .unwrap_or_else(|| "unknown Metal execution error".to_string());
    Err(Sha256MetalError::ExecutionFailed(message))
}

fn best_threadgroup_width(pipeline: &ProtocolObject<dyn MTLComputePipelineState>, count: usize) -> usize {
    let max_threads = (pipeline.maxTotalThreadsPerThreadgroup() as usize).max(1);
    let simd_width = (pipeline.threadExecutionWidth() as usize).max(1);

    let mut width = count.min(max_threads);
    if width >= simd_width {
        width = (width / simd_width) * simd_width;
    }
    width.max(1)
}

fn set_buffer(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    index: NSUInteger,
    buffer: &ProtocolObject<dyn MTLBuffer>,
) {
    // SAFETY: Buffers stay alive through command completion; offset/index are valid.
    unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) }
}
