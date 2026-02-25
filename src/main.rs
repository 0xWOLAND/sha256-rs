use base64::Engine;
use base64::engine::general_purpose::STANDARD_NO_PAD;

use sha256_rs::{Sha256MetalError, sha256_metal_batch};

const FIXED_PREFIX: &str = "bhargav/this/better/work/";
const MIX: u64 = 0x9e37_79b9_7f4a_7c15;

fn last_chunk(n: u64) -> String {
    STANDARD_NO_PAD.encode(n.to_be_bytes())
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() {
    let workers = std::thread::available_parallelism().map_or(1usize, |n| n.get());
    let batch_size = workers.saturating_mul(4096).max(workers);

    let mut global_min = [0xffu8; 32];
    let mut counters: Vec<u64> = (0..workers as u64).map(|i| i.wrapping_mul(MIX)).collect();

    loop {
        let mut inputs = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            let lane = i % workers;
            let n = counters[lane];
            counters[lane] = counters[lane].wrapping_add(workers as u64);
            inputs.push(format!("{FIXED_PREFIX}{}", last_chunk(n)));
        }

        let refs: Vec<&[u8]> = inputs.iter().map(|s| s.as_bytes()).collect();
        let digests = match sha256_metal_batch(&refs) {
            Ok(d) => d,
            Err(Sha256MetalError::NoMetalDevice) => {
                eprintln!("no Metal device available");
                std::process::exit(1);
            }
            Err(e) => {
                eprintln!("sha256_metal_batch failed: {e}");
                std::process::exit(1);
            }
        };

        for (idx, digest) in digests.iter().enumerate() {
            if *digest < global_min {
                global_min = *digest;
                println!("input={} hash={}", inputs[idx], to_hex(&global_min));
            }
        }
    }
}
