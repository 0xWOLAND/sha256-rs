use rand::{Rng, SeedableRng, rngs::StdRng};
use sha2::{Digest, Sha256};

use sha256_rs::{Sha256MetalError, sha256_metal };

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
}

fn sha256_ref(input: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(input);
    let out = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&out);
    digest
}

fn hash_or_skip(input: &[u8]) -> Option<[u8; 32]> {
    match sha256_metal(input) {
        Ok(d) => Some(d),
        Err(Sha256MetalError::NoMetalDevice) | Err(Sha256MetalError::UnsupportedPlatform) => None,
        Err(e) => panic!("sha256_metal failed: {e}"),
    }
}

#[test]
fn known_vectors() {
    let vectors: [(&[u8], &str); 4] = [
        (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        (b"hello world", "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ];

    for (input, expected_hex) in vectors {
        let Some(digest) = hash_or_skip(input) else {
            eprintln!("Skipping known_vectors: no Metal device/platform support");
            return;
        };
        assert_eq!(to_hex(&digest), expected_hex);
    }
}

#[test]
fn boundary_lengths_match_reference() {
    let lengths = [0usize, 1, 2, 55, 56, 57, 63, 64, 65, 127, 128, 129];

    for len in lengths {
        let input: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(31)).collect();
        let Some(gpu) = hash_or_skip(&input) else {
            eprintln!("Skipping boundary_lengths_match_reference: no Metal device/platform support");
            return;
        };
        assert_eq!(gpu, sha256_ref(&input), "mismatch for len={len}");
    }
}

#[test]
fn randomized_matches_reference() {
    let mut rng = StdRng::seed_from_u64(0x5eed);

    for _ in 0..128 {
        let len = rng.random_range(0..4096usize);
        let mut input = vec![0u8; len];
        rng.fill(input.as_mut_slice());

        let Some(gpu) = hash_or_skip(&input) else {
            eprintln!("Skipping randomized_matches_reference: no Metal device/platform support");
            return;
        };

        assert_eq!(gpu, sha256_ref(&input));
    }
}

#[test]
fn repeated_calls_stable() {
    let input = b"repeatability-check";

    let Some(first) = hash_or_skip(input) else {
        eprintln!("Skipping repeated_calls_stable: no Metal device/platform support");
        return;
    };

    for _ in 0..16 {
        let Some(next) = hash_or_skip(input) else {
            eprintln!("Skipping repeated_calls_stable: no Metal device/platform support");
            return;
        };
        assert_eq!(next, first);
    }
}
