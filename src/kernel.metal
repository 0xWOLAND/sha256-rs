#include <metal_stdlib>
using namespace metal;

struct InputMeta {
    ulong offset;
    ulong len;
};

constant uint K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint rotr(uint x, uint n) {
    return (x >> n) | (x << (32 - n));
}

inline uint ch(uint x, uint y, uint z) {
    return (x & y) ^ (~x & z);
}

inline uint maj(uint x, uint y, uint z) {
    return (x & y) ^ (x & z) ^ (y & z);
}

inline uint big_sigma0(uint x) {
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22);
}

inline uint big_sigma1(uint x) {
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25);
}

inline uint small_sigma0(uint x) {
    return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
}

inline uint small_sigma1(uint x) {
    return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10);
}

kernel void sha256_kernel_batch(
    device const uchar* all_input [[buffer(0)]],
    device const InputMeta* metas [[buffer(1)]],
    device uchar* output [[buffer(2)]],
    constant ulong& input_count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= input_count) {
        return;
    }

    ulong input_offset = metas[i].offset;
    ulong input_len = metas[i].len;
    device const uchar* input = all_input + input_offset;

    uint h0 = 0x6a09e667u;
    uint h1 = 0xbb67ae85u;
    uint h2 = 0x3c6ef372u;
    uint h3 = 0xa54ff53au;
    uint h4 = 0x510e527fu;
    uint h5 = 0x9b05688cu;
    uint h6 = 0x1f83d9abu;
    uint h7 = 0x5be0cd19u;

    ulong bit_len = input_len * 8ul;
    ulong num_blocks = (input_len + 9ul + 63ul) / 64ul;
    ulong total_len = num_blocks * 64ul;

    for (ulong block_idx = 0; block_idx < num_blocks; block_idx++) {
        uchar block[64];

        for (uint j = 0; j < 64; j++) {
            ulong idx = block_idx * 64ul + (ulong)j;
            uchar b = 0;

            if (idx < input_len) {
                b = input[idx];
            } else if (idx == input_len) {
                b = 0x80u;
            } else if (idx >= total_len - 8ul) {
                ulong shift = (total_len - 1ul - idx) * 8ul;
                b = (uchar)((bit_len >> shift) & 0xfful);
            }

            block[j] = b;
        }

        uint w[64];
        for (uint t = 0; t < 16; t++) {
            uint b0 = (uint)block[t * 4 + 0];
            uint b1 = (uint)block[t * 4 + 1];
            uint b2 = (uint)block[t * 4 + 2];
            uint b3 = (uint)block[t * 4 + 3];
            w[t] = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;
        }

        for (uint t = 16; t < 64; t++) {
            w[t] = small_sigma1(w[t - 2]) + w[t - 7] + small_sigma0(w[t - 15]) + w[t - 16];
        }

        uint a = h0;
        uint b = h1;
        uint c = h2;
        uint d = h3;
        uint e = h4;
        uint f = h5;
        uint g = h6;
        uint h = h7;

        for (uint t = 0; t < 64; t++) {
            uint t1 = h + big_sigma1(e) + ch(e, f, g) + K[t] + w[t];
            uint t2 = big_sigma0(a) + maj(a, b, c);
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }

        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
        h4 += e;
        h5 += f;
        h6 += g;
        h7 += h;
    }

    ulong out_base = i * 32ul;
    uint digest[8] = { h0, h1, h2, h3, h4, h5, h6, h7 };
    for (uint d = 0; d < 8; d++) {
        uint x = digest[d];
        output[out_base + d * 4ul + 0ul] = (uchar)((x >> 24) & 0xffu);
        output[out_base + d * 4ul + 1ul] = (uchar)((x >> 16) & 0xffu);
        output[out_base + d * 4ul + 2ul] = (uchar)((x >> 8) & 0xffu);
        output[out_base + d * 4ul + 3ul] = (uchar)(x & 0xffu);
    }
}
