/* MT19937 and its seeding, matching the Python game's random generators.
   Twist, init_by_array, random() and getrandbits: CPython 3.13.15
   Modules/_randommodule.c. SeedSequence mix and spawn: NumPy 2.5.1
   numpy/random/bit_generator.pyx. Offer derivation: weekly_offers.py
   offer_rng_for_current_week at 2178707, sha256 of repr((week, getstate())). */
#include "rng.h"
#include <stdio.h>
#include <string.h>

enum { MT_N = CSIM_MT_N, MT_M = 397 };

static uint32_t twist_word(CsimRng *rng) {
    uint32_t *mt = rng->state;
    if (rng->index >= MT_N) {
        for (int kk = 0; kk < MT_N - MT_M; kk++) {
            uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
            mt[kk] = mt[kk + MT_M] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        }
        for (int kk = MT_N - MT_M; kk < MT_N - 1; kk++) {
            uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
            mt[kk] = mt[kk + (MT_M - MT_N)] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        }
        uint32_t y = (mt[MT_N - 1] & 0x80000000u) | (mt[0] & 0x7fffffffu);
        mt[MT_N - 1] = mt[MT_M - 1] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        rng->index = 0;
    }
    uint32_t y = mt[rng->index++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

static void init_genrand(CsimRng *rng, uint32_t seed) {
    rng->state[0] = seed;
    for (int i = 1; i < MT_N; i++)
        rng->state[i] = 1812433253u * (rng->state[i - 1] ^ (rng->state[i - 1] >> 30)) + (uint32_t)i;
    rng->index = MT_N;
}

static void init_by_array(CsimRng *rng, const uint32_t *key, int key_length) {
    init_genrand(rng, 19650218u);
    int i = 1, j = 0;
    for (int k = MT_N > key_length ? MT_N : key_length; k; k--) {
        rng->state[i] = (rng->state[i] ^ ((rng->state[i - 1] ^ (rng->state[i - 1] >> 30)) * 1664525u))
            + key[j] + (uint32_t)j;
        if (++i >= MT_N) { rng->state[0] = rng->state[MT_N - 1]; i = 1; }
        if (++j >= key_length) j = 0;
    }
    for (int k = MT_N - 1; k; k--) {
        rng->state[i] = (rng->state[i] ^ ((rng->state[i - 1] ^ (rng->state[i - 1] >> 30)) * 1566083941u))
            - (uint32_t)i;
        if (++i >= MT_N) { rng->state[0] = rng->state[MT_N - 1]; i = 1; }
    }
    rng->state[0] = 0x80000000u;
}

static uint32_t hashmix(uint32_t value, uint32_t *hash_const) {
    value ^= *hash_const;
    *hash_const *= 0x931e8875u;
    value *= *hash_const;
    value ^= value >> 16;
    return value;
}

static uint32_t mix_words(uint32_t x, uint32_t y) {
    uint32_t result = 0xca01f9ddu * x - 0x4973f715u * y;
    result ^= result >> 16;
    return result;
}

static void mix_entropy(uint32_t pool[4], const uint32_t *entropy, int count) {
    uint32_t hash = 0x43b0d7e5u;
    for (int i = 0; i < 4; i++) pool[i] = hashmix(i < count ? entropy[i] : 0, &hash);
    for (int src = 0; src < 4; src++)
        for (int dst = 0; dst < 4; dst++)
            if (src != dst) pool[dst] = mix_words(pool[dst], hashmix(pool[src], &hash));
    for (int src = 4; src < count; src++)
        for (int dst = 0; dst < 4; dst++)
            pool[dst] = mix_words(pool[dst], hashmix(entropy[src], &hash));
}

static void generate_state(const uint32_t pool[4], uint32_t out[4]) {
    uint32_t hash = 0x8b51f9ddu;
    for (int i = 0; i < 4; i++) {
        uint32_t value = pool[i] ^ hash;
        hash *= 0x58f38dedu;
        value *= hash;
        out[i] = value ^ (value >> 16);
    }
}

static void seed_words(CsimRng *rng, const uint32_t *words, int count) {
    while (count > 1 && words[count - 1] == 0) count--;
    init_by_array(rng, words, count);
}

void csim_rng_seed_game(CsimRng *rng, uint64_t seed) {
    uint32_t entropy[8];
    int count = 0;
    entropy[count++] = (uint32_t)seed;
    if (seed > 0xffffffffu) entropy[count++] = (uint32_t)(seed >> 32);
    /* Spawn child 0 pads a short entropy pool before its spawn key, NumPy 1.19+. */
    if (count < 4)
        while (count < 4) entropy[count++] = 0;
    entropy[count++] = 0;
    uint32_t pool[4], words[4];
    mix_entropy(pool, entropy, count);
    generate_state(pool, words);
    seed_words(rng, words, 4);
}

uint32_t csim_rng_below(CsimRng *rng, uint32_t bound) {
    /* bound 1 still draws, the way Random._randbelow(1) rejects every 1-bit. */
    if (bound < 1) return 0;
    int bits = 32 - __builtin_clz(bound);
    uint32_t draw;
    do { draw = twist_word(rng) >> (32 - bits); } while (draw >= bound);
    return draw;
}

double csim_rng_unit(CsimRng *rng) {
    uint32_t a = twist_word(rng) >> 5, b = twist_word(rng) >> 6;
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
}

void csim_rng_shuffle(CsimRng *rng, int *items, int count) {
    for (int i = count - 1; i > 0; i--) {
        uint32_t chosen = csim_rng_below(rng, (uint32_t)(i + 1));
        int saved = items[i];
        items[i] = items[chosen];
        items[chosen] = saved;
    }
}

static uint32_t rotr(uint32_t value, int bits) {
    return (value >> bits) | (value << (32 - bits));
}

static void sha256(const unsigned char *message, size_t length, unsigned char out[32]) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned char block[64];
    size_t offset = 0;
    uint64_t bits = (uint64_t)length * 8u;
    while (offset + 64 <= length) {
        memcpy(block, message + offset, 64);
        offset += 64;
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16)
                | ((uint32_t)block[i * 4 + 2] << 8) | block[i * 4 + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + S0 + maj;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    size_t tail = length - offset;
    memset(block, 0, 64);
    memcpy(block, message + offset, tail);
    block[tail] = 0x80;
    if (tail >= 56) {
        /* Full block of the tail, then a length block. Reuse the compression by recursion of one step. */
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16)
                | ((uint32_t)block[i * 4 + 2] << 8) | block[i * 4 + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + S0 + maj;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
        memset(block, 0, 64);
    }
    block[63] = (unsigned char)bits; block[62] = (unsigned char)(bits >> 8);
    block[61] = (unsigned char)(bits >> 16); block[60] = (unsigned char)(bits >> 24);
    block[59] = (unsigned char)(bits >> 32); block[58] = (unsigned char)(bits >> 40);
    block[57] = (unsigned char)(bits >> 48); block[56] = (unsigned char)(bits >> 56);
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16)
            | ((uint32_t)block[i * 4 + 2] << 8) | block[i * 4 + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = hh + S1 + ch + k[i] + w[i];
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + S0 + maj;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    for (int i = 0; i < 8; i++) {
        out[i * 4] = (unsigned char)(h[i] >> 24);
        out[i * 4 + 1] = (unsigned char)(h[i] >> 16);
        out[i * 4 + 2] = (unsigned char)(h[i] >> 8);
        out[i * 4 + 3] = (unsigned char)h[i];
    }
}

void csim_rng_reseed_offers(CsimRng *offer, const CsimRng *game, int week_index) {
    char text[8192];
    int used = snprintf(text, sizeof(text), "(%d, (3, (", week_index);
    for (int i = 0; i < MT_N; i++)
        used += snprintf(text + used, sizeof(text) - (size_t)used, "%s%u", i ? ", " : "", game->state[i]);
    used += snprintf(text + used, sizeof(text) - (size_t)used, ", %d), None))", game->index);
    if (used < 1 || (size_t)used >= sizeof(text)) return;
    unsigned char digest[32];
    sha256((const unsigned char *)text, (size_t)used, digest);
    uint64_t mixed = 0;
    for (int i = 0; i < 8; i++) mixed = (mixed << 8) | digest[i];
    uint32_t words[2] = {(uint32_t)mixed, (uint32_t)(mixed >> 32)};
    seed_words(offer, words, mixed > 0xffffffffu ? 2 : 1);
}
