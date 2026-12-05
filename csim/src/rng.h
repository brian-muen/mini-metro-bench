#ifndef CSIM_RNG_H
#define CSIM_RNG_H
#include <stdint.h>

/* CPython 3.13 random.Random (MT19937). Seeded the way SimulationContext seeds
   python_random: NumPy 2.5.1 SeedSequence(seed).spawn(2)[0].generate_state(4).
   csim_rng_unit is Random.random(), the 53-bit value in [0, 1). csim_rng_below
   is Random._randbelow. */
#define CSIM_MT_N 624
typedef struct {
    uint32_t state[CSIM_MT_N];
    int index;
} CsimRng;

void csim_rng_seed_game(CsimRng *rng, uint64_t seed);
/* Offer stream: Random(int.from_bytes(sha256(repr((week, getstate())))[:8], "big")).
   Reads game and does not draw from it. */
void csim_rng_reseed_offers(CsimRng *offer, const CsimRng *game, int week_index);
uint32_t csim_rng_below(CsimRng *rng, uint32_t bound);
double csim_rng_unit(CsimRng *rng);
void csim_rng_shuffle(CsimRng *rng, int *items, int count);
#endif
