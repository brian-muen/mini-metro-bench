/* Standalone lifecycle check: links only the C simulator and libm. This is not
   a policy-training benchmark; an unserved city is intentionally short-lived. */
#include "csim_native.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int main(int argc, char **argv) {
    uint64_t seed = 300;
    if (argc > 2) { fprintf(stderr, "native-smoke takes one optional seed; use native-smoke [unsigned-64-bit-seed]\n"); return 2; }
    if (argc == 2) {
        char *end;
        errno = 0;
        unsigned long long number = strtoull(argv[1], &end, 10);
        if (argv[1][0] == '-' || !argv[1][0] || *end || errno == ERANGE) {
            fprintf(stderr, "seed '%s' is invalid; use an integer from 0 through 18446744073709551615\n", argv[1]); return 2;
        }
        seed = (uint64_t)number;
    }
    char reason[384];
    clock_t start = clock();
    Csim *world = csim_native_new(seed, reason, sizeof(reason));
    if (!world) { fprintf(stderr, "%s\n", reason); return 1; }
    uint64_t hash = UINT64_C(14695981039346656037);
    for (int i = 0; i < csim_native_station_total(world); i++) {
        double x, y; int shape, step; uint64_t bits;
        csim_native_station_plan(world, i, &x, &y, &shape, &step);
        memcpy(&bits, &x, sizeof(bits)); hash = (hash ^ bits) * UINT64_C(1099511628211);
        memcpy(&bits, &y, sizeof(bits)); hash = (hash ^ bits) * UINT64_C(1099511628211);
        hash = (hash ^ (uint64_t)shape) * UINT64_C(1099511628211);
        hash = (hash ^ (uint64_t)step) * UINT64_C(1099511628211);
    }
    int step_index = 0;
    while (csim_time_ms(world) < 120000 && !csim_game_over(world)) {
        if (csim_week_pending(world)) {
            if (!csim_act(world, CSIM_CHOOSE, NULL, 0, 0, 0, reason, sizeof(reason))) {
                fprintf(stderr, "%s\n", reason); csim_free(world); return 1;
            }
        }
        int budget = 10000;
        if (csim_coast(world, &budget, &step_index) < 0) {
            fprintf(stderr, "%s\n", csim_native_error(world)); csim_free(world); return 1;
        }
    }
    printf("{\"native_revision\":1,\"target_preset\":12,\"seed\":%" PRIu64
           ",\"plan_hash\":\"%016" PRIx64 "\",\"stations\":%d,\"time_ms\":%ld,"
           "\"deliveries\":%d,\"game_over\":%s,\"cpu_seconds\":%.6f}\n",
           seed, hash, csim_station_count(world), csim_time_ms(world), csim_deliveries(world),
           csim_game_over(world) ? "true" : "false", (double)(clock() - start)/CLOCKS_PER_SEC);
    csim_free(world);
    return 0;
}
