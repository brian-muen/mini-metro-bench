/* glibc hides clock_gettime when the file is compiled as -std=c11. */
#define _POSIX_C_SOURCE 199309L

#include "csim.h"

#include <stdio.h>
#include <time.h>

/* A busy line, timed in C. Stations sit 400 apart. A passenger appears at
   each station every 8 s, bound for the next station's shape. */

static double seconds_since(struct timespec start) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)(now.tv_sec - start.tv_sec) +
           (double)(now.tv_nsec - start.tv_nsec) / 1e9;
}

int main(void) {
    enum { STATIONS = 6, DT = 16, LIMIT = 600000, SPAWN = 8000 };
    Csim *world = csim_new();
    int shapes[STATIONS] = {2, 3, 1, 4, 2, 3};
    int indexes[STATIONS];
    double xy[STATIONS * 2];
    int i;
    struct timespec start;
    double elapsed;
    if (world == NULL) {
        fprintf(stderr, "csim_new failed\n");
        return 1;
    }
    for (i = 0; i < STATIONS; i++) {
        indexes[i] = csim_add_station(world, 100.0 + 400.0 * i, 400.0, shapes[i]);
        xy[2 * i] = 100.0 + 400.0 * i;
        xy[2 * i + 1] = 400.0;
        if (indexes[i] < 0) {
            fprintf(stderr, "station %d was rejected\n", i);
            return 1;
        }
    }
    if (csim_add_line(world, indexes, STATIONS, xy, STATIONS) < 0 ||
        csim_add_train(world, 0) < 0 || csim_add_train(world, 0) < 0) {
        fprintf(stderr, "line or train was rejected\n");
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (i = 0; i < LIMIT; i += DT) {
        int s;
        if (i % SPAWN == 0) {
            s = (i / SPAWN) % STATIONS;
            if (csim_add_passenger(world, s, shapes[(s + 1) % STATIONS]) != 0) {
                fprintf(stderr, "passenger at station %d was rejected at %d ms\n", s, i);
                return 1;
            }
        }
        csim_tick(world, DT);
    }
    elapsed = seconds_since(start);
    printf(
        "sim_ms %d wall_s %.6f deliveries %d game_over %d\n",
        LIMIT,
        elapsed,
        csim_deliveries(world),
        csim_game_over(world));
    csim_free(world);
    return 0;
}
