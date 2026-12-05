/* A backward train on a C loop line goes all the way round, past the seam. */
#include "csim.h"
#include "internal.h"
#include <stdio.h>

int main(void) {
    Csim *w = csim_new();
    if (!w) {
        fprintf(stderr, "csim_new returned NULL; the C world could not be allocated\n");
        return 1;
    }
    csim_add_station(w, 0, 0, 1);
    csim_add_station(w, 200, 0, 2);
    csim_add_station(w, 200, 200, 3);
    csim_add_station(w, 0, 200, 1);
    int route[] = {0, 1, 2, 3};
    if (csim_place_line(w, -1, route, 4, 1) != 0 || csim_add_train(w, 0) != 0) {
        fprintf(stderr, "could not place the looped line 0-1-2-3 with one train\n");
        return 1;
    }
    Train *train = &w->trains[0];
    int count = w->lines[0].seg_count;
    train->forward = 0;
    int seen[64] = {0};
    for (int tick = 0; tick < 3000; tick++) {
        csim_tick(w, 16);
        if (train->seg >= 0 && train->seg < 64) seen[train->seg] = 1;
    }
    for (int seg = 0; seg < count && seg < 64; seg++) {
        if (!seen[seg]) {
            fprintf(
                stderr,
                "a backward train on a %d-segment loop never reached segment %d in 48 s "
                "(ended on segment %d, forward=%d); it is stuck at the loop's seam\n",
                count, seg, train->seg, train->forward);
            return 1;
        }
    }
    csim_free(w);
    return 0;
}
