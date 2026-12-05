/* Empty stations allocate nothing. Normal queues amortize growth; transfers and
   forced unloads may exceed the spawning limit without discarding passengers. */
#include "csim.h"
#include "internal.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

int csim_queue_reserve(Csim *world, Station *station, int needed) {
    if (needed >= 0 && needed <= station->queue_capacity) return 0;
    int capacity = station->queue_capacity ? station->queue_capacity : 8;
    while (capacity < needed && capacity <= INT_MAX/2) capacity *= 2;
    if (capacity < needed) capacity = needed;
    if (needed < 0 || (size_t)capacity > SIZE_MAX/sizeof(*station->queue)) {
        snprintf(world->native_error,sizeof(world->native_error),
            "station queue cannot represent %d passenger slots; reset the world before adding more passengers",needed);
        return -1;
    }
    Rider *grown = realloc(station->queue,(size_t)capacity*sizeof(*grown));
    if (!grown) {
        snprintf(world->native_error,sizeof(world->native_error),
            "cannot allocate station queue for %d passengers; free memory and reset this world",needed);
        return -1;
    }
    station->queue = grown; station->queue_capacity = capacity;
    return 0;
}

int csim_spare_locomotives(const Csim *world) {
    int spare = world->locomotives-world->train_count-world->held_count;
    return spare > 0 ? spare : 0;
}
