#include "csim.h"

#include "internal.h"

#include <stdlib.h>
#include <limits.h>
#include <string.h>

static CsimGenerateFn g_generate = NULL;
static CsimShuffleFn g_shuffle = NULL;
static CsimPreviewFn g_preview = NULL;

void csim_set_demand_hooks(
    CsimGenerateFn generate, CsimShuffleFn shuffle, CsimPreviewFn preview) {
    g_generate = generate;
    g_shuffle = shuffle;
    g_preview = preview;
}

void csim_note_generate(Csim *world) {
    int day;
    if (world != NULL && world->native_rules) {
        csim_native_generate(world);
        return;
    }
    if (world == NULL || g_generate == NULL) {
        return;
    }
    day = (int)(world->time_ms / 20000);
    if (day == world->generated_day && world->station_count == world->generated_count) {
        return;
    }
    g_generate(world);
    world->generated_day = day;
    world->generated_count = world->station_count;
}

void csim_shuffle(Csim *world, int *indices, int count, int commit) {
    if (world && world->native_rules && indices && count > 1) {
        CsimRng temporary = world->rng;
        CsimRng *rng = commit ? &world->rng : world->preview_active ? &world->preview_rng : &temporary;
        csim_rng_shuffle(rng, indices, count);
        return;
    }
    if (g_shuffle == NULL || indices == NULL || count <= 1) {
        return;
    }
    g_shuffle(world, indices, count, commit);
}

void csim_preview(Csim *world, int begin) {
    if (world && world->native_rules) {
        if (begin) world->preview_rng = world->rng;
        world->preview_active = !!begin;
        return;
    }
    if (g_preview == NULL) {
        return;
    }
    g_preview(world, begin);
}

/* Reseed the game RNG (passenger rounding, offers, step draws) so a forked
   copy plays a different but equally likely future. Search uses it to average
   rollouts over futures instead of replaying the real one. */
void csim_reseed(Csim *world, unsigned long long seed) {
    if (world) csim_rng_seed_game(&world->rng, seed);
}

Csim *csim_clone(const Csim *world) {
    Csim *copy;
    if (world == NULL) {
        return NULL;
    }
    copy = malloc(sizeof(*copy));
    if (copy == NULL) {
        return NULL;
    }
    memcpy(copy, world, sizeof(*copy));
    copy->crossings = NULL;
    copy->routing = NULL;
    copy->held = NULL;
    copy->held_count = 0;
    copy->trains = NULL; copy->train_capacity = 0;
    copy->train_count = 0;
    copy->service_indices = NULL; copy->service_capacity = copy->service_count = 0; copy->service_epoch = 0;
    for (int i = 0; i < MAX_STATIONS; i++) { copy->stations[i].queue = NULL; copy->stations[i].queue_capacity = 0; }
    for (int i = 0; i < MAX_STATIONS; i++) {
        int count = world->stations[i].queue_count;
        if (!count) continue;
        if (csim_queue_reserve(copy,&copy->stations[i],count)) { csim_free(copy); return NULL; }
        memcpy(copy->stations[i].queue,world->stations[i].queue,(size_t)count*sizeof(Rider));
    }
    if (csim_trains_reserve(copy,world->train_count)) { csim_free(copy); return NULL; }
    for (int i = 0; i < world->train_count; i++) {
        copy->train_count++;
        if (csim_train_clone(copy,&copy->trains[i],&world->trains[i])) { csim_free(copy); return NULL; }
    }
    if (world->crossing_count > 0) {
        size_t bytes = (size_t)world->crossing_count*sizeof(*world->crossings);
        copy->crossings = malloc(bytes);
        if (!copy->crossings) { csim_free(copy); return NULL; }
        memcpy(copy->crossings,world->crossings,bytes);
    }
    if (csim_native_held_clone(copy,world)) { csim_free(copy); return NULL; }
    return copy;
}

int csim_seats(const Train *train) {
    int carriages = train ? train->carriages : 0;
    return carriages >= INT_MAX/CAPACITY ? INT_MAX : CAPACITY*(1+carriages);
}

static int shape_open(const Csim *world, int dest) {
    int i;
    for (i = 0; i < world->station_count; i++) {
        if (world->stations[i].shape == dest) {
            return 1;
        }
    }
    return 0;
}

void csim_spawn_due(Csim *world) {
    /* Sorted on insertion: the overwhelmingly common no-arrival tick is O(1).
       No global comparator context, no repeated sorting of future events. */
    if (!world || world->demand_count == 0 || world->demand_due[0] > world->time_ms) return;
    int consumed = 0;
    while (consumed < world->demand_count && world->demand_due[consumed] <= world->time_ms) {
        int station = world->demand_station[consumed], dest = world->demand_dest[consumed];
        consumed++;
        if (station < 0 || station >= world->station_count || !shape_open(world, dest)) continue;
        Station *slot = &world->stations[station];
        if (slot->queue_count < SPAWN_CAP) csim_enqueue(world, slot, dest);
    }
    int remaining = world->demand_count - consumed;
    memmove(world->demand_due, world->demand_due + consumed, (size_t)remaining * sizeof(*world->demand_due));
    memmove(world->demand_station, world->demand_station + consumed, (size_t)remaining * sizeof(*world->demand_station));
    memmove(world->demand_dest, world->demand_dest + consumed, (size_t)remaining * sizeof(*world->demand_dest));
    world->demand_count = remaining;
}

void csim_note_week(Csim *world, long old_steps) {
    long steps;
    if (world->week_steps <= 0 || world->game_over || world->week_pending) {
        return;
    }
    steps = world->time_ms * 60 / 1000;
    if (old_steps / world->week_steps < steps / world->week_steps) {
        world->week_pending = 1;
        if (world->native_rules) csim_native_week(world);
    }
}

int csim_queue_passenger(Csim *world, int due_ms, int station, int dest) {
    if (world == NULL || world->demand_count >= MAX_DEMAND || station < 0 ||
        station >= world->station_total || dest < 1 || due_ms < 0) {
        return -1;
    }
    int low = 0, high = world->demand_count;
    while (low < high) {
        int middle = low + (high - low) / 2;
        if (world->demand_due[middle] < due_ms ||
            (world->demand_due[middle] == due_ms && world->demand_station[middle] <= station)) low = middle + 1;
        else high = middle;
    }
    size_t count = (size_t)(world->demand_count - low);
    memmove(world->demand_due + low + 1, world->demand_due + low, count * sizeof(*world->demand_due));
    memmove(world->demand_station + low + 1, world->demand_station + low, count * sizeof(*world->demand_station));
    memmove(world->demand_dest + low + 1, world->demand_dest + low, count * sizeof(*world->demand_dest));
    world->demand_due[low] = due_ms;
    world->demand_station[low] = station;
    world->demand_dest[low] = dest;
    world->demand_count++;
    return 0;
}

void csim_set_week_steps(Csim *world, int steps) {
    if (world != NULL && steps >= 0) {
        world->week_steps = steps;
    }
}

int csim_week_pending(const Csim *world) {
    return world != NULL && world->week_pending;
}

int csim_week_index(const Csim *world) {
    long steps;
    if (world == NULL || world->week_steps <= 0) {
        return 0;
    }
    steps = world->time_ms * 60 / 1000;
    return (int)(steps / world->week_steps);
}

void csim_add_locomotive(Csim *world) {
    if (world != NULL) {
        world->locomotives++;
    }
}

void csim_add_carriage(Csim *world) {
    if (world != NULL) {
        world->carriages++;
    }
}

void csim_unlock_line(Csim *world) {
    if (world != NULL && world->unlocked_lines < world->max_lines) {
        world->unlocked_lines++;
    }
}

void csim_bank_interchange(Csim *world) {
    if (world != NULL) {
        world->interchange_inventory++;
    }
}

int csim_coast(Csim *world, int *budget_ms, int *step_index) {
    static const int pattern[3] = {17, 17, 16};
    int opened;
    if (world == NULL || budget_ms == NULL || step_index == NULL || *budget_ms < 0) {
        return -1;
    }
    if (world->native_error[0]) return -1;
    if (world->game_over) {
        return 1;
    }
    if (world->week_pending) {
        *budget_ms = 0;
        return 2;
    }
    opened = world->station_count;
    while (*budget_ms > 0 && !world->game_over && !world->week_pending) {
        int step = pattern[*step_index % 3];
        if (step > *budget_ms) {
            break;
        }
        csim_tick(world, step);
        if (world->native_error[0]) return -1;
        (*step_index)++;
        *budget_ms -= step;
        if (world->station_count != opened) {
            *budget_ms = 0;
            return world->game_over ? 1 : 3;
        }
    }
    if (world->game_over) {
        return 1;
    }
    if (world->week_pending) {
        *budget_ms = 0;
        return 2;
    }
    return 0;
}

int csim_train_count(const Csim *world) {
    return world == NULL ? 0 : world->train_count;
}

int csim_train_at(
    const Csim *world, int index, int *line, int *riders, int *leaving, int *carriages) {
    const Train *train;
    if (world == NULL || index < 0 || index >= world->train_count) {
        return -1;
    }
    train = &world->trains[index];
    if (line) {
        *line = train->line;
    }
    if (riders) {
        *riders = train->rider_count;
    }
    if (leaving) {
        *leaving = train->leaving;
    }
    if (carriages) {
        *carriages = train->carriages;
    }
    return 0;
}

int csim_station_interchange(const Csim *world, int index) {
    if (world == NULL || index < 0 || index >= world->station_count) {
        return 0;
    }
    return world->stations[index].interchange;
}

void csim_resources(
    const Csim *world, int *carriages, int *interchanges, int *pending, int *week_index) {
    if (world == NULL) {
        return;
    }
    if (carriages) {
        *carriages = world->carriages;
    }
    if (interchanges) {
        *interchanges = world->interchange_inventory;
    }
    if (pending) {
        *pending = world->week_pending;
    }
    if (week_index) {
        *week_index = csim_week_index(world);
    }
}

int csim_queue_count(const Csim *world, int station, int dest) {
    const Station *slot;
    int i;
    int count = 0;
    if (world == NULL || station < 0 || station >= world->station_count) {
        return 0;
    }
    slot = &world->stations[station];
    for (i = 0; i < slot->queue_count; i++) {
        if (dest == 0 || slot->queue[i].dest == dest) {
            count++;
        }
    }
    return count;
}
