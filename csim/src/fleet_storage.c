/* Amortized native fleet/rider buffers; moves transfer ownership, forks copy it. */
#include "csim.h"
#include "internal.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *grow(Csim *w, void *buffer, int *capacity, int needed, size_t size, const char *name) {
    int next = *capacity ? *capacity : 8;
    while (next < needed && next <= INT_MAX/2) next *= 2;
    if (next < needed) next = needed;
    if (needed < 0 || (size_t)next > SIZE_MAX/size) {
        snprintf(w->native_error,sizeof(w->native_error),
            "%s cannot represent %d slots; reset this world before growing it",name,needed);
        return NULL;
    }
    void *result = realloc(buffer,(size_t)next*size);
    if (!result) {
        snprintf(w->native_error,sizeof(w->native_error),
            "cannot allocate %s for %d slots; free memory and reset this world",name,needed);
        return NULL;
    }
    memset((char *)result+(size_t)*capacity*size,0,(size_t)(next-*capacity)*size);
    *capacity = next;
    return result;
}

int csim_trains_reserve(Csim *w, int needed) {
    if (needed >= 0 && needed <= w->train_capacity) return 0;
    Train *grown = grow(w,w->trains,&w->train_capacity,needed,sizeof(Train),"train buffer");
    if (!grown) return -1;
    w->trains = grown; return 0;
}

int csim_train_reserve(Csim *w, Train *train, int needed) {
    if (needed >= 0 && needed <= train->rider_capacity) return 0;
    Rider *grown = grow(w,train->riders,&train->rider_capacity,needed,sizeof(Rider),"train rider buffer");
    if (!grown) return -1;
    train->riders = grown; return 0;
}

int csim_train_clone(Csim *w, Train *copy, const Train *source) {
    *copy = *source; copy->riders = NULL; copy->rider_capacity = 0;
    if (source->rider_count) {
        if (csim_train_reserve(w,copy,source->rider_count)) return -1;
        memcpy(copy->riders,source->riders,(size_t)source->rider_count*sizeof(Rider));
    }
    return 0;
}

void csim_native_serve_all(Csim *w, int dt_ms) {
    if (w->service_count != w->train_count || w->service_epoch != w->routing_epoch) {
        if (w->train_count > w->service_capacity) {
            int *indices = realloc(w->service_indices,(size_t)w->train_count*sizeof(int));
            if (!indices) {
                snprintf(w->native_error,sizeof(w->native_error),"cannot allocate service order for %d trains; free memory and reset this world",w->train_count);
                return;
            }
            w->service_indices = indices; w->service_capacity = w->train_count;
        }
        for (int i = 0; i < w->train_count; i++) {
            int at = i;
            while (at > 0 && w->trains[w->service_indices[at-1]].service_order > w->trains[i].service_order) {
                w->service_indices[at] = w->service_indices[at-1]; at--;
            }
            w->service_indices[at] = i;
        }
        w->service_count = w->train_count; w->service_epoch = w->routing_epoch;
    }
    for (int i = 0; i < w->train_count; i++) csim_serve_train(w,&w->trains[w->service_indices[i]],dt_ms);
}
