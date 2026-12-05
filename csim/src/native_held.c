/* held_trains.py at collaborator 2178707: removed routes retain moving trains
   until their next station. Sparse allocations exist only during that journey. */
#include "csim.h"
#include "internal.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct HeldRoute {
    HeldRoute *next;
    Line line;
    int count;
    Train trains[];
};

static void say(char *reason, int n, const char *text) {
    if (reason && n > 0) snprintf(reason,(size_t)n,"%s",text);
}

int csim_native_alight(Csim *w, Train *train, int station) {
    Station *slot = &w->stations[station];
    int waiting = 0;
    for (int r = 0; r < train->rider_count; r++) waiting += train->riders[r].dest != slot->shape;
    if (waiting > INT_MAX-slot->queue_count) {
        snprintf(w->native_error,sizeof(w->native_error),
            "station %d has %d passengers and cannot represent %d more; reset this world before unloading",station,slot->queue_count,waiting);
        return -1;
    }
    if (csim_queue_reserve(w,slot,slot->queue_count+waiting)) return -1;
    for (int r = 0; r < train->rider_count; r++) {
        Rider rider = train->riders[r];
        if (rider.dest == slot->shape) w->deliveries++;
        else {
            rider.via_n = 0; rider.via_i = 0;
            slot->queue[slot->queue_count++] = rider;
        }
    }
    train->rider_count = 0;
    return 0;
}

int csim_native_remove(Csim *w, int index, char *reason, int reason_n) {
    if (!w || index < 0 || index >= w->line_count) {
        say(reason,reason_n,"remove_path needs an existing line index; choose an active line"); return 0;
    }
    int moving = 0, needed[MAX_STATIONS] = {0};
    const Line *line = &w->lines[index];
    for (int i = 0; i < w->train_count; i++) {
        const Train *train = &w->trains[i];
        if (train->line != index) continue;
        if (train->at < 0) { moving++; continue; }
        int station = line->stations[train->at];
        for (int r = 0; r < train->rider_count; r++) needed[station] += train->riders[r].dest != w->stations[station].shape;
    }
    HeldRoute *held = moving ? malloc(sizeof(*held)+(size_t)moving*sizeof(Train)) : NULL;
    if (moving && !held) {
        char message[192];
        snprintf(message,sizeof(message),
            "cannot retain %d moving trains from line %d; free memory before removing this line",moving,index);
        say(reason,reason_n,message); return 0;
    }
    char previous_error[sizeof(w->native_error)];
    memcpy(previous_error,w->native_error,sizeof(previous_error));
    for (int s = 0; s < w->station_count; s++) {
        if (needed[s] > INT_MAX-w->stations[s].queue_count) {
            char message[192];
            snprintf(message,sizeof(message),"station %d cannot take %d unloading passengers in addition to %d waiting; resolve its queue before removing line %d",s,needed[s],w->stations[s].queue_count,index);
            free(held); say(reason,reason_n,message); return 0;
        }
        if (csim_queue_reserve(w,&w->stations[s],w->stations[s].queue_count+needed[s])) {
            free(held); say(reason,reason_n,w->native_error);
            memcpy(w->native_error,previous_error,sizeof(previous_error)); return 0;
        }
    }
    if (held) { held->next = NULL; held->line = *line; held->count = 0; }
    for (int i = 0; i < w->train_count;) {
        Train *train = &w->trains[i];
        if (train->line != index) { if (train->line > index) train->line--; i++; continue; }
        if (train->at < 0) {
            held->trains[held->count] = *train;
            held->trains[held->count++].leaving = 0;
            w->held_count++;
        } else {
            csim_native_alight(w,train,line->stations[train->at]);
            w->carriages += train->carriages;
            free(train->riders);
        }
        memmove(train,train+1,(size_t)(w->train_count-i-1)*sizeof(*train)); w->train_count--;
    }
    if (held) {
        HeldRoute **tail = &w->held;
        while (*tail) tail = &(*tail)->next;
        *tail = held;
    }
    memmove(&w->lines[index],&w->lines[index+1],(size_t)(w->line_count-index-1)*sizeof(Line));
    w->line_count--; w->crossings_dirty = 1; w->routing_epoch++;
    w->tunnels_used = 0;
    for (int i = 0; i < w->line_count; i++) w->tunnels_used += w->lines[i].tunnels;
    csim_replan_waiting(w);
    say(reason,reason_n,"remove_path"); return 1;
}

void csim_native_held_tick(Csim *w, int dt_ms) {
    HeldRoute **cursor = &w->held;
    while (*cursor) {
        HeldRoute *held = *cursor;
        for (int i = 0; i < held->count;) {
            Train *train = &held->trains[i];
            if (train->at < 0) csim_move_held(w,train,&held->line,dt_ms);
            if (train->at < 0) { i++; continue; }
            if (csim_native_alight(w,train,held->line.stations[train->at])) return;
            int released = csim_native_release_held(w,train);
            if (released < 0) return;
            if (!released) { w->carriages += train->carriages; free(train->riders); }
            w->held_count--;
            memmove(train,train+1,(size_t)(held->count-i-1)*sizeof(*train)); held->count--;
        }
        if (!held->count) { *cursor = held->next; free(held); }
        else cursor = &held->next;
    }
}

void csim_native_held_free(Csim *w) {
    while (w->held) {
        HeldRoute *next = w->held->next;
        for (int i = 0; i < w->held->count; i++) free(w->held->trains[i].riders);
        free(w->held); w->held = next;
    }
    w->held_count = 0;
}

int csim_native_held_clone(Csim *copy, const Csim *source) {
    HeldRoute **tail = &copy->held;
    for (const HeldRoute *held = source->held; held; held = held->next) {
        size_t bytes = sizeof(*held)+(size_t)held->count*sizeof(Train);
        HeldRoute *node = malloc(bytes);
        if (!node) return -1;
        memcpy(node,held,bytes); node->next = NULL;
        for (int i = 0; i < node->count; i++) { node->trains[i].riders = NULL; node->trains[i].rider_capacity = 0; }
        *tail = node; tail = &node->next; copy->held_count += node->count;
        for (int i = 0; i < node->count; i++) if (csim_train_clone(copy,&node->trains[i],&held->trains[i])) return -1;
    }
    return 0;
}
