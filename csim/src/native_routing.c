/* time_routing.py at collaborator 2178707. Per-world timetable and bounded
   indexed Dijkstra heap: no Python objects or allocation per passenger query. */
#include "csim.h"
#include "internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <stddef.h>

typedef struct {
    int train, start, end, index, next;
    double depart, arrive;
} Connection;
typedef struct {
    int line, seg, at, forward, leaving;
    double along;
} Pose;
typedef struct {
    double time;
    int hops, first;
    uint64_t serial;
    /* Where the first train is left so far, and whether this state is still
       aboard it (time_routing._search's alight/aboard). */
    int alight, aboard;
} Search;

struct NativeRouting {
    Connection *connections;
    int count, head[MAX_STATIONS], tail[MAX_STATIONS];
    int *chain, *chain_count;
    double *lap;
    Pose *poses;
    int connection_capacity, train_capacity;
    int train_count, line_count;
    long time_ms;
    uint64_t epoch;
    Search *search;
    int *heap, *position, heap_count;
    unsigned char *settled;
    max_align_t alignment;
    unsigned char memory[];
};

static double first_seconds(double distance, double speed) {
    if (distance <= 0) return 0;
    if (speed >= CSIM_MAX_SPEED) return distance/fmax(speed,1e-12)/1000;
    double ramp = (CSIM_MAX_SPEED*CSIM_MAX_SPEED-speed*speed)/(2*CSIM_ACCEL);
    double ms = distance <= ramp ? (sqrt(speed*speed+2*CSIM_ACCEL*distance)-speed)/CSIM_ACCEL
        : (CSIM_MAX_SPEED-speed)/CSIM_ACCEL+(distance-ramp)/CSIM_MAX_SPEED;
    return ms/1000;
}

static Pose pose(const Train *train) {
    return (Pose){train->line,train->seg,train->at,train->forward,train->leaving,train->along};
}

static int stale(const Csim *w, const NativeRouting *t) {
    if (t->time_ms != w->time_ms || t->epoch != w->routing_epoch ||
        t->train_count != w->train_count || t->line_count != w->line_count) return 1;
    for (int i = 0; i < w->train_count; i++) {
        Pose a = pose(&w->trains[i]), b = t->poses[i];
        if (a.line != b.line || a.seg != b.seg || a.at != b.at || a.forward != b.forward ||
            a.leaving != b.leaving || a.along != b.along) return 1;
    }
    return 0;
}

static void build(Csim *w, NativeRouting *t) {
    t->count = 0;
    for (int i = 0; i < MAX_STATIONS; i++) t->head[i] = t->tail[i] = -1;
    for (int i = 0; i < w->train_count; i++) { t->chain[i] = -1; t->chain_count[i] = 0; }
    /* Reference tie order is line order, then assignment order within the line. */
    for (int l = 0; l < w->line_count; l++) {
        const Line *line = &w->lines[l];
        int count = line->station_count, loop = line->loop && count >= 3;
        if (count < 2) continue;
        for (int i = 0; i < w->train_count; i++) {
            const Train *train = &w->trains[i];
            if (train->line != l || train->leaving || train->seg < 0 || train->seg >= line->seg_count) continue;
            const Seg *segment = &line->segs[train->seg];
            int here;
            double remaining = 0;
            if (train->at >= 0) here = train->at;
            else if (segment->start_at >= 0) {
                here = train->forward ? segment->end_at : segment->start_at;
                remaining = train->forward ? segment->length-train->along : train->along;
            } else here = (train->seg/2+1)%count;
            int heading = train->forward;
            double time = first_seconds(remaining,train->speed), start = time;
            int steps = loop ? count : 2*(count-1);
            t->chain[i] = t->count; t->chain_count[i] = steps;
            for (int k = 0; k < steps; k++) {
                int next;
                if (loop) next = (here+(heading ? 1 : count-1))%count;
                else {
                    if (heading && here == count-1) heading = 0;
                    else if (!heading && here == 0) heading = 1;
                    next = here+(heading ? 1 : -1);
                }
                int hop = loop && ((here == 0 && next == count-1) || (next == 0 && here == count-1))
                    ? count-1 : (here < next ? here : next);
                double ride = line->segs[2*hop].length/(CSIM_MAX_SPEED*1000);
                int at = t->count++;
                Connection *c = &t->connections[at];
                *c = (Connection){i,line->stations[here],line->stations[next],k,-1,time,time+ride};
                if (t->tail[c->start] >= 0) t->connections[t->tail[c->start]].next = at;
                else t->head[c->start] = at;
                t->tail[c->start] = at;
                time = c->arrive+3.5; here = next;
            }
            t->lap[i] = time-start;
        }
    }
    for (int i = 0; i < w->train_count; i++) t->poses[i] = pose(&w->trains[i]);
    t->time_ms = w->time_ms; t->epoch = w->routing_epoch;
    t->train_count = w->train_count; t->line_count = w->line_count;
}

static NativeRouting *allocate(int trains, int connections) {
    uint64_t states = (uint64_t)connections+1;
    uint64_t bytes = sizeof(NativeRouting)+10*_Alignof(max_align_t)
        +(uint64_t)connections*sizeof(Connection)
        +(uint64_t)trains*(sizeof(Pose)+2*sizeof(int)+sizeof(double))
        +states*(sizeof(Search)+2*sizeof(int)+sizeof(unsigned char));
    if (bytes > SIZE_MAX) return NULL;
    NativeRouting *t = malloc((size_t)bytes);
    if (!t) return NULL;
    unsigned char *cursor = t->memory;
#define TAKE(field, type, n) do { \
    uintptr_t at = ((uintptr_t)cursor+_Alignof(type)-1)/_Alignof(type)*_Alignof(type); \
    t->field = (type *)at; cursor = (unsigned char *)(t->field+(n)); \
} while (0)
    TAKE(connections,Connection,connections);
    TAKE(chain,int,trains); TAKE(chain_count,int,trains);
    TAKE(lap,double,trains); TAKE(poses,Pose,trains);
    TAKE(search,Search,states); TAKE(heap,int,states); TAKE(position,int,states);
    TAKE(settled,unsigned char,states);
#undef TAKE
    t->connection_capacity = connections; t->train_capacity = trains;
    return t;
}

static NativeRouting *table(Csim *w) {
    if (w->routing && !stale(w,w->routing)) return w->routing;
    uint64_t needed = 0;
    for (int i = 0; i < w->train_count; i++) {
        const Train *train = &w->trains[i];
        if (train->line < 0 || train->line >= w->line_count) continue;
        const Line *line = &w->lines[train->line];
        if (line->station_count >= 2) needed += line->loop && line->station_count >= 3
            ? line->station_count : 2*(line->station_count-1);
    }
    if (!w->routing || needed > (uint64_t)w->routing->connection_capacity ||
        w->train_count > w->routing->train_capacity) {
        if (needed > INT_MAX-1) goto failure;
        NativeRouting *grown = allocate(w->train_count,(int)needed);
        if (!grown) goto failure;
        free(w->routing); w->routing = grown;
    }
    build(w,w->routing);
    return w->routing;
failure:
    snprintf(w->native_error,sizeof(w->native_error),
        "cannot allocate timetable for %d trains and %llu connections; free memory and reset this world",
        w->train_count,(unsigned long long)needed);
    return NULL;
}

static int less(Search a, Search b) {
    if (a.time != b.time) return a.time < b.time;
    if (a.hops != b.hops) return a.hops < b.hops;
    return a.serial < b.serial;
}

static void swap(NativeRouting *t, int a, int b) {
    int value = t->heap[a]; t->heap[a] = t->heap[b]; t->heap[b] = value;
    t->position[t->heap[a]] = a; t->position[t->heap[b]] = b;
}

static void offer(NativeRouting *t, int state, Search value) {
    if (t->settled[state]) return;
    int at = t->position[state];
    if (at >= 0 && !less(value,t->search[state])) return;
    t->search[state] = value;
    if (at < 0) { at = t->heap_count++; t->heap[at] = state; t->position[state] = at; }
    while (at > 0) {
        int parent = (at-1)/2;
        if (!less(t->search[state],t->search[t->heap[parent]])) break;
        swap(t,at,parent); at = parent;
    }
}

static int pop(NativeRouting *t) {
    int state = t->heap[0];
    t->position[state] = -1; t->heap_count--;
    if (t->heap_count) {
        t->heap[0] = t->heap[t->heap_count]; t->position[t->heap[0]] = 0;
        int at = 0;
        while (2*at+1 < t->heap_count) {
            int child = 2*at+1;
            if (child+1 < t->heap_count && less(t->search[t->heap[child+1]],t->search[t->heap[child]])) child++;
            if (!less(t->search[t->heap[child]],t->search[t->heap[at]])) break;
            swap(t,at,child); at = child;
        }
    }
    return state;
}

static double boarding(const Csim *w, const NativeRouting *t, const Connection *c,
                        double time, int riding) {
    const Train *train = &w->trains[c->train];
    int free = csim_seats(train)-train->rider_count;
    int shape = w->stations[c->start].shape;
    for (int i = 0; i < train->rider_count; i++) free += train->riders[i].dest == shape;
    double depart = c->depart, lap = t->lap[c->train];
    int stops = c->index, lap_stops = t->chain_count[c->train];
    if (riding != c->train && free < 1) { depart += lap; stops += lap_stops; }
    while (depart < time+0.2*(stops < 10 ? stops : 10)) {
        if (!isfinite(lap) || lap <= 0) return INFINITY;
        depart += lap; stops += lap_stops;
    }
    return depart+(c->arrive-c->depart);
}

static int search_first_leg(Csim *w, int station, int shape, int riding,
                            int *next_station, int *alight) {
    if (next_station) *next_station = -1;
    if (alight) *alight = -1;
    if (!w || station < 0 || station >= w->station_count || shape < 1 || shape > 8 ||
        riding < -1 || riding >= w->train_count) return -1;
    NativeRouting *t = table(w);
    if (!t) return -1;
    for (int i = 0; i <= t->count; i++) { t->position[i] = -1; t->settled[i] = 0; }
    t->heap_count = 0;
    offer(t,t->count,(Search){0,0,-1,0,-1,1});
    uint64_t serial = 0;
    while (t->heap_count) {
        int state = pop(t), came = state < t->count ? state : -1;
        Search current = t->search[state];
        int here = came < 0 ? station : t->connections[came].end;
        if (current.hops && w->stations[here].shape == shape) {
            Connection *first = &t->connections[current.first];
            if (next_station) *next_station = first->end;
            if (alight) *alight = current.alight;
            return first->train;
        }
        t->settled[state] = 1;
        int on = came < 0 ? riding : t->connections[came].train;
        for (int at = t->head[here]; at >= 0; at = t->connections[at].next) {
            const Connection *c = &t->connections[at];
            int continues = came < 0 ? on >= 0 && at == t->chain[on]
                : at == came+1 && c->index == t->connections[came].index+1;
            double cost;
            if (on == c->train && continues) {
                double since = came < 0 ? c->depart : t->connections[came].arrive;
                cost = current.time+(c->arrive-since);
            } else {
                cost = boarding(w,t,c,current.time,riding);
                if (on >= 0) cost += 5;
            }
            if (!isfinite(cost)) continue;
            serial++;
            int stays = on == c->train && continues;
            int on_first = current.first < 0 || (current.aboard && stays);
            offer(t,at,(Search){cost,current.hops+1,current.first < 0 ? at : current.first,serial,
                                on_first ? c->end : current.alight,on_first});
        }
    }
    return -1;
}

int csim_native_first_leg(Csim *w, int station, int shape, int riding, int *next_station) {
    return search_first_leg(w,station,shape,riding,next_station,NULL);
}

/* The queue index of the first waiting rider whose fastest route starts with
   this train to its next station, or -1. ``alight`` (optional) gets where that
   route leaves the train: time_routing.ride_plan's plan, from the same search. */
int csim_native_boarder_plan(Csim *w, const Train *train, int station, int *alight) {
    if (alight) *alight = -1;
    if (train->leaving || train->rider_count >= csim_seats(train)) return -1;
    NativeRouting *t = table(w);
    int mine = (int)(train-w->trains);
    if (!t || t->chain[mine] < 0) return -1;
    Connection *first = &t->connections[t->chain[mine]];
    if (first->start != station) return -1;
    int onward = first->end, chosen[9], next[9], leave[9];
    for (int i = 0; i < 9; i++) chosen[i] = -2;
    Station *slot = &w->stations[station];
    for (int i = 0; i < slot->queue_count; i++) {
        int shape = slot->queue[i].dest;
        if (shape < 1 || shape > 8) continue;
        if (chosen[shape] == -2)
            chosen[shape] = search_first_leg(w,station,shape,-1,&next[shape],&leave[shape]);
        if (chosen[shape] == mine && next[shape] == onward) {
            if (alight) *alight = leave[shape];
            return i;
        }
    }
    return -1;
}

int csim_native_boarder(Csim *w, const Train *train, int station) {
    return csim_native_boarder_plan(w,train,station,NULL);
}

int csim_native_leaves(Csim *w, const Train *train, int station, const Rider *rider) {
    NativeRouting *t = table(w);
    int mine = (int)(train-w->trains);
    if (!t || t->chain[mine] < 0) return 0;
    Connection *first = &t->connections[t->chain[mine]];
    if (first->start != station) return 0;
    int onward = first->end, next;
    int chosen = csim_native_first_leg(w,station,rider->dest,mine,&next);
    return chosen >= 0 && (chosen != mine || next != onward);
}
