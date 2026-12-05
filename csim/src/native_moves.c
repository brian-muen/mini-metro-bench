/* Point drops and deferred asset moves from drop_points.py/carriage_moves.py,
   collaborator 2178707. References use stable IDs, never mutable array offsets. */
#include "csim_native.h"
#include "internal.h"
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static int reject(char *reason, int n, const char *format, ...) {
    va_list args; va_start(args,format);
    if (reason && n > 0) vsnprintf(reason,(size_t)n,format,args);
    va_end(args); return 0;
}
static int line_id(const Csim *w, uint64_t id) {
    for (int i = 0; i < w->line_count; i++) if (w->lines[i].id == id) return i;
    return -1;
}
static int train_id(const Csim *w, uint64_t id) {
    for (int i = 0; i < w->train_count; i++) if (w->trains[i].id == id) return i;
    return -1;
}
static int local_train(const Csim *w, int line, int index) {
    for (int i = 0; i < w->train_count; i++) if (w->trains[i].line == line && index-- == 0) return i;
    return -1;
}
static int busy(const Train *t) { return t->relocation_line || t->carriage_target || t->leaving; }
static int receiving(const Csim *w, uint64_t train) {
    for (int i = 0; i < w->train_count; i++) if (w->trains[i].carriage_target == train) return 1;
    return 0;
}
static int hops(const Line *line) { return line->station_count-1+line->loop; }
static double offset(const Line *line, const Train *train) {
    double value = train->along;
    for (int i = 0; i < train->seg; i++) value += line->segs[i].length;
    return value;
}
static int nearest(const Csim *w, int line, int hop, double at, uint64_t exclude) {
    const Line *path = &w->lines[line];
    double point = path->arc[hop]+at*path->segs[2*hop].length, gap = INFINITY;
    int best = -1;
    for (int i = 0; i < w->train_count; i++) {
        const Train *train = &w->trains[i];
        if (train->line != line || train->id == exclude || busy(train)) continue;
        double distance = fabs(point-offset(path,train));
        if (path->loop) distance = fmin(distance,path->length-distance);
        if (distance < gap) { best = i; gap = distance; }
    }
    return best;
}
static void place(Train *train, const Line *line, int index, int hop, double at) {
    train->line = index; train->seg = 2*hop; train->along = at*line->segs[2*hop].length;
    train->forward = at >= 0.5; train->at = -1; train->speed = 0;
    train->serving = 0; train->progress_ms = 0; train->pace_id = 0;
    train->leaving = 0; train->relocation_line = 0;
}
int csim_native_fleet_arrivals(const Csim *w, uint64_t line) {
    int count = 0;
    for (int i = 0; i < w->train_count; i++) count += w->trains[i].relocation_line == line;
    return count;
}

int csim_native_fleet_act(Csim *w, int kind, int source, int local, int target,
                         int hop, double at, int has_drop, char *reason, int n) {
    if (!w || w->native_rules < 9) return reject(reason,n,"point asset actions need a native mm-current-9-or-later world; reset with native rules");
    if (w->game_over) return reject(reason,n,"the game is over; reset before moving assets");
    if (w->native_error[0]) return reject(reason,n,"native world failed: %s; reset before moving assets",w->native_error);
    if (source < 0 || source >= w->line_count) return reject(reason,n,"path_index %d is outside 0..%d; choose a completed line",source,w->line_count-1);
    int toolbar = kind == CSIM_ASSIGN || kind == CSIM_ATTACH;
    if (!toolbar && kind != CSIM_MOVE_TRAIN && kind != CSIM_MOVE_CARRIAGE)
        return reject(reason,n,"asset action kind %d must be assign, attach, move_locomotive or move_carriage",kind);
    if (toolbar) target = source;
    if (target < 0 || target >= w->line_count) return reject(reason,n,"to_path_index %d is outside 0..%d; choose a completed target line",target,w->line_count-1);
    if (!toolbar && !has_drop) return reject(reason,n,"move action needs to_hop_index and at; choose a point on the target line");
    if (has_drop && (hop < 0 || hop >= hops(&w->lines[target]) || !isfinite(at) || at < 0 || at > 1))
        return reject(reason,n,"drop hop %d at %.17g is invalid for line %d; use hop 0..%d and a finite at from 0 to 1",hop,at,target,hops(&w->lines[target])-1);
    if (kind == CSIM_ASSIGN) {
        if (csim_spare_locomotives(w) <= 0) return reject(reason,n,"line %d needs a spare locomotive; all are assigned or finishing removed lines",source);
        int count = csim_trains_on(w,source)+csim_native_fleet_arrivals(w,w->lines[source].id);
        if (w->per_line > 0 && count >= w->per_line) return reject(reason,n,"line %d already has %d assigned or arriving trains; use another line or move one away",source,count);
        int added = csim_add_train(w,source);
        if (added < 0) return reject(reason,n,"cannot assign a locomotive to line %d: %s; free memory and retry",source,w->native_error);
        if (has_drop) place(&w->trains[added],&w->lines[source],source,hop,at);
    } else if (kind == CSIM_ATTACH) {
        if (w->carriages <= 0) return reject(reason,n,"line %d needs a spare carriage; none is available",source);
        int best = has_drop ? nearest(w,source,hop,at,0) : -1;
        if (!has_drop) for (int i = 0; i < w->train_count; i++) {
            const Train *t = &w->trains[i];
            if (t->line != source || t->leaving) continue;
            if (best < 0 || t->carriages < w->trains[best].carriages ||
                (t->carriages == w->trains[best].carriages && csim_seats(t)-t->rider_count < csim_seats(&w->trains[best])-w->trains[best].rider_count)) best = i;
        }
        if (best < 0) return reject(reason,n,"line %d has no eligible train to take the carriage; wait for a move to finish or assign a train",source);
        if (w->trains[best].carriages == INT_MAX) return reject(reason,n,"train on line %d cannot represent another carriage; choose another train",source);
        w->trains[best].carriages++; w->carriages--;
    } else {
        int index = local < 0 ? -1 : local_train(w,source,local);
        if (index < 0) return reject(reason,n,"train_index %d is not on line %d; choose one of its %d trains",local,source,csim_trains_on(w,source));
        Train *train = &w->trains[index];
        if (busy(train)) return reject(reason,n,"train %d on line %d is already moving an asset or leaving; wait for that operation",local,source);
        if (receiving(w,train->id)) return reject(reason,n,"train %d on line %d is receiving a carriage; wait for it to arrive",local,source);
        if (kind == CSIM_MOVE_TRAIN) {
            int current = train->seg/2+(train->seg%2 && !train->forward);
            current %= hops(&w->lines[source]);
            int next = current+(train->forward ? 1 : -1);
            if (w->lines[source].loop) next = (next+hops(&w->lines[source]))%hops(&w->lines[source]);
            if (source == target && train->forward == (at >= 0.5) && (hop == current || hop == next))
                return reject(reason,n,"train %d on line %d already travels that way on this or its next hop; choose a different drop",local,source);
            int count = csim_trains_on(w,target)+csim_native_fleet_arrivals(w,w->lines[target].id);
            if (source != target && w->per_line > 0 && count >= w->per_line)
                return reject(reason,n,"target line %d already has %d assigned or arriving trains; choose another line",target,count);
            train->relocation_line = w->lines[target].id; train->relocation_hop = hop; train->relocation_at = at; train->leaving = 1;
        } else {
            if (train->carriages <= 0) return reject(reason,n,"train %d on line %d has no carriage to move; attach one first",local,source);
            int receiver = nearest(w,target,hop,at,train->id);
            if (receiver < 0) return reject(reason,n,"target line %d has no other free train for this carriage; wait for its asset moves to finish",target);
            if (w->trains[receiver].carriages == INT_MAX) return reject(reason,n,"target train on line %d cannot represent another carriage; choose another train",target);
            train->carriage_target = w->trains[receiver].id;
        }
    }
    if (reason && n > 0) snprintf(reason,(size_t)n,"asset action accepted");
    return 1;
}

void csim_native_settle_trains(Csim *w) {
    for (int line = 0; line < w->line_count; line++) for (int i = 0; i < w->train_count;) {
        Train *train = &w->trains[i];
        if (train->line != line || !train->relocation_line) { i++; continue; }
        int target = line_id(w,train->relocation_line);
        if (!train->leaving || target < 0 || train->relocation_hop >= hops(&w->lines[target])) {
            train->relocation_line = 0; train->leaving = 0; w->routing_epoch++; i++; continue;
        }
        if (train->at < 0) { i++; continue; }
        if (csim_native_alight(w,train,w->lines[line].stations[train->at])) return;
        Train moved = *train;
        place(&moved,&w->lines[target],target,moved.relocation_hop,moved.relocation_at);
        memmove(train,train+1,(size_t)(w->train_count-i-1)*sizeof(*train));
        w->trains[w->train_count-1] = moved; w->routing_epoch++;
    }
}

int csim_native_release_held(Csim *w, Train *train) {
    if (!train->relocation_line) return 0;
    int target = line_id(w,train->relocation_line);
    if (target < 0 || train->relocation_hop >= hops(&w->lines[target])) return 0;
    if (w->train_count == INT_MAX || csim_trains_reserve(w,w->train_count+1)) return -1;
    Train moved = *train;
    place(&moved,&w->lines[target],target,moved.relocation_hop,moved.relocation_at);
    moved.service_order = w->next_train_order++;
    w->trains[w->train_count++] = moved; w->routing_epoch++;
    return 1;
}

void csim_native_settle_carriages(Csim *w) {
    for (int line = 0; line < w->line_count; line++) for (int i = 0; i < w->train_count; i++) {
        Train *train = &w->trains[i];
        if (train->line != line || !train->carriage_target) continue;
        int to = train_id(w,train->carriage_target);
        if (to < 0 || train->carriages <= 0) { train->carriage_target = 0; continue; }
        if (train->at < 0) continue;
        Station *slot = &w->stations[w->lines[line].stations[train->at]];
        int capacity = csim_seats(train)-CAPACITY, waiting = 0;
        for (int r = capacity; r < train->rider_count; r++) waiting += train->riders[r].dest != slot->shape;
        if (waiting > INT_MAX-slot->queue_count || csim_queue_reserve(w,slot,slot->queue_count+waiting)) return;
        while (train->rider_count > capacity) {
            Rider rider = train->riders[--train->rider_count];
            if (rider.dest == slot->shape) w->deliveries++;
            else { rider.via_n = rider.via_i = 0; slot->queue[slot->queue_count++] = rider; }
        }
        train->carriages--; w->trains[to].carriages++; train->carriage_target = 0;
    }
}
