#include "csim.h"
#include "internal.h"

#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

int csim_enqueue(Csim *world, Station *slot, int dest) {
    Rider *rider;
    if (world == NULL || slot == NULL || slot->queue_count == INT_MAX) {
        return -1;
    }
    if (world->next_rider_id == UINT64_MAX) {
        snprintf(world->native_error, sizeof(world->native_error),
            "passenger identifier limit reached at destination shape %d; reset this world before adding passengers", dest);
        return -1;
    }
    if (csim_queue_reserve(world,slot,slot->queue_count+1)) return -1;
    rider = &slot->queue[slot->queue_count++];
    memset(rider, 0, sizeof(*rider));
    rider->dest = dest;
    rider->id = world->next_rider_id++;
    return 0;
}

int csim_build_segments(Line *line) {
    int hops;
    int i;
    int n = 0;
    if (line == NULL || line->station_count < 2) {
        return -1;
    }
    hops = line->loop ? line->station_count : line->station_count - 1;
    for (i = 0; i < hops; i++) {
        int from = i % line->station_count;
        int to = (i + 1) % line->station_count;
        double start = line->arc[from];
        double end = (line->loop && i + 1 == line->station_count) ? line->length
                                                                   : line->arc[to];
        Seg *seg;
        if (n >= MAX_SEGS) {
            return -1;
        }
        seg = &line->segs[n++];
        seg->length = end - start;
        if (seg->length < 0.0) {
            seg->length = 0.0;
        }
        seg->start_at = from;
        seg->end_at = to;
        if (line->loop || i + 1 < hops) {
            if (n >= MAX_SEGS) {
                return -1;
            }
            seg = &line->segs[n++];
            seg->length = 0.0;
            seg->start_at = -1;
            seg->end_at = -1;
        }
    }
    line->seg_count = n;
    return n > 0 ? 0 : -1;
}

static int station_room(const Station *station) {
    /* London stations do not refuse an alighting passenger. The 12 and 36
       figures cap spawning and overcrowding, not a transfer. */
    return station->queue_count < INT_MAX;
}

static int has_destination(const Train *train, int shape) {
    int i;
    for (i = 0; i < train->rider_count; i++) {
        if (train->riders[i].dest == shape) {
            return 1;
        }
    }
    return 0;
}

static int transfers(const Csim *world, const Train *train, int station, const Rider *rider) {
    if (world->native_rules >= 12) return csim_native_leaves((Csim *)world,train,station,rider);
    return rider->via_i < rider->via_n && rider->via[rider->via_i] == station;
}

static int has_transfer(const Csim *world, const Train *train, int station, int shape) {
    int i;
    for (i = 0; i < train->rider_count; i++) {
        const Rider *rider = &train->riders[i];
        if (rider->dest == shape) {
            continue;
        }
        if (transfers(world,train,station,rider)) {
            return 1;
        }
    }
    return 0;
}

static int has_boarder(const Csim *world, const Train *train, int station) {
    if (world->native_rules >= 12) return csim_native_boarder((Csim *)world,train,station) >= 0;
    const Station *slot = &world->stations[station];
    int seats = csim_seats(train);
    int preview = 0;
    int answer = 0;
    int i;
    if (train->leaving || train->rider_count >= seats) {
        return 0;
    }
    for (i = 0; i < slot->queue_count; i++) {
        int via[MAX_VIA];
        int via_n = 0;
        int keep = 0;
        if (csim_plan_on_line(world, station, &slot->queue[i], train->line)) {
            answer = 1;
            break;
        }
        if (!preview) {
            csim_preview((Csim *)world, 1);
            preview = 1;
        }
        if (csim_wants_board(
                world,
                station,
                &slot->queue[i],
                train->line,
                via,
                &via_n,
                &keep,
                0)) {
            answer = 1;
            break;
        }
    }
    if (preview) {
        csim_preview((Csim *)world, 0);
    }
    return answer;
}

static uint64_t board_id(Csim *world, const Train *train, int station) {
    if (world->native_rules >= 12) {
        int index = csim_native_boarder(world,train,station);
        return index < 0 ? 0 : world->stations[station].queue[index].id;
    }
    Station *slot = &world->stations[station];
    int seats = csim_seats(train);
    int preview = 0;
    uint64_t found = 0;
    int i;
    if (train->leaving || train->rider_count >= seats) {
        return 0;
    }
    for (i = 0; i < slot->queue_count; i++) {
        int via[MAX_VIA];
        int via_n = 0;
        int keep = 0;
        if (csim_plan_on_line(world, station, &slot->queue[i], train->line)) {
            found = slot->queue[i].id;
            break;
        }
        if (!preview) {
            csim_preview(world, 1);
            preview = 1;
        }
        if (csim_wants_board(
                world, station, &slot->queue[i], train->line, via, &via_n, &keep, 0)) {
            found = slot->queue[i].id;
            break;
        }
    }
    if (preview) {
        csim_preview(world, 0);
    }
    return found;
}

/* The rider Python would serve next. A dwell is for that rider; when a
   different rider becomes next, the clock starts over. */
static uint64_t next_service_id(Csim *world, const Train *train, int station) {
    int shape = world->stations[station].shape;
    int i;
    for (i = 0; i < train->rider_count; i++) {
        if (train->riders[i].dest == shape) {
            return train->riders[i].id;
        }
    }
    if (station_room(&world->stations[station])) {
        for (i = 0; i < train->rider_count; i++) {
            const Rider *rider = &train->riders[i];
            if (rider->dest == shape) {
                continue;
            }
            if (transfers(world,train,station,rider)) {
                return rider->id;
            }
        }
    }
    return board_id(world, train, station);
}

static int service_due(const Csim *world, const Train *train, int along);
static void take_rider(Train *train, int index);

static int rider_on_line(const Line *line, int station) {
    int i;
    for (i = 0; i < line->station_count; i++) {
        if (line->stations[i] == station) {
            return 1;
        }
    }
    return 0;
}

static int stranded_rider(const Csim *world, const Train *train, int station, const Rider *rider) {
    int next;
    if (rider->via_i < 0 || rider->via_i >= rider->via_n) {
        return 1;
    }
    next = rider->via[rider->via_i];
    if (next == station) {
        return 1;
    }
    return !rider_on_line(&world->lines[train->line], next);
}

void csim_drain_leaving(Csim *world) {
    int i;
    if (world == NULL) {
        return;
    }
    for (i = 0; i < world->train_count; i++) {
        Train *train = &world->trains[i];
        Station *slot;
        int station;
        int rider_index = 0;
        if (!train->leaving || train->relocation_line || train->rider_count <= 0 || train->serving || train->at < 0) {
            continue;
        }
        if (train->at >= world->lines[train->line].station_count) {
            continue;
        }
        if (service_due(world, train, train->at)) {
            continue;
        }
        station = world->lines[train->line].stations[train->at];
        slot = &world->stations[station];
        while (rider_index < train->rider_count) {
            Rider rider;
            if (!stranded_rider(world, train, station, &train->riders[rider_index])) {
                rider_index++;
                continue;
            }
            if (slot->queue_count == INT_MAX || csim_queue_reserve(world,slot,slot->queue_count+1)) {
                rider_index++;
                continue;
            }
            rider = train->riders[rider_index];
            rider.via_n = 0;
            rider.via_i = 0;
            slot->queue[slot->queue_count++] = rider;
            take_rider(train, rider_index);
        }
    }
}

static int service_due(const Csim *world, const Train *train, int along) {
    const Line *line = &world->lines[train->line];
    int station = line->stations[along];
    int shape = world->stations[station].shape;
    if (has_destination(train, shape)) {
        return 1;
    }
    if (has_transfer(world, train, station, shape) && station_room(&world->stations[station])) {
        return 1;
    }
    return has_boarder(world, train, station);
}

static void take_rider(Train *train, int index) {
    /* Python list.remove keeps the later passengers in order. */
    memmove(
        &train->riders[index],
        &train->riders[index + 1],
        (size_t)(train->rider_count - index - 1) * sizeof(train->riders[0]));
    train->rider_count--;
}

static int drop_destination(Csim *world, Train *train, int shape) {
    int i;
    for (i = 0; i < train->rider_count; i++) {
        if (train->riders[i].dest == shape) {
            take_rider(train, i);
            world->deliveries++;
            return 1;
        }
    }
    return 0;
}

static int drop_transfer(Csim *world, Train *train, int station) {
    Station *slot = &world->stations[station];
    int shape = slot->shape;
    int i;
    if (!station_room(slot)) {
        return 0;
    }
    for (i = 0; i < train->rider_count; i++) {
        Rider rider = train->riders[i];
        if (rider.dest == shape) {
            continue;
        }
        if (transfers(world,train,station,&rider)) {
            rider.via_i++;
            if (slot->queue_count == INT_MAX || csim_queue_reserve(world,slot,slot->queue_count+1)) {
                return 0;
            }
            /* An exhausted plan is replanned here, where Python shuffles. */
            if (rider.via_i >= rider.via_n && csim_store_plan(world, station, &rider)) {
                take_rider(train, i);
                return 1;
            }
            slot->queue[slot->queue_count++] = rider;
            take_rider(train, i);
            return 1;
        }
    }
    return 0;
}

static int board_one(Csim *world, Train *train, int station) {
    Station *slot = &world->stations[station];
    int seats = csim_seats(train);
    int board_at = -1;
    int i;
    Rider taken;
    if (train->leaving || train->rider_count >= seats) {
        return 0;
    }
    int alight = -1;
    if (world->native_rules >= 12) board_at = csim_native_boarder_plan(world,train,station,&alight);
    else for (i = 0; i < slot->queue_count; i++) {
        int via[MAX_VIA];
        int via_n = 0;
        int keep = 0;
        int ok = csim_wants_board(
            world, station, &slot->queue[i], train->line, via, &via_n, &keep, 1);
        if (ok && !keep) {
            Rider *rider = &slot->queue[i];
            int k;
            rider->via_n = via_n;
            rider->via_i = 0;
            for (k = 0; k < via_n; k++) {
                rider->via[k] = via[k];
            }
        }
        if (ok && board_at < 0) {
            board_at = i;
        }
    }
    if (board_at < 0) {
        return 0;
    }
    if (csim_train_reserve(world,train,train->rider_count+1)) return 0;
    if (alight >= 0) {
        /* time_routing.ride_plan: ride this train to where the route leaves it. */
        slot->queue[board_at].via[0] = alight;
        slot->queue[board_at].via_n = 1;
        slot->queue[board_at].via_i = 0;
    }
    taken = slot->queue[board_at];
    memmove(
        &slot->queue[board_at],
        &slot->queue[board_at + 1],
        (size_t)(slot->queue_count - board_at - 1) * sizeof(slot->queue[0]));
    slot->queue_count--;
    train->riders[train->rider_count++] = taken;
    return 1;
}

static int one_service(Csim *world, Train *train) {
    const Line *line = &world->lines[train->line];
    int station;
    int shape;
    if (train->at < 0 || train->at >= line->station_count) {
        return 0;
    }
    station = line->stations[train->at];
    shape = world->stations[station].shape;
    if (drop_destination(world, train, shape)) {
        return 1;
    }
    if (drop_transfer(world, train, station)) {
        return 1;
    }
    return board_one(world, train, station);
}

void csim_serve_train(Csim *world, Train *train, int dt_ms) {
    int left = dt_ms;
    int station;
    if (train->at < 0) {
        return;
    }
    if (!train->serving) {
        if (!world->native_rules || !service_due(world,train,train->at)) return;
        train->serving = 1; train->speed = 0;
    }
    station = world->lines[train->line].stations[train->at];
    /* Python asks again every tick and drops a stop whose rider has gone,
       including one who boarded another train while this one was waiting. */
    if (!service_due(world, train, train->at)) {
        train->serving = 0;
        train->progress_ms = 0;
        train->pace_id = 0;
        return;
    }
    while (train->serving && left > 0) {
        uint64_t who = next_service_id(world, train, station);
        if (who != train->pace_id) {
            train->progress_ms = 0;
            train->pace_id = who;
        }
        int pace = world->stations[station].interchange ? BOARD_MS / 4 : BOARD_MS;
        int need = pace - train->progress_ms;
        int used = left < need ? left : need;
        train->progress_ms += used;
        left -= used;
        if (train->progress_ms < pace) {
            return;
        }
        if (!one_service(world, train) ||
            !service_due(world, train, train->at)) {
            train->serving = 0;
        }
        train->progress_ms = 0;
    }
}

static void advance_segment(Train *train, const Line *line) {
    int count = line->seg_count;
    int index = train->seg;
    if (count <= 0) {
        return;
    }
    if (count == 1) {
        train->forward = !train->forward;
        return;
    }
    if (index == count - 1) {
        /* Backward on a loop's last segment steps back like any other line;
           wrapping to 0 bounced the train at the seam forever. */
        if (train->forward && line->loop) {
            train->seg = 0;
            train->along = 0.0;
        } else if (train->forward) {
            train->forward = 0;
        } else {
            train->seg = index - 1;
            train->along = line->segs[index - 1].length;
        }
        return;
    }
    if (index == 0) {
        if (train->forward) {
            train->seg = 1;
            train->along = 0.0;
        } else if (line->loop) {
            train->seg = count - 1;
            train->along = line->segs[count - 1].length;
        } else {
            train->forward = 1;
        }
        return;
    }
    if (train->forward) {
        train->seg = index + 1;
        train->along = 0.0;
    } else {
        train->seg = index - 1;
        train->along = line->segs[train->seg].length;
    }
}

static void arrive(Csim *world, Train *train, const Line *line, int along, int dwell) {
    train->speed = dwell ? 0.0 : train->speed;
    /* mm12 retains current_station for every arrival, even a pass-through.
       The timer freezes for that tick and a newly waiting rider can stop it. */
    train->at = (dwell || world->native_rules) ? along : -1;
    train->serving = dwell == 2;
    train->progress_ms = 0;
    advance_segment(train, line);
}

static void move_on(Csim *world, Train *train, const Line *line, int dt_ms, int held) {
    const Seg *seg;
    double dist;
    double stopping;
    double target;
    double start_speed;
    double travel;
    int ask;
    int dest_along;
    int stop;
    int dwell;
    if (line->seg_count <= 0) {
        return;
    }
    if (train->seg < 0 || train->seg >= line->seg_count) {
        train->seg = 0;
        train->along = 0.0;
    }
    if (train->at >= 0 && train->serving) {
        return;
    }
    if (train->leaving && train->rider_count == 0 && train->at >= 0) {
        return;
    }
    if (!held && train->at >= 0 && service_due(world, train, train->at)) {
        train->serving = 1;
        train->speed = 0.0;
        return;
    }
    if (!held && world->native_rules && csim_native_headway(world,train)) return;
    seg = &line->segs[train->seg];
    dist = train->forward ? seg->length - train->along : train->along;
    if (dist < 0.0) {
        dist = 0.0;
    }
    stopping = CSIM_DECEL > 0.0 ? (train->speed * train->speed) / (2.0 * CSIM_DECEL) : 0.0;
    ask = dist <= stopping;
    if (!ask) {
        double updated = 0.0;
        double reach = 0.0;
        csim_full_speed_travel(
            train->speed, CSIM_MAX_SPEED, CSIM_ACCEL, CSIM_DECEL, dt_ms, &updated, &reach);
        ask = !(dist > reach);
    }
    dest_along = train->forward ? seg->end_at : seg->start_at;
    stop = 0;
    if (ask && dest_along >= 0) {
        if (held || train->relocation_line || train->carriage_target || (train->leaving && train->rider_count == 0)) {
            stop = 1;
        } else if (world->native_rules && line->forced_stop[dest_along]) {
            stop = 1;
        } else if (service_due(world, train, dest_along)) {
            stop = 1;
        }
    }
    target = (stop && dist <= stopping) ? 0.0 : CSIM_MAX_SPEED;
    if (!held && world->native_rules) {
        double cap = csim_native_speed_cap(world,train);
        if (world->native_error[0]) return;
        if (target > cap) target = cap;
    }
    start_speed = train->speed;
    if (train->speed < target) {
        double accelerated = train->speed + CSIM_ACCEL * (double)dt_ms;
        train->speed = accelerated < target ? accelerated : target;
    } else if (train->speed > target) {
        double decelerated = train->speed - CSIM_DECEL * (double)dt_ms;
        train->speed = decelerated > target ? decelerated : target;
    }
    travel = ((start_speed + train->speed) / 2.0) * (double)dt_ms;
    if (dist > travel) {
        train->along += train->forward ? travel : -travel;
        train->at = -1;
        return;
    }
    if (train->forward) {
        train->along = seg->length;
    } else {
        train->along = 0.0;
    }
    dwell = 0;
    if (dest_along >= 0 && stop) {
        dwell = (held || (train->leaving && train->rider_count == 0)) ? 1 : 2;
        if (!held && world->native_rules && dwell == 2 && !service_due(world, train, dest_along)) dwell = 1;
    }
    arrive(world, train, line, dest_along, dwell);
}

void csim_move_train(Csim *world, Train *train, int dt_ms) {
    move_on(world,train,&world->lines[train->line],dt_ms,0);
}

void csim_move_held(Csim *world, Train *train, const Line *line, int dt_ms) {
    move_on(world,train,line,dt_ms,1);
}

static void point_at(const Line *line, double distance, double *x, double *y) {
    double left = distance < 0.0 ? 0.0 : distance;
    int i;
    if (line->point_count <= 0) {
        *x = 0.0;
        *y = 0.0;
        return;
    }
    for (i = 1; i < line->point_count; i++) {
        double dx = line->sx[i] - line->sx[i - 1];
        double dy = line->sy[i] - line->sy[i - 1];
        double length = hypot(dx, dy);
        if (left <= length || i == line->point_count - 1) {
            double fraction = length > 0.0 ? left / length : 0.0;
            if (fraction < 0.0) {
                fraction = 0.0;
            }
            if (fraction > 1.0) {
                fraction = 1.0;
            }
            *x = line->sx[i - 1] + dx * fraction;
            *y = line->sy[i - 1] + dy * fraction;
            return;
        }
        left -= length;
    }
    *x = line->sx[line->point_count - 1];
    *y = line->sy[line->point_count - 1];
}

static int padding_station(const Line *line, int index, int forward) {
    int count = line->seg_count;
    int cursor = index;
    int step = forward ? 1 : -1;
    int k;
    for (k = 0; k < count; k++) {
        const Seg *candidate;
        cursor += step;
        if (line->loop) {
            if (cursor < 0) {
                cursor += count;
            } else if (cursor >= count) {
                cursor -= count;
            }
        } else if (cursor < 0 || cursor >= count) {
            break;
        }
        candidate = &line->segs[cursor];
        if (candidate->start_at < 0 || candidate->end_at < 0) {
            continue;
        }
        if (forward) {
            return line->stations[candidate->start_at];
        }
        return line->stations[candidate->end_at];
    }
    return line->stations[0];
}

int csim_train_position(const Csim *world, int train_index, double *x, double *y) {
    const Train *train;
    const Line *line;
    const Seg *seg;
    if (world == NULL || x == NULL || y == NULL ||
        train_index < 0 || train_index >= world->train_count) {
        return 0;
    }
    train = &world->trains[train_index];
    if (train->line < 0 || train->line >= world->line_count) {
        return 0;
    }
    line = &world->lines[train->line];
    if (line->station_count <= 0) {
        return 0;
    }
    if (train->at >= 0 && train->at < line->station_count) {
        int s = line->stations[train->at];
        *x = world->stations[s].x;
        *y = world->stations[s].y;
        return 1;
    }
    if (line->seg_count <= 0 || train->seg < 0 || train->seg >= line->seg_count) {
        int s = line->stations[0];
        *x = world->stations[s].x;
        *y = world->stations[s].y;
        return 1;
    }
    seg = &line->segs[train->seg];
    if (seg->start_at < 0 || seg->end_at < 0) {
        int s = padding_station(line, train->seg, train->forward);
        *x = world->stations[s].x;
        *y = world->stations[s].y;
        return 1;
    }
    point_at(line, line->arc[seg->start_at] + train->along, x, y);
    return 1;
}

int csim_train_alight_station(const Csim *world, int train_index) {
    const Train *train;
    const Line *line;
    const Seg *seg;
    if (world == NULL || train_index < 0 || train_index >= world->train_count) {
        return -1;
    }
    train = &world->trains[train_index];
    if (train->line < 0 || train->line >= world->line_count) {
        return -1;
    }
    line = &world->lines[train->line];
    if (line->station_count <= 0) {
        return -1;
    }
    if (train->at >= 0 && train->at < line->station_count) {
        return line->stations[train->at];
    }
    if (line->seg_count <= 0 || train->seg < 0 || train->seg >= line->seg_count) {
        return line->stations[0];
    }
    seg = &line->segs[train->seg];
    if (seg->start_at < 0 || seg->end_at < 0) {
        return padding_station(line, train->seg, train->forward);
    }
    {
        double arc = line->arc[seg->start_at] + train->along;
        double x;
        double y;
        int start = line->stations[seg->start_at];
        int end = line->stations[seg->end_at];
        double dx;
        double dy;
        double to_start;
        double to_end;
        point_at(line, arc, &x, &y);
        dx = x - world->stations[start].x;
        dy = y - world->stations[start].y;
        to_start = dx * dx + dy * dy;
        dx = x - world->stations[end].x;
        dy = y - world->stations[end].y;
        to_end = dx * dx + dy * dy;
        return to_start <= to_end ? start : end;
    }
}
