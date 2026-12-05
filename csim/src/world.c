#include "csim.h"

#include "internal.h"

#include <math.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

Csim *csim_new(void) {
    Csim *world = calloc(1, sizeof(Csim));
    if (world == NULL) {
        return NULL;
    }
    /* mm-current-6 starts: 3 unlocked lines, 7 at most, 3 locomotives, 4 a line. */
    world->unlocked_lines = 3;
    world->max_lines = 7;
    world->locomotives = 3;
    world->per_line = 4;
    world->next_rider_id = 1;
    world->next_train_id = world->next_line_id = 1;
    world->next_train_order = 1;
    return world;
}

void csim_configure(
    Csim *world, int unlocked, int max_lines, int locomotives, int per_line) {
    if (world == NULL) {
        return;
    }
    world->unlocked_lines = unlocked;
    world->max_lines = max_lines;
    world->locomotives = locomotives;
    world->per_line = per_line;
}

void csim_free(Csim *world) {
    if (world) for (int i = 0; i < world->train_count; i++) free(world->trains[i].riders);
    if (world) free(world->trains);
    if (world) free(world->service_indices);
    if (world) for (int i = 0; i < MAX_STATIONS; i++) free(world->stations[i].queue);
    if (world) csim_native_held_free(world);
    if (world) free(world->crossings);
    if (world) free(world->routing);
    free(world);
}

int csim_add_station(Csim *world, double x, double y, int shape) {
    Station *station;
    if (world == NULL || world->station_count >= MAX_STATIONS || shape < 1) {
        return -1;
    }
    if (world->station_total != world->station_count) {
        return -1;
    }
    station = &world->stations[world->station_count];
    station->x = x;
    station->y = y;
    station->shape = shape;
    world->station_total++;
    return world->station_count++;
}

int csim_schedule_station(Csim *world, double x, double y, int shape, int step) {
    Station *station;
    if (world == NULL || world->station_total >= MAX_STATIONS || shape < 1 ||
        step < 1) {
        return -1;
    }
    station = &world->stations[world->station_total];
    memset(station, 0, sizeof(*station));
    station->x = x;
    station->y = y;
    station->shape = shape;
    station->open_step = step;
    return world->station_total++;
}

static double hypot2(double x, double y) {
    return sqrt(x * x + y * y);
}

static int write_line(
    Csim *world,
    Line *line,
    const int *stations,
    int station_count,
    const double *xy,
    int point_count,
    int loop) {
    int i;
    double arc;
    int next;
    int closed;
    if (station_count < 2 || station_count > MAX_LINE_STATIONS || point_count < 2 ||
        point_count > MAX_POINTS) {
        return -1;
    }
    for (i = 0; i < station_count; i++) {
        if (stations[i] < 0 || stations[i] >= world->station_count) {
            return -1;
        }
    }
    memset(line, 0, sizeof(*line));
    for (i = 0; i < station_count; i++) {
        line->stations[i] = stations[i];
    }
    line->station_count = station_count;
    line->loop = loop;
    for (i = 0; i < point_count; i++) {
        line->sx[i] = xy[2 * i];
        line->sy[i] = xy[2 * i + 1];
    }
    line->point_count = point_count;
    arc = 0.0;
    next = 1;
    closed = 0;
    line->arc[0] = 0.0;
    for (i = 1; i < point_count; i++) {
        arc += hypot2(line->sx[i] - line->sx[i - 1], line->sy[i] - line->sy[i - 1]);
        if (next < station_count &&
            hypot2(
                line->sx[i] - world->stations[stations[next]].x,
                line->sy[i] - world->stations[stations[next]].y) < 1e-6) {
            line->arc[next] = arc;
            next++;
        } else if (
            loop && next == station_count &&
            hypot2(
                line->sx[i] - world->stations[stations[0]].x,
                line->sy[i] - world->stations[stations[0]].y) < 1e-6) {
            closed = 1;
            break;
        }
    }
    if (next != station_count || (loop && !closed)) {
        return -1;
    }
    line->length = arc;
    return csim_build_segments(line);
}

int csim_add_line(
    Csim *world,
    const int *stations,
    int station_count,
    const double *xy,
    int point_count) {
    if (world == NULL || world->native_rules || stations == NULL || xy == NULL ||
        world->line_count >= MAX_LINES) {
        return -1;
    }
    if (write_line(
            world,
            &world->lines[world->line_count],
            stations,
            station_count,
            xy,
            point_count,
            0) != 0) {
        return -1;
    }
    world->lines[world->line_count].id = world->next_line_id++;
    return world->line_count++;
}

int csim_add_train(Csim *world, int line) {
    Train *train;
    if (world == NULL || line < 0 || line >= world->line_count || world->train_count == INT_MAX ||
        world->next_train_id == UINT64_MAX) {
        return -1;
    }
    if (csim_trains_reserve(world,world->train_count+1)) return -1;
    train = &world->trains[world->train_count];
    memset(train, 0, sizeof(*train));
    if (csim_train_reserve(world,train,CAPACITY)) return -1;
    train->id = world->next_train_id++;
    train->service_order = world->next_train_order++;
    train->line = line;
    train->forward = 1;
    train->dist = 0.0;
    train->speed = CSIM_MAX_SPEED;
    train->at = -1;
    return world->train_count++;
}

int csim_add_passenger(Csim *world, int station, int dest_shape) {
    Station *slot;
    if (world == NULL || station < 0 || station >= world->station_count ||
        dest_shape < 1) {
        return -1;
    }
    slot = &world->stations[station];
    return csim_enqueue(world, slot, dest_shape);
}

static void age(Csim *world, int dt_ms) {
    if (world->native_rules >= 7) { csim_native_age(world, dt_ms); return; }
    int i;
    for (i = 0; i < world->station_count; i++) {
        Station *station = &world->stations[i];
        int more = station->interchange ? SPAWN_CAP : CROWD_MORE_THAN;
        if (station->queue_count > more) {
            station->crowd_ms += dt_ms;
            if (station->crowd_ms >= CROWD_LIMIT_MS) {
                world->game_over = 1;
                return;
            }
        } else if (station->crowd_ms > dt_ms) {
            station->crowd_ms -= dt_ms;
        } else {
            station->crowd_ms = 0;
        }
    }
}

void csim_tick(Csim *world, int dt_ms) {
    int i;
    long old_steps;
    if (world == NULL || world->game_over || world->week_pending ||
        world->native_error[0] || dt_ms < 0) {
        return;
    }
    old_steps = world->time_ms * 60 / 1000;
    if (world->native_rules >= 9) csim_native_settle_trains(world);
    if (world->native_error[0]) return;
    world->time_ms += dt_ms;
    for (i = 0; i < world->train_count;) {
        Train *train = &world->trains[i];
        if (train->leaving && !train->relocation_line && train->rider_count == 0 && !train->serving &&
            train->at >= 0) {
            world->carriages += train->carriages;
            free(train->riders);
            memmove(
                train,
                train + 1,
                (size_t)(world->train_count - i - 1) * sizeof(*train));
            world->train_count--;
            continue;
        }
        i++;
    }
    csim_drain_leaving(world);
    if (world->native_rules) {
        for (int line = 0; line < world->line_count; line++)
            for (i = 0; i < world->train_count; i++) if (world->trains[i].line == line)
                csim_move_train(world,&world->trains[i],dt_ms);
    } else for (i = 0; i < world->train_count; i++) csim_move_train(world,&world->trains[i],dt_ms);
    if (world->native_rules) csim_native_held_tick(world,dt_ms);
    if (world->native_rules >= 9) csim_native_settle_carriages(world);
    csim_note_generate(world);
    csim_spawn_due(world);
    csim_plan_waiting(world);
    if (world->native_rules) csim_native_serve_all(world,dt_ms);
    else for (i = 0; i < world->train_count; i++) csim_serve_train(world,&world->trains[i],dt_ms);
    for (i = 0; i < world->train_count;) {
        Train *train = &world->trains[i];
        if (train->leaving && !train->relocation_line && train->rider_count == 0 && !train->serving &&
            train->at >= 0) {
            world->carriages += train->carriages;
            free(train->riders);
            memmove(
                train,
                train + 1,
                (size_t)(world->train_count - i - 1) * sizeof(*train));
            world->train_count--;
            continue;
        }
        i++;
    }
    age(world, dt_ms);
    if (!world->game_over) {
        long steps = world->time_ms * 60 / 1000;
        while (world->station_count < world->station_total &&
               world->stations[world->station_count].open_step <= steps) {
            world->station_count++;
        }
    }
    if (world->native_rules >= 9) csim_native_settle_trains(world);
    csim_note_week(world, old_steps);
}

int csim_deliveries(const Csim *world) {
    return world == NULL ? 0 : world->deliveries;
}

int csim_game_over(const Csim *world) {
    return world != NULL && world->game_over;
}

int csim_waiting(const Csim *world, int station) {
    if (world == NULL || station < 0 || station >= world->station_count) {
        return -1;
    }
    return world->stations[station].queue_count;
}

long csim_time_ms(const Csim *world) {
    return world == NULL ? 0 : world->time_ms;
}

int csim_place_line(
    Csim *world, int index, const int *stations, int count, int loop) {
    double xy[MAX_POINTS * 2];
    double xs[MAX_LINE_STATIONS];
    double ys[MAX_LINE_STATIONS];
    Hold *held = NULL;
    Train *restored = NULL;
    int points = 0;
    int i;
    Line *line;
    Line native_line;
    if (world == NULL || stations == NULL || count < 2) {
        return -1;
    }
    if (index < 0) {
        if (world->line_count >= MAX_LINES || world->line_count >= world->max_lines) {
            return -1;
        }
        line = &world->lines[world->line_count];
    } else if (index >= world->line_count) {
        return -1;
    } else {
        line = &world->lines[index];
    }
    if (count > MAX_LINE_STATIONS) {
        return -1;
    }
    if (index >= 0 && line->loop == loop && line->station_count == count) {
        int unchanged = 1;
        for (i = 0; i < count; i++) {
            if (line->stations[i] != stations[i]) {
                unchanged = 0;
                break;
            }
        }
        if (unchanged) {
            return index;
        }
    }
    for (i = 0; i < count; i++) {
        if (stations[i] < 0 || stations[i] >= world->station_count) {
            return -1;
        }
        xs[i] = world->stations[stations[i]].x;
        ys[i] = world->stations[stations[i]].y;
    }
    if (world->native_rules) {
        if (csim_native_geometry(world, index, stations, count, loop, &native_line) != 0) return -1;
    } else {
        if (csim_build_lane_points(xs, ys, count, loop, xy, MAX_POINTS, &points) != 0) return -1;
        if (write_line(world,&native_line,stations,count,xy,points,loop) != 0) return -1;
    }
    if (index >= 0) {
        held = calloc((size_t)(world->train_count ? world->train_count : 1),sizeof(*held));
        if (!held) return -1;
        if (csim_capture_holds(world,index,stations,count,loop,held) != 0 ||
            csim_rides_allow(world,index,stations,count) != 0) { free(held); return -1; }
        if (world->train_count) {
            restored = malloc((size_t)world->train_count*sizeof(Train));
            if (!restored) { free(held); return -1; }
            memcpy(restored,world->trains,(size_t)world->train_count*sizeof(Train));
        }
        if (csim_restore_holds(&native_line,restored,world->train_count,index,held) != 0) {
            free(restored); free(held); return -1;
        }
    }
    uint64_t identity = index < 0 ? world->next_line_id : line->id;
    /* Pose restoration above is read-only on the live world. Commit together. */
    *line = native_line;
    line->id = identity;
    if (index < 0) {
        world->next_line_id++;
        world->line_count++;
    } else {
        if (world->train_count) memcpy(world->trains,restored,(size_t)world->train_count*sizeof(Train));
        /* Python collapses every rider's plan to the station they are
           heading to, then replans the queues. The replan shuffles. */
        csim_collapse_rides(world);
        csim_replan_waiting(world);
    }
    free(restored);
    free(held);
    if (world->native_rules) {
        world->crossings_dirty = 1;
        world->routing_epoch++;
        world->tunnels_used = 0;
        for (i = 0; i < world->line_count; i++) world->tunnels_used += world->lines[i].tunnels;
    }
    return index < 0 ? world->line_count - 1 : index;
}

static void drop_train(Csim *world, int index) {
    world->carriages += world->trains[index].carriages;
    free(world->trains[index].riders);
    memmove(
        &world->trains[index],
        &world->trains[index + 1],
        (size_t)(world->train_count - index - 1) * sizeof(Train));
    world->train_count--;
}

void csim_take_line(Csim *world, int index) {
    Line *line;
    int i;
    if (world == NULL || index < 0 || index >= world->line_count) {
        return;
    }
    if (world->native_rules) { csim_native_remove(world,index,NULL,0); return; }
    line = &world->lines[index];
    for (i = 0; i < world->train_count;) {
        Train *train = &world->trains[i];
        int r;
        if (train->line != index) {
            if (train->line > index) {
                train->line--;
            }
            i++;
            continue;
        }
        {
            int home = csim_train_alight_station(world, i);
            for (r = 0; r < train->rider_count; r++) {
                Rider rider = train->riders[r];
                if (home >= 0 && world->stations[home].shape == rider.dest) {
                    world->deliveries++;
                    continue;
                }
                rider.via_n = 0;
                rider.via_i = 0;
                if (home >= 0 && csim_queue_reserve(world,&world->stations[home],world->stations[home].queue_count+1) == 0) {
                    world->stations[home].queue[world->stations[home].queue_count++] =
                        rider;
                }
            }
        }
        drop_train(world, i);
    }
    memmove(line, line + 1, (size_t)(world->line_count - index - 1) * sizeof(Line));
    world->line_count--;
    if (world->native_rules) {
        world->crossings_dirty = 1;
        world->routing_epoch++;
        world->tunnels_used = 0;
        for (i = 0; i < world->line_count; i++) world->tunnels_used += world->lines[i].tunnels;
    }
}

int csim_trains_on(const Csim *world, int line) {
    int i, count = 0;
    if (world == NULL) {
        return 0;
    }
    for (i = 0; i < world->train_count; i++) {
        if (world->trains[i].line == line) {
            count++;
        }
    }
    return count;
}

int csim_unassign_one(Csim *world, int line) {
    int i;
    if (world == NULL || line < 0 || line >= world->line_count) {
        return -1;
    }
    for (i = world->train_count - 1; i >= 0; i--) {
        Train *train = &world->trains[i];
        if (train->line != line || train->leaving) {
            continue;
        }
        if (train->rider_count == 0 && !train->serving && train->at >= 0) {
            drop_train(world, i);
            return 0;
        }
        train->leaving = 1;
        return 0;
    }
    return -1;
}

int csim_train_alight(const Csim *world, int train) {
    return csim_train_alight_station(world, train);
}
