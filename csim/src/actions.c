#include "csim.h"
#include "csim_native.h"

#include "internal.h"

#include <stdio.h>
#include <string.h>

static void say(char *reason, int n, const char *text) {
    if (reason != NULL && n > 0) {
        snprintf(reason, (size_t)n, "%s", text);
    }
}

static int distinct_route(const int *stations, int count, int *out) {
    int n = 0;
    int i;
    if (stations == NULL || count < 1) {
        return -1;
    }
    for (i = 0; i < count; i++) {
        int j;
        if (i == count - 1 && n > 0 && stations[i] == out[0]) {
            continue; /* a loop may repeat its first station at the end */
        }
        for (j = 0; j < n; j++) {
            if (out[j] == stations[i]) {
                return -1;
            }
        }
        if (n >= MAX_LINE_STATIONS) return -2;
        out[n++] = stations[i];
    }
    return n;
}

static int bad_index(const Csim *world, int station) {
    return station < 0 || station >= world->station_count;
}

int csim_act(
    Csim *world,
    int kind,
    const int *stations,
    int station_count,
    int path_index,
    int loop,
    char *reason,
    int reason_n) {
    char buffer[180];
    int route[MAX_LINE_STATIONS];
    int route_n;
    int placed;
    if (world == NULL) {
        say(reason, reason_n, "there is no world to act on");
        return 0;
    }
    if (world->game_over) {
        say(reason, reason_n, "the game is over; no further actions are accepted");
        return 0;
    }
    if (world->native_rules >= 9 &&
        (kind == CSIM_UNASSIGN || kind == CSIM_CANCEL || kind == CSIM_DETACH)) {
        snprintf(buffer,sizeof(buffer),"%s is unavailable in mm-current-%d: assets cannot return to the toolbar; move the train or carriage instead",
            kind == CSIM_UNASSIGN ? "unassign_locomotive" : kind == CSIM_CANCEL ? "cancel_unassignment" : "detach_carriage",world->native_rules);
        say(reason,reason_n,buffer); return 0;
    }
    if (world->native_rules >= 9 && (kind == CSIM_ASSIGN || kind == CSIM_ATTACH))
        return csim_native_fleet_act(world,kind,path_index,0,0,0,0,0,reason,reason_n);
    if (kind == CSIM_NOOP) {
        say(reason, reason_n, "noop");
        return 1;
    }
    if (kind == CSIM_CHOOSE) {
        if (!world->week_pending) {
            say(
                reason,
                reason_n,
                "choose_offer needs a pending weekly offer; none is waiting");
            return 0;
        }
        if (world->native_rules && csim_native_choose(world, path_index) != 0) {
            snprintf(buffer, sizeof(buffer), "choose_offer index %d is outside the %d pending offers; use an index from 0 to %d", path_index, world->offers_n, world->offers_n-1);
            say(reason, reason_n, buffer); return 0;
        }
        world->week_pending = 0;
        say(reason, reason_n, "choose_offer");
        return 1;
    }
    if (kind == CSIM_INTERCHANGE) {
        int station = path_index;
        if (world->interchange_inventory <= 0) {
            say(
                reason,
                reason_n,
                "place_interchange needs a banked interchange; none is in hand");
            return 0;
        }
        if (station < 0 || station >= world->station_count) {
            snprintf(
                buffer,
                sizeof buffer,
                "station index %d is outside 0..%d",
                station,
                world->station_count - 1);
            say(reason, reason_n, buffer);
            return 0;
        }
        if (world->stations[station].interchange) {
            snprintf(
                buffer,
                sizeof buffer,
                "station %d is already an interchange",
                station);
            say(reason, reason_n, buffer);
            return 0;
        }
        world->interchange_inventory--;
        world->stations[station].interchange = 1;
        say(reason, reason_n, "place_interchange");
        return 1;
    }
    if (kind == CSIM_CREATE || kind == CSIM_REPLACE) {
        int i;
        if (station_count > MAX_LINE_STATIONS + 1) {
            snprintf(buffer, sizeof(buffer), "route contains %d stations; use at most %d distinct stations", station_count, MAX_LINE_STATIONS);
            say(reason, reason_n, buffer); return 0;
        }
        route_n = distinct_route(stations, station_count, route);
        if (route_n == -2) {
            snprintf(buffer, sizeof(buffer), "route contains %d distinct stations; use at most %d distinct stations", station_count, MAX_LINE_STATIONS);
            say(reason, reason_n, buffer); return 0;
        }
        if (route_n < 2) {
            snprintf(
                buffer,
                sizeof buffer,
                "%s needs 2 different stations, got %d",
                kind == CSIM_CREATE ? "create_path" : "replace_path",
                station_count);
            say(reason, reason_n, buffer);
            return 0;
        }
        for (i = 0; i < route_n; i++) {
            if (bad_index(world, route[i])) {
                snprintf(
                    buffer,
                    sizeof buffer,
                    "station index %d is outside 0..%d",
                    route[i],
                    world->station_count - 1);
                say(reason, reason_n, buffer);
                return 0;
            }
        }
    }
    if (kind == CSIM_CREATE) {
        if (world->line_count >= world->unlocked_lines) {
            snprintf(
                buffer,
                sizeof buffer,
                "no free line slot: %d of %d unlocked lines are in use; "
                "remove one or extend a line with replace_path",
                world->line_count,
                world->unlocked_lines);
            say(reason, reason_n, buffer);
            return 0;
        }
        placed = csim_place_line(world, -1, route, route_n, loop);
        if (placed < 0) {
            say(reason, reason_n, "create_path could not build that route");
            return 0;
        }
        /* mini-metro-env: a new line takes a free train when one is spare. No spare is
           not a failure; the line exists either way. */
        if (world->native_rules >= 13)
            csim_native_fleet_act(world, CSIM_ASSIGN, placed, 0, 0, 0, 0, 0, NULL, 0);
        say(reason, reason_n, "create_path");
        return 1;
    }
    if (kind == CSIM_REPLACE || kind == CSIM_REMOVE || kind == CSIM_ASSIGN ||
        kind == CSIM_UNASSIGN || kind == CSIM_CANCEL || kind == CSIM_ATTACH ||
        kind == CSIM_DETACH) {
        if (path_index < 0 || path_index >= world->line_count) {
            snprintf(
                buffer,
                sizeof buffer,
                "path_index %d does not exist; lines are 0..%d",
                path_index,
                world->line_count - 1);
            say(reason, reason_n, buffer);
            return 0;
        }
    }
    if (kind == CSIM_REPLACE) {
        if (csim_place_line(world, path_index, route, route_n, loop) < 0) {
            say(reason, reason_n, "replace_path could not build that route");
            return 0;
        }
        say(reason, reason_n, "replace_path");
        return 1;
    }
    if (kind == CSIM_REMOVE) {
        if (world->native_rules) return csim_native_remove(world,path_index,reason,reason_n);
        csim_take_line(world, path_index);
        say(reason, reason_n, "remove_path");
        return 1;
    }
    if (kind == CSIM_ASSIGN) {
        int on = csim_trains_on(world, path_index);
        if (world->per_line > 0 && on >= world->per_line) {
            snprintf(
                buffer,
                sizeof buffer,
                "line %d already has %d locomotives (limit %d); "
                "assign to another line or return one first",
                path_index,
                on,
                world->per_line);
            say(reason, reason_n, buffer);
            return 0;
        }
        if (csim_spare_locomotives(world) <= 0) {
            snprintf(
                buffer,
                sizeof buffer,
                "no spare locomotive: all %d are assigned or finishing a removed line; "
                "wait for their return or move an active train",
                world->locomotives);
            say(reason, reason_n, buffer);
            return 0;
        }
        if (csim_add_train(world, path_index) < 0) {
            say(reason, reason_n, "assign_locomotive could not add a train");
            return 0;
        }
        say(reason, reason_n, "assign_locomotive");
        return 1;
    }
    if (kind == CSIM_UNASSIGN) {
        if (csim_unassign_one(world, path_index) != 0) {
            snprintf(
                buffer,
                sizeof buffer,
                "line %d has no locomotive to unassign",
                path_index);
            say(reason, reason_n, buffer);
            return 0;
        }
        say(reason, reason_n, "unassign_locomotive");
        return 1;
    }
    if (kind == CSIM_CANCEL) {
        int i;
        for (i = world->train_count - 1; i >= 0; i--) {
            Train *train = &world->trains[i];
            if (train->line == path_index && train->leaving) {
                train->leaving = 0;
                say(reason, reason_n, "cancel_unassignment");
                return 1;
            }
        }
    }
    if (kind == CSIM_ATTACH && world->carriages > 0) {
        /* Python gives the carriage to the train on this line with the
           fewest already, the earlier one when those counts match. */
        int best = -1;
        int i;
        for (i = 0; i < world->train_count; i++) {
            Train *train = &world->trains[i];
            if (train->line != path_index || train->leaving) {
                continue;
            }
            if (best < 0 || train->carriages < world->trains[best].carriages) {
                best = i;
            }
        }
        if (best >= 0) {
            world->carriages--;
            world->trains[best].carriages++;
            say(reason, reason_n, "attach_carriage");
            return 1;
        }
    }
    if (kind == CSIM_DETACH) {
        /* Python takes the carriage from the train with the most, the later
           one when those counts match, and will not strand riders. */
        int best = -1;
        int i;
        for (i = 0; i < world->train_count; i++) {
            Train *train = &world->trains[i];
            int kept;
            if (train->line != path_index || train->leaving || train->carriages <= 0) {
                continue;
            }
            kept = CAPACITY * train->carriages;
            if (train->rider_count > kept) {
                continue;
            }
            if (best < 0 || train->carriages >= world->trains[best].carriages) {
                best = i;
            }
        }
        if (best >= 0) {
            world->trains[best].carriages--;
            world->carriages++;
            say(reason, reason_n, "detach_carriage");
            return 1;
        }
    }
    if (kind == CSIM_CANCEL || kind == CSIM_ATTACH || kind == CSIM_DETACH) {
        snprintf(
            buffer,
            sizeof buffer,
            "line %d cannot %s",
            path_index,
            kind == CSIM_CANCEL ? "cancel an unassignment"
            : kind == CSIM_ATTACH ? "take a carriage"
                                  : "give a carriage back");
        say(reason, reason_n, buffer);
        return 0;
    }
    snprintf(buffer, sizeof buffer, "unknown action kind %d", kind);
    say(reason, reason_n, buffer);
    return 0;
}

int csim_station_count(const Csim *world) {
    return world == NULL ? 0 : world->station_count;
}

int csim_station_at(
    const Csim *world,
    int index,
    double *x,
    double *y,
    int *shape,
    int *waiting,
    int *crowd_ms) {
    const Station *station;
    if (world == NULL || index < 0 || index >= world->station_count) {
        return -1;
    }
    station = &world->stations[index];
    if (x) {
        *x = station->x;
    }
    if (y) {
        *y = station->y;
    }
    if (shape) {
        *shape = station->shape;
    }
    if (waiting) {
        *waiting = station->queue_count;
    }
    if (crowd_ms) {
        *crowd_ms = station->crowd_ms;
    }
    return 0;
}

int csim_line_count(const Csim *world) {
    return world == NULL ? 0 : world->line_count;
}

int csim_line_at(
    const Csim *world,
    int index,
    int *stations,
    int capacity,
    int *count,
    int *loop,
    int *trains,
    int *riders) {
    const Line *line;
    int i, rider_count = 0;
    if (world == NULL || index < 0 || index >= world->line_count) {
        return -1;
    }
    line = &world->lines[index];
    if (count) {
        *count = line->station_count;
    }
    if (loop) {
        *loop = line->loop;
    }
    if (stations != NULL) {
        int n = line->station_count < capacity ? line->station_count : capacity;
        for (i = 0; i < n; i++) {
            stations[i] = line->stations[i];
        }
    }
    if (trains) {
        *trains = csim_trains_on(world, index);
    }
    for (i = 0; i < world->train_count; i++) {
        if (world->trains[i].line == index) {
            rider_count += world->trains[i].rider_count;
        }
    }
    if (riders) {
        *riders = rider_count;
    }
    return 0;
}

void csim_fleet_at(
    const Csim *world,
    int *total,
    int *available,
    int *per_line,
    int *unlocked,
    int *max_lines) {
    if (world == NULL) {
        return;
    }
    if (total) {
        *total = world->locomotives;
    }
    if (available) {
        *available = csim_spare_locomotives(world);
    }
    if (per_line) {
        *per_line = world->per_line;
    }
    if (unlocked) {
        *unlocked = world->unlocked_lines;
    }
    if (max_lines) {
        *max_lines = world->max_lines;
    }
}
