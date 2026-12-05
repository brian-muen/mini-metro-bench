#include "csim.h"
#include "internal.h"

#include <string.h>

/* A replaced line keeps each train on the same hop, or on the padding segment
   beside it. Python rebinds by that hop's stations and direction; a hop that
   is gone rejects the replace. */

static int hop_on_route(const int *stations, int count, int loop, int from, int to) {
    int hops = loop ? count : count - 1;
    int i;
    for (i = 0; i < hops; i++) {
        if (stations[i % count] == from && stations[(i + 1) % count] == to) {
            return 1;
        }
    }
    return 0;
}

static int station_on_route(const int *stations, int count, int station) {
    int i;
    for (i = 0; i < count; i++) {
        if (stations[i] == station) {
            return 1;
        }
    }
    return 0;
}

static int pad_hop(
    const Line *line, int pad, int forward, int *from, int *to, int *at_end) {
    int cursor = pad;
    int step = forward ? 1 : -1;
    int k;
    for (k = 0; k < line->seg_count; k++) {
        const Seg *seg;
        cursor += step;
        if (line->loop) {
            if (cursor < 0) {
                cursor += line->seg_count;
            } else if (cursor >= line->seg_count) {
                cursor -= line->seg_count;
            }
        } else if (cursor < 0 || cursor >= line->seg_count) {
            return 0;
        }
        seg = &line->segs[cursor];
        if (seg->start_at < 0) {
            continue;
        }
        *from = line->stations[seg->start_at];
        *to = line->stations[seg->end_at];
        *at_end = forward ? 0 : 1;
        return 1;
    }
    return 0;
}

static int capture_hold(const Line *line, const Train *train, Hold *hold) {
    const Seg *seg;
    memset(hold, 0, sizeof(*hold));
    hold->on = 1;
    hold->forward = train->forward;
    hold->serving = train->serving;
    hold->speed = train->speed;
    hold->progress_ms = train->progress_ms;
    hold->leaving = train->leaving;
    hold->along = train->along;
    hold->at_abs = -1;
    if (train->at >= 0 && train->at < line->station_count) {
        hold->at_abs = line->stations[train->at];
    }
    if (train->seg < 0 || train->seg >= line->seg_count) {
        return hold->at_abs >= 0;
    }
    seg = &line->segs[train->seg];
    if (seg->start_at < 0) {
        hold->pad = 1;
        return pad_hop(
            line, train->seg, train->forward, &hold->hop_a, &hold->hop_b, &hold->at_end);
    }
    hold->hop_a = line->stations[seg->start_at];
    hold->hop_b = line->stations[seg->end_at];
    return 1;
}

/* The segment and direction a train is on after it reaches the end of one.
   Same branches as Python's path replacement advance. */
static void advance_pose(
    const Line *line, int index, int forward, int *out_index, int *out_forward) {
    int count = line->seg_count;
    *out_index = index;
    *out_forward = forward;
    if (count <= 1) {
        *out_forward = !forward;
        return;
    }
    if (index == count - 1) {
        if (line->loop) {
            *out_index = 0;
        } else if (forward) {
            *out_forward = 0;
        } else if (index > 0) {
            *out_index = index - 1;
        }
        return;
    }
    if (index == 0) {
        if (forward) {
            *out_index = 1;
        } else if (line->loop) {
            *out_index = count - 1;
        } else {
            *out_forward = 1;
        }
        return;
    }
    *out_index = forward ? index + 1 : index - 1;
}

static int find_hop(const Line *line, int from, int to) {
    int i;
    int found = -1;
    for (i = 0; i < line->seg_count; i++) {
        const Seg *seg = &line->segs[i];
        if (seg->start_at < 0) {
            continue;
        }
        if (line->stations[seg->start_at] != from || line->stations[seg->end_at] != to) {
            continue;
        }
        if (found >= 0) {
            return -1;
        }
        found = i;
    }
    return found;
}

int csim_capture_holds(
    const Csim *world,
    int line_index,
    const int *stations,
    int count,
    int loop,
    Hold *holds) {
    const Line *line;
    int i;
    if (world == NULL || holds == NULL || line_index < 0 || line_index >= world->line_count) {
        return -1;
    }
    line = &world->lines[line_index];
    memset(holds, 0, sizeof(Hold) * (size_t)world->train_count);
    for (i = 0; i < world->train_count; i++) {
        const Train *train = &world->trains[i];
        if (train->line != line_index) {
            continue;
        }
        if (!capture_hold(line, train, &holds[i]) ||
            !hop_on_route(stations, count, loop, holds[i].hop_a, holds[i].hop_b) ||
            (holds[i].at_abs >= 0 && !station_on_route(stations, count, holds[i].at_abs))) {
            return -1;
        }
    }
    return 0;
}

int csim_restore_holds(Line *line, Train *trains, int train_count, int line_index, const Hold *holds) {
    int i;
    if (line == NULL || (train_count > 0 && trains == NULL) || holds == NULL) {
        return -1;
    }
    for (i = 0; i < train_count; i++) {
        const Hold *hold = &holds[i];
        Train *train = &trains[i];
        int seg;
        int k;
        if (!hold->on || train->line != line_index) {
            continue;
        }
        seg = find_hop(line, hold->hop_a, hold->hop_b);
        if (seg < 0) {
            return -1;
        }
        if (hold->pad) {
            /* The train was on the empty padding segment beside this hop.
               Python keeps it there; the hop itself is only how the pad is named. */
            seg += hold->at_end ? 1 : -1;
            if (line->loop) {
                if (seg < 0) {
                    seg += line->seg_count;
                } else if (seg >= line->seg_count) {
                    seg -= line->seg_count;
                }
            }
            if (seg < 0 || seg >= line->seg_count || line->segs[seg].start_at >= 0) {
                return -1;
            }
            train->seg = seg;
            train->along = 0.0;
            train->forward = hold->forward;
        } else if (hold->at_abs >= 0) {
            /* A dwell at a terminal stays on the arrival hop, facing back,
               because there was no padding segment past it. Python records
               the direction it arrived and advances again on the new list,
               so a station added beyond that terminal puts the train on the
               new padding segment, facing the new station. */
            int post_forward = 0;
            advance_pose(line, seg, !hold->forward, &seg, &post_forward);
            if (seg < 0 || seg >= line->seg_count) {
                return -1;
            }
            train->seg = seg;
            train->forward = post_forward;
            if (line->segs[seg].start_at < 0 || post_forward) {
                train->along = 0.0;
            } else {
                train->along = line->segs[seg].length;
            }
        } else {
            train->seg = seg;
            train->along = hold->along;
            if (train->along < 0.0) {
                train->along = 0.0;
            }
            if (train->along > line->segs[seg].length) {
                train->along = line->segs[seg].length;
            }
            train->forward = hold->forward;
        }
        train->serving = hold->serving;
        train->speed = hold->speed;
        train->progress_ms = hold->progress_ms;
        train->leaving = hold->leaving;
        train->at = -1;
        if (hold->at_abs < 0) {
            continue;
        }
        for (k = 0; k < line->station_count; k++) {
            if (line->stations[k] == hold->at_abs) {
                train->at = k;
                break;
            }
        }
    }
    return 0;
}

int csim_rides_allow(const Csim *world, int line, const int *stations, int count) {
    int t;
    if (world == NULL) {
        return -1;
    }
    /* Mirrors Python's replace_path rule (action_rejection.py): only riders on
       the edited line's trains matter, and only a next stop the new route drops.
       Riders on other lines, or with no next stop, never block the edit. */
    for (t = 0; t < world->train_count; t++) {
        const Train *train = &world->trains[t];
        int r;
        if (train->line != line) {
            continue;
        }
        for (r = 0; r < train->rider_count; r++) {
            const Rider *rider = &train->riders[r];
            if (rider->via_i < 0 || rider->via_i >= rider->via_n) {
                continue;
            }
            if (!station_on_route(stations, count, rider->via[rider->via_i])) {
                return -1;
            }
        }
    }
    return 0;
}

void csim_collapse_rides(Csim *world) {
    int t;
    if (world == NULL) {
        return;
    }
    for (t = 0; t < world->train_count; t++) {
        Train *train = &world->trains[t];
        int r;
        for (r = 0; r < train->rider_count; r++) {
            Rider *rider = &train->riders[r];
            int next;
            if (rider->via_i < 0 || rider->via_i >= rider->via_n) {
                continue;
            }
            next = rider->via[rider->via_i];
            rider->via[0] = next;
            rider->via_n = 1;
            rider->via_i = 0;
        }
    }
}
