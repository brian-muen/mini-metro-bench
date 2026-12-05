#include "csim.h"
#include "internal.h"

#include <string.h>

/* Station graph and the boarding rule from route_planner / graph_algo.
   A passenger boards this line when it is the first hop of a route to their
   shape, then gets off at the next station of that route. Destination order
   is the game RNG's shuffle when that hook is set, and station index
   otherwise. Equal cost keeps the earlier entry in that order. */

static int on_line(const Line *line, int station) {
    int i;
    for (i = 0; i < line->station_count; i++) {
        if (line->stations[i] == station) {
            return 1;
        }
    }
    return 0;
}

static int shared_line(const Csim *world, int a, int b) {
    int i;
    for (i = 0; i < world->line_count; i++) {
        const Line *line = &world->lines[i];
        if (on_line(line, a) && on_line(line, b)) {
            return i;
        }
    }
    return -1;
}

static int shares_path(const Csim *world, int a, int b) {
    return shared_line(world, a, b) >= 0;
}

static void add_neighbor(int *neighbors, int *count, int station) {
    int i;
    for (i = 0; i < *count; i++) {
        if (neighbors[i] == station) {
            return;
        }
    }
    if (*count < 32) {
        neighbors[(*count)++] = station;
    }
}

static void build_neighbors(const Csim *world, int neighbors[][32], int *degree) {
    int conn[MAX_LINES][MAX_LINE_STATIONS + 1];
    int conn_n[MAX_LINES];
    int lines = 0;
    int root;
    int i;
    memset(degree, 0, (size_t)world->station_count * sizeof(*degree));
    for (i = 0; i < world->line_count; i++) {
        const Line *line = &world->lines[i];
        int k;
        conn_n[lines] = 0;
        for (k = 0; k < line->station_count; k++) {
            conn[lines][conn_n[lines]++] = line->stations[k];
        }
        if (line->loop && line->station_count > 1) {
            conn[lines][conn_n[lines]++] = line->stations[0];
        }
        lines++;
    }
    for (root = 0; root < world->station_count; root++) {
        int c;
        for (c = 0; c < lines; c++) {
            int idx;
            for (idx = 0; idx < conn_n[c]; idx++) {
                if (conn[c][idx] != root) {
                    continue;
                }
                if (idx > 0) {
                    add_neighbor(neighbors[root], &degree[root], conn[c][idx - 1]);
                }
                if (idx + 1 < conn_n[c]) {
                    add_neighbor(neighbors[root], &degree[root], conn[c][idx + 1]);
                }
            }
        }
    }
}

static int bfs(
    const int neighbors[][32],
    const int *degree,
    int start,
    int end,
    int *path,
    int *path_n) {
    int parent[MAX_STATIONS];
    int seen[MAX_STATIONS];
    int queue[MAX_STATIONS];
    int head = 0;
    int tail = 0;
    int stack[MAX_STATIONS];
    int stacked;
    int cursor;
    if (start == end) {
        path[0] = start;
        *path_n = 1;
        return 1;
    }
    memset(parent, -1, sizeof parent);
    memset(seen, 0, sizeof seen);
    seen[start] = 1;
    queue[tail++] = start;
    while (head < tail) {
        int node = queue[head++];
        int n;
        for (n = 0; n < degree[node]; n++) {
            int next = neighbors[node][n];
            if (seen[next]) {
                continue;
            }
            seen[next] = 1;
            parent[next] = node;
            if (next == end) {
                stacked = 0;
                cursor = end;
                while (cursor != start && cursor >= 0 && stacked < MAX_STATIONS) {
                    stack[stacked++] = cursor;
                    cursor = parent[cursor];
                }
                if (cursor != start) {
                    return 0;
                }
                path[0] = start;
                *path_n = 1;
                while (stacked > 0) {
                    path[(*path_n)++] = stack[--stacked];
                }
                return 1;
            }
            queue[tail++] = next;
        }
    }
    return 0;
}

static void reduce_path(const Csim *world, int *path, int *path_n) {
    int drop[MAX_STATIONS];
    int drop_n = 0;
    int i = 0;
    int j = 1;
    int kept[MAX_STATIONS];
    int kept_n;
    int d;
    int p;
    if (*path_n <= 2) {
        return;
    }
    while (j <= *path_n) {
        int share = j < *path_n && shares_path(world, path[i], path[j]);
        if (share) {
            j++;
            continue;
        }
        for (p = i + 1; p < j - 1; p++) {
            if (drop_n < MAX_STATIONS) {
                drop[drop_n++] = path[p];
            }
        }
        i = j - 1;
        j++;
    }
    kept_n = 0;
    for (p = 0; p < *path_n; p++) {
        int remove = 0;
        for (d = 0; d < drop_n; d++) {
            if (drop[d] == path[p]) {
                drop[d] = -1;
                remove = 1;
                break;
            }
        }
        if (!remove) {
            kept[kept_n++] = path[p];
        }
    }
    for (p = 0; p < kept_n; p++) {
        path[p] = kept[p];
    }
    *path_n = kept_n;
}

int csim_plan_on_line(const Csim *world, int station, const Rider *rider, int line) {
    int next;
    if (world == NULL || rider == NULL || rider->via_i >= rider->via_n) {
        return 0;
    }
    next = rider->via[rider->via_i];
    return shared_line(world, station, next) == line;
}

static void destination_order(
    const Csim *world, int shape, int *order, int *count, int commit) {
    int i;
    *count = 0;
    for (i = 0; i < world->station_count; i++) {
        if (world->stations[i].shape == shape) {
            order[(*count)++] = i;
        }
    }
    csim_shuffle((Csim *)world, order, *count, commit);
}

/* line < 0 plans any route and reports a passenger already at their shape.
   line >= 0 keeps only routes whose first hop is that line. */
static int search_route(
    const Csim *world,
    int station,
    int dest_shape,
    int line,
    int commit,
    int *via,
    int *via_n,
    int *arrival) {
    int neighbors[MAX_STATIONS][32];
    int degree[MAX_STATIONS];
    int order[MAX_STATIONS];
    int order_n = 0;
    int best[MAX_STATIONS];
    int best_n = 0;
    int best_hops = 0;
    int best_reduced = 0;
    int found = 0;
    int d;
    *arrival = 0;
    *via_n = 0;
    destination_order(world, dest_shape, order, &order_n, commit);
    build_neighbors(world, neighbors, degree);
    for (d = 0; d < order_n; d++) {
        int path[MAX_STATIONS];
        int path_n = 0;
        int target = order[d];
        int hops;
        int reduced_n;
        int reached = bfs(neighbors, degree, station, target, path, &path_n);
        if (reached && path_n == 1) {
            if (line < 0) {
                *arrival = 1;
                return 0;
            }
            continue;
        }
        if (!reached || path_n <= 1) {
            continue;
        }
        hops = path_n;
        reduce_path(world, path, &path_n);
        reduced_n = path_n;
        if (reduced_n <= 1) {
            continue;
        }
        if (line >= 0 && shared_line(world, station, path[1]) != line) {
            continue;
        }
        if (!found || hops < best_hops ||
            (hops == best_hops && reduced_n < best_reduced)) {
            int k;
            found = 1;
            best_hops = hops;
            best_reduced = reduced_n;
            best_n = reduced_n - 1;
            for (k = 0; k < best_n && k < MAX_STATIONS; k++) {
                best[k] = path[k + 1];
            }
        }
    }
    if (!found) {
        return 0;
    }
    if (best_n > MAX_VIA) {
        best_n = MAX_VIA;
    }
    for (d = 0; d < best_n; d++) {
        via[d] = best[d];
    }
    *via_n = best_n;
    return 1;
}

int csim_wants_board(
    const Csim *world,
    int station,
    const Rider *rider,
    int line,
    int *via,
    int *via_n,
    int *keep,
    int commit) {
    int arrival = 0;
    if (world == NULL || rider == NULL || via == NULL || via_n == NULL || keep == NULL) {
        return 0;
    }
    *keep = 0;
    *via_n = 0;
    if (line < 0 || line >= world->line_count) {
        return 0;
    }
    if (csim_plan_on_line(world, station, rider, line)) {
        *keep = 1;
        return 1;
    }
    return search_route(
        world, station, rider->dest, line, commit, via, via_n, &arrival);
}

static void remove_waiter(Station *slot, int index) {
    memmove(
        &slot->queue[index],
        &slot->queue[index + 1],
        (size_t)(slot->queue_count - index - 1) * sizeof(slot->queue[0]));
    slot->queue_count--;
}

static void plan_waiting(Csim *world, int force) {
    int s;
    for (s = 0; s < world->station_count; s++) {
        Station *slot = &world->stations[s];
        int i = 0;
        while (i < slot->queue_count) {
            Rider *rider = &slot->queue[i];
            int via[MAX_VIA];
            int via_n = 0;
            int arrival = 0;
            int k;
            /* via_n < 0 is an empty plan. Python keeps next_path unset, so
               the bulk planner shuffles that passenger again every tick. */
            if (!force && rider->via_n > 0) {
                i++;
                continue;
            }
            if (!search_route(world, s, rider->dest, -1, 1, via, &via_n, &arrival)) {
                if (arrival) {
                    remove_waiter(slot, i);
                    continue;
                }
                if (force) {
                    rider->via_n = -1;
                    rider->via_i = 0;
                }
                i++;
                continue;
            }
            rider->via_n = via_n;
            rider->via_i = 0;
            for (k = 0; k < via_n; k++) {
                rider->via[k] = via[k];
            }
            i++;
        }
    }
}

void csim_plan_waiting(Csim *world) {
    if (world == NULL) {
        return;
    }
    plan_waiting(world, 0);
}

void csim_replan_waiting(Csim *world) {
    if (world == NULL) {
        return;
    }
    plan_waiting(world, 1);
}

int csim_store_plan(Csim *world, int station, Rider *rider) {
    int via[MAX_VIA];
    int via_n = 0;
    int arrival = 0;
    int k;
    if (world == NULL || rider == NULL) {
        return 0;
    }
    if (!search_route(world, station, rider->dest, -1, 1, via, &via_n, &arrival)) {
        if (arrival) {
            return 1;
        }
        rider->via_n = -1;
        rider->via_i = 0;
        return 0;
    }
    rider->via_n = via_n;
    rider->via_i = 0;
    for (k = 0; k < via_n; k++) {
        rider->via[k] = via[k];
    }
    return 0;
}
