#include "graph_internal.h"

static void edge(GraphContext *c, int a, int b, int line) {
    CsimGraph *g = c->graph;
    int n = g->edges_n++;
    g->edge_index[2*n] = a; g->edge_index[2*n+1] = b;
    float *row = g->edge_features + n * GRAPH_EDGE;
    row[0] = line >= 0; row[1] = c->distance[a][b];
    if (line >= 0) row[2 + line] = 1;
}

void csim_graph_features(GraphContext *c) {
    const Csim *w = c->world;
    CsimGraph *g = c->graph;
    int served[MAX_STATIONS] = {0}, ends[MAX_STATIONS] = {0};
    for (int i = 0; i < w->line_count; i++) {
        const Line *line = &w->lines[i];
        for (int k = 0; k < line->station_count; k++) {
            int station = line->stations[k], m = g->membership_n++;
            served[station]++;
            g->membership[2*m] = station; g->membership[2*m+1] = i;
        }
        if (!line->loop) {
            ends[line->stations[0]]++; ends[line->stations[line->station_count-1]]++;
        }
        int trains = 0, carriages = 0, riders = 0, leaving = 0;
        for (int k = 0; k < w->train_count; k++) {
            const Train *t = &w->trains[k];
            if (t->line != i) continue;
            trains++; carriages += t->carriages; riders += t->rider_count;
            leaving += t->leaving != 0;
        }
        float *row = g->lines + i * GRAPH_LINE;
        int capacity = CAPACITY * (trains + carriages);
        row[0] = line->loop != 0; row[1] = line->station_count / 16.0;
        row[2] = trains / 4.0; row[3] = carriages / 4.0;
        row[4] = (double)riders / (capacity ? capacity : 1);
        row[5] = leaving / 4.0; row[6] = !trains; row[7+i] = 1;
        int hops = line->station_count - (line->loop ? 0 : 1);
        for (int k = 0; k < hops; k++) {
            int a = line->stations[k], b = line->stations[(k+1) % line->station_count];
            edge(c, a, b, i); edge(c, b, a, i);
        }
    }
    for (int i = 0; i < w->station_count; i++) {
        const Station *station = &w->stations[i];
        float *row = g->stations + i * GRAPH_STATION;
        row[0] = c->xy[i][0]; row[1] = c->xy[i][1];
        row[2] = station->queue_count / 6.0; row[3] = station->crowd_ms / 45000.0;
        row[4] = station->interchange != 0; row[5] = served[i] / 8.0;
        row[6] = served[i] == 0; row[7] = ends[i] / 2.0;
        row[8 + station->shape] = 1;
        double waiting[GRAPH_SHAPES] = {0};
        for (int k = 0; k < station->queue_count; k++) waiting[station->queue[k].dest] += 1.0 / 6.0;
        for (int k = 0; k < GRAPH_SHAPES; k++) row[17+k] = waiting[k];
        /* Stable nearest order, including ties in station-index order. */
        int order[MAX_STATIONS], count = 0;
        for (int j = 0; j < w->station_count; j++) {
            if (i == j) continue;
            int at = count++;
            while (at > 0 && c->distance[i][order[at-1]] > c->distance[i][j]) {
                order[at] = order[at-1]; at--;
            }
            order[at] = j;
        }
        for (int k = 0; k < count && k < GRAPH_NEAREST; k++) edge(c, order[k], i, -1);
    }
    float *global = g->global_features;
    global[0] = w->time_ms / 600000.0; global[1] = csim_week_index(w) / 10.0;
    global[2] = w->week_pending != 0;
    global[3] = csim_spare_locomotives(w) / 4.0;
    global[4] = w->carriages / 4.0;
    global[5] = (w->unlocked_lines - w->line_count) / 8.0;
    global[6] = w->interchange_inventory / 2.0;
    global[7] = w->station_count / 64.0; global[8] = w->game_over != 0;
    if (w->week_pending) for (int k = 0; k < c->offers_n; k++) global[9+c->offers[k]] = 1;
}
