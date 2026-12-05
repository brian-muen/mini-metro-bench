#include "graph_internal.h"
#include <math.h>

/* Exact EDIT_KINDS order: create, extend, insert, drop, close, open, remove,
   assign, unassign, cancel, attach, detach, choose, interchange, wait, move_train. */
static void candidate(GraphContext *c, int kind, int line, int station, int other,
                      int position, int end, int offer) {
    CsimGraph *g = c->graph;
    int i = g->candidates_n++;
    int64_t *edit = g->edits + 7*i;
    edit[0] = kind; edit[1] = line; edit[2] = station; edit[3] = other;
    edit[4] = position; edit[5] = end; edit[6] = offer;
    g->candidate_kind[i] = kind;
    g->candidate_offer[i] = kind == 12 ? c->offers[offer] : -1;
    int a = -1, b = -1, target = station;
    const Line *route = line < 0 ? NULL : &c->world->lines[line];
    if (kind == 0) { a = station; target = other; }
    else if (kind == 1) a = route->stations[end == 0 ? 0 : route->station_count-1];
    else if (kind == 2) {
        a = route->stations[position-1]; b = route->stations[position % route->station_count];
    } else if (kind == 3) {
        target = route->stations[position];
        if (position > 0 || route->loop) a = route->stations[(position+route->station_count-1) % route->station_count];
        if (position < route->station_count-1 || route->loop) b = route->stations[(position+1) % route->station_count];
    } else if (kind == 4 || kind == 5) {
        a = route->stations[0]; b = route->stations[route->station_count-1];
    }
    int64_t *slots = g->candidate_slots + GRAPH_CANDIDATE_SLOTS*i;
    slots[0] = line; slots[1] = a; slots[2] = b; slots[3] = target; slots[4] = -1;
    double da = a >= 0 && target >= 0 ? c->distance[a][target] : 0;
    double db = b >= 0 && target >= 0 ? c->distance[b][target] : 0;
    double dab = a >= 0 && b >= 0 ? c->distance[a][b] : 0;
    float *scalars = g->candidate_scalars + GRAPH_CANDIDATE_SCALARS*i;
    scalars[0] = (float)da; scalars[1] = (float)db; scalars[2] = (float)dab;
    scalars[3] = (float)(b >= 0 && target >= 0 ? da + db - dab : 0);
    scalars[4] = 0.0f; scalars[5] = 0.0f; scalars[6] = 0.0f; scalars[7] = 0.0f;
}

static void emit_train_moves(GraphContext *c, const int *line_trains) {
    const Csim *w = c->world;
    CsimGraph *g = c->graph;
    int s_count = w->station_count;
    int l_count = w->line_count;
    double x0 = c->bounds[0], y0 = c->bounds[1], inv_scale = 1.0 / c->scale;
    for (int line = 0; line < l_count; line++) {
        int local_k = 0;
        for (int t_idx = 0; t_idx < w->train_count; t_idx++) {
            const Train *t = &w->trains[t_idx];
            if (t->line != line) continue;
            int k = local_k++;
            if (t->leaving) continue;
            double tx = 0.0, ty = 0.0;
            int has_pos = csim_train_position(w, t_idx, &tx, &ty);
            double nx = (tx - x0) * inv_scale;
            double ny = (ty - y0) * inv_scale;
            float train_dist[MAX_STATIONS];
            if (has_pos) {
                for (int s = 0; s < s_count; s++)
                    train_dist[s] = (float)hypot(nx - c->xy[s][0], ny - c->xy[s][1]);
            } else {
                for (int s = 0; s < s_count; s++) train_dist[s] = 0.0f;
            }
            int cap = csim_seats(t);
            float load = (float)((double)t->rider_count / (double)(cap > 0 ? cap : 1));
            float carriages = (float)((double)t->carriages / 4.0);
            for (int to_line = 0; to_line < l_count; to_line++) {
                if (to_line != line && w->per_line > 0 && line_trains[to_line] >= w->per_line)
                    continue;
                const Line *dst = &w->lines[to_line];
                int n = dst->station_count;
                int hops = n - (dst->loop ? 0 : 1);
                float same_line = to_line == line ? 1.0f : 0.0f;
                for (int h = 0; h < hops; h++) {
                    int a = dst->stations[h];
                    int b = dst->stations[(h + 1) % n];
                    float dab = (float)c->distance[a][b];
                    /* drop_i = 0: at = 0.1 -> target = a; drop_i = 1: at = 0.9 -> target = b */
                    int i0 = g->candidates_n++;
                    int64_t *e0 = g->edits + 7*i0;
                    e0[0] = 15; e0[1] = line; e0[2] = k; e0[3] = to_line; e0[4] = h; e0[5] = 0; e0[6] = -1;
                    g->candidate_kind[i0] = 15;
                    g->candidate_offer[i0] = -1;
                    int64_t *sl0 = g->candidate_slots + GRAPH_CANDIDATE_SLOTS*i0;
                    sl0[0] = to_line; sl0[1] = a; sl0[2] = b; sl0[3] = a; sl0[4] = line;
                    float *sc0 = g->candidate_scalars + GRAPH_CANDIDATE_SCALARS*i0;
                    sc0[0] = 0.0f; sc0[1] = dab; sc0[2] = dab; sc0[3] = 0.0f;
                    sc0[4] = load; sc0[5] = carriages; sc0[6] = train_dist[a]; sc0[7] = same_line;

                    int i1 = g->candidates_n++;
                    int64_t *e1 = g->edits + 7*i1;
                    e1[0] = 15; e1[1] = line; e1[2] = k; e1[3] = to_line; e1[4] = h; e1[5] = 1; e1[6] = -1;
                    g->candidate_kind[i1] = 15;
                    g->candidate_offer[i1] = -1;
                    int64_t *sl1 = g->candidate_slots + GRAPH_CANDIDATE_SLOTS*i1;
                    sl1[0] = to_line; sl1[1] = a; sl1[2] = b; sl1[3] = b; sl1[4] = line;
                    float *sc1 = g->candidate_scalars + GRAPH_CANDIDATE_SCALARS*i1;
                    sc1[0] = dab; sc1[1] = 0.0f; sc1[2] = dab; sc1[3] = 0.0f;
                    sc1[4] = load; sc1[5] = carriages; sc1[6] = train_dist[b]; sc1[7] = same_line;
                }
            }
        }
    }
}

void csim_graph_candidates(GraphContext *c) {
    const Csim *w = c->world;
    int drop_points = w->native_rules >= 9;
    int to_toolbar = !drop_points;
    int line_trains[MAX_LINES] = {0};
    if (w->line_count < w->unlocked_lines)
        for (int a = 0; a < w->station_count; a++) for (int b = 0; b < w->station_count; b++)
            if (a != b) candidate(c, 0, -1, a, b, -1, -1, -1);
    for (int i = 0; i < w->line_count; i++) {
        const Line *line = &w->lines[i];
        int absent[MAX_STATIONS] = {0};
        for (int s = 0; s < w->station_count; s++) absent[s] = 1;
        for (int k = 0; k < line->station_count; k++) absent[line->stations[k]] = 0;
        if (!line->loop) for (int end = 0; end < 2; end++) for (int s = 0; s < w->station_count; s++)
            if (absent[s]) candidate(c, 1, i, s, -1, -1, end, -1);
        int last = line->station_count - (line->loop ? 0 : 1);
        for (int p = 1; p <= last; p++) for (int s = 0; s < w->station_count; s++)
            if (absent[s]) candidate(c, 2, i, s, -1, p, -1, -1);
        if (line->station_count > 2) for (int p = 0; p < line->station_count; p++)
            candidate(c, 3, i, -1, -1, p, -1, -1);
        candidate(c, line->loop ? 5 : 4, i, -1, -1, -1, -1, -1);
        candidate(c, 6, i, -1, -1, -1, -1, -1);
        int trains = 0, staying = 0, leaving = 0, carriages = 0;
        for (int k = 0; k < w->train_count; k++) {
            const Train *t = &w->trains[k];
            if (t->line != i) continue;
            trains++; staying += !t->leaving; leaving += !!t->leaving; carriages += t->carriages;
        }
        line_trains[i] = trains;
        if (csim_spare_locomotives(w) > 0 && (!w->per_line || trains < w->per_line))
            candidate(c, 7, i, -1, -1, -1, -1, -1);
        if (staying && to_toolbar) candidate(c, 8, i, -1, -1, -1, -1, -1);
        if (leaving && to_toolbar) candidate(c, 9, i, -1, -1, -1, -1, -1);
        if (w->carriages > 0 && staying) candidate(c, 10, i, -1, -1, -1, -1, -1);
        if (carriages && to_toolbar) candidate(c, 11, i, -1, -1, -1, -1, -1);
    }
    if (drop_points) emit_train_moves(c, line_trains);
    if (w->week_pending) for (int i = 0; i < c->offers_n; i++) candidate(c, 12, -1, -1, -1, -1, -1, i);
    if (w->interchange_inventory > 0) for (int s = 0; s < w->station_count; s++)
        if (!w->stations[s].interchange) candidate(c, 13, -1, s, -1, -1, -1, -1);
    candidate(c, 14, -1, -1, -1, -1, -1, -1);
}
