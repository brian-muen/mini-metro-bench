/* C-world -> the existing ragged graph, with no Python observation round trip. */
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include "graph_internal.h"

void csim_graph_free(CsimGraph *g) {
    if (!g) return;
    free(g->stations); free(g->lines); free(g->global_features);
    free(g->edge_features); free(g->candidate_scalars);
    free(g->edge_index); free(g->membership); free(g->candidate_kind);
    free(g->candidate_slots); free(g->candidate_offer); free(g->edits);
    free(g);
}

CsimGraph *csim_graph_new(const Csim *w, const double *bounds,
                          const int *offers, int offers_n, char *reason, int reason_n) {
#define FAIL(...) do { \
    if (reason && reason_n > 0) snprintf(reason, (size_t)reason_n, __VA_ARGS__); \
    return NULL; \
} while (0)
    if (!w || !bounds || w->station_count < 1 || offers_n < 0 || offers_n > 5 ||
        (offers_n && !offers)) FAIL("C graph needs a nonempty city and 0..5 offer codes; got city %p, offers_n %d", (const void *)w, offers_n);
    for (int i = 0; i < w->station_count; i++) {
        const Station *s = &w->stations[i];
        if (s->shape < 1 || s->shape >= GRAPH_SHAPES)
            FAIL("station %d shape %d is outside 1..8; use a policy-supported shape", i, s->shape);
        for (int k = 0; k < s->queue_count; k++)
            if (s->queue[k].dest < 1 || s->queue[k].dest >= GRAPH_SHAPES)
                FAIL("station %d passenger %d destination %d is outside 1..8; use a policy-supported destination", i, k, s->queue[k].dest);
    }
    for (int i = 0; i < 4; i++) if (!isfinite(bounds[i])) FAIL("placement bound %d is non-finite; use four finite ordered bounds", i);
    if (bounds[2] < bounds[0] || bounds[3] < bounds[1]) FAIL("placement bounds are reversed; x1/y1 must be at least x0/y0");
    for (int i = 0; i < offers_n; i++) if (offers[i] < 0 || offers[i] >= 5) FAIL("offer %d code %d is outside 0..4; use the policy offer-kind codes", i, offers[i]);
    CsimGraph *g = calloc(1, sizeof(*g));
    if (!g) FAIL("cannot allocate C graph snapshot; free memory and retry");
    int s = w->station_count, l = w->line_count;
    /* Size from the actual topology, not a station-cap rectangle. No candidate
       pruning: reserve every route edit, fleet choices, move_train, offers and wait. */
    int drop_points = w->native_rules >= 9;
    int candidates = (l < w->unlocked_lines ? s * (s-1) : 0)+s+offers_n+1;
    int edges = s*GRAPH_NEAREST, members = 0;
    int line_trains[MAX_LINES] = {0}, movable_trains[MAX_LINES] = {0};
    for (int k = 0; k < w->train_count; k++) {
        int ln = w->trains[k].line;
        if (ln >= 0 && ln < l) {
            line_trains[ln]++;
            if (!w->trains[k].leaving) movable_trains[ln]++;
        }
    }
    for (int i = 0; i < l; i++) {
        const Line *line = &w->lines[i];
        int n = line->station_count, absent = s-n;
        int hops = n-1+line->loop;
        candidates += ((!line->loop ? 2 : 0)+hops)*absent+(n > 2 ? n : 0)+7;
        edges += 2*hops;
        members += n;
    }
    if (drop_points) {
        for (int i = 0; i < l; i++) {
            if (!movable_trains[i]) continue;
            int dest_hops = 0;
            for (int j = 0; j < l; j++) {
                if (j != i && w->per_line > 0 && line_trains[j] >= w->per_line) continue;
                const Line *dst = &w->lines[j];
                dest_hops += dst->station_count - 1 + dst->loop;
            }
            candidates += movable_trains[i] * dest_hops * 2;
        }
    }
#define ALLOC(field, count) \
    g->field = calloc((size_t)((count) > 0 ? (count) : 1), sizeof(*g->field)); \
    if (!g->field) { csim_graph_free(g); FAIL("cannot allocate C graph " #field "; free memory and retry"); }
    ALLOC(stations, s * GRAPH_STATION)
    ALLOC(lines, l * GRAPH_LINE)
    ALLOC(global_features, GRAPH_GLOBAL)
    ALLOC(edge_features, edges * GRAPH_EDGE)
    ALLOC(edge_index, edges * 2)
    ALLOC(membership, members * 2)
    ALLOC(candidate_kind, candidates)
    ALLOC(candidate_slots, candidates * GRAPH_CANDIDATE_SLOTS)
    ALLOC(candidate_scalars, candidates * GRAPH_CANDIDATE_SCALARS)
    ALLOC(candidate_offer, candidates)
    ALLOC(edits, candidates * 7)
#undef ALLOC
    g->stations_n = s; g->lines_n = l;
    double scale = fmax(fmax(bounds[2] - bounds[0], bounds[3] - bounds[1]), 1.0);
    GraphContext context = {
        .world=w, .graph=g,
        .bounds={bounds[0], bounds[1], bounds[2], bounds[3]},
        .scale=scale,
        .offers=offers, .offers_n=offers_n
    };
    for (int i = 0; i < s; i++) {
        context.xy[i][0] = (w->stations[i].x - bounds[0]) / scale;
        context.xy[i][1] = (w->stations[i].y - bounds[1]) / scale;
    }
    for (int i = 0; i < s; i++) for (int j = 0; j < s; j++)
        context.distance[i][j] = hypot(context.xy[i][0] - context.xy[j][0],
                                       context.xy[i][1] - context.xy[j][1]);
    csim_graph_features(&context);
    csim_graph_candidates(&context);
    if (reason && reason_n > 0) reason[0] = '\0';
    return g;
#undef FAIL
}
