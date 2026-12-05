#ifndef CSIM_GRAPH_INTERNAL_H
#define CSIM_GRAPH_INTERNAL_H
#include "csim_graph.h"
#include "internal.h"

enum { GRAPH_SHAPES = 9, GRAPH_STATION = 26, GRAPH_LINE = 15,
       GRAPH_GLOBAL = 14, GRAPH_EDGE = 10, GRAPH_NEAREST = 6,
       GRAPH_CANDIDATE_SLOTS = 5, GRAPH_CANDIDATE_SCALARS = 8 };

typedef struct {
    const Csim *world;
    CsimGraph *graph;
    double bounds[4];
    double scale;
    double xy[MAX_STATIONS][2];
    double distance[MAX_STATIONS][MAX_STATIONS];
    const int *offers;
    int offers_n;
} GraphContext;

void csim_graph_features(GraphContext *context);
void csim_graph_candidates(GraphContext *context);
#endif
