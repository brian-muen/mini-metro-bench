#ifndef CSIM_GRAPH_H
#define CSIM_GRAPH_H

#include <stdint.h>
#include "csim.h"

/* Policy layout version 3, matching rl/graph.py (5 candidate slots, 8 candidate
   scalars, move_train edits under drop-point rules). All arrays are owned by this
   snapshot, never by the live world. Indices are signed 64-bit. */
typedef struct {
    int stations_n, lines_n, edges_n, membership_n, candidates_n;
    float *stations, *lines, *global_features, *edge_features, *candidate_scalars;
    int64_t *edge_index, *membership, *candidate_kind, *candidate_slots;
    int64_t *candidate_offer, *edits;
} CsimGraph;

/* bounds is London's current placement window. Offers are policy kind codes in
   offer-index order; Python owns weekly offer generation, not graph building. */
CsimGraph *csim_graph_new(const Csim *world, const double *bounds,
                          const int *offers, int offers_n, char *reason, int reason_n);
void csim_graph_free(CsimGraph *graph);

#endif
