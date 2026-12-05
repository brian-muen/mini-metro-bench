#ifndef CSIM_NATIVE_H
#define CSIM_NATIVE_H
#include <stdint.h>
#include "csim.h"

/* Native environment revision 1 is the training world: mm-current-12 rules,
   reset through offers, owned by this library. csim_env.CsimEnv is the
   Python bridge and does not implement the game. */
Csim *csim_native_new(uint64_t seed, char *reason, int reason_n);
/* rules is 12 (the training world) or 13 (12 plus a free train on each new line). */
Csim *csim_native_new_rules(uint64_t seed, int rules, char *reason, int reason_n);
/* Reseed the game RNG and redraw every station that has not opened yet (shape, open
   time, position) from the reset distribution, so a fork cannot see the true future
   map. Opened stations, lines and queued riders are untouched. 0 on success. */
int csim_native_reseed_schedule(Csim *world, uint64_t seed);
void csim_native_bounds(long time_ms, double *bounds);
int csim_native_pending_count(const Csim *world);
int csim_native_demand_at(const Csim *world, int index, int *due, int *station, int *dest);
int csim_native_offer_kind(const Csim *world, int index);
const char *csim_native_error(const Csim *world);
int csim_native_station_total(const Csim *world);
int csim_native_station_plan(const Csim *world, int index,
                             double *x, double *y, int *shape, int *open_step);
/* Native mm9+ asset actions. source_path names the action's path_index;
   train_index is local to that line. Assign/attach permit has_drop=0;
   moves require a target_path and a (hop, at) point. 1 accepted, 0 rejected. */
int csim_native_fleet_act(Csim *world, int kind, int source_path, int train_index,
                         int target_path, int hop, double at, int has_drop,
                         char *reason, int reason_n);
#endif
