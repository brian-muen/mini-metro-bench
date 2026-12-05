#ifndef CSIM_INTERNAL_H
#define CSIM_INTERNAL_H

#include <stddef.h>
#include "rng.h"

enum {
    MAX_STATIONS = 128,
    MAX_LINES = 8,
    MAX_LINE_STATIONS = MAX_STATIONS,
    MAX_POINTS = 1024,
    MAX_SEGS = 2 * MAX_LINE_STATIONS,
    MAX_DEMAND = 8192,
    SPAWN_CAP = 18,
    CAPACITY = 6,
    BOARD_MS = 500,
    CROWD_LIMIT_MS = 45000,
    CROWD_MORE_THAN = 6,
    STATION_CAPACITY = 12,
    INTERCHANGE_CAPACITY = 36,
    LANE_MIN_LEG = 16,
    LANE_SETBACK = 40,
    MAX_VIA = 32
};

#define CSIM_MAX_SPEED 0.130
#define CSIM_ACCEL (55.0 / 1000000.0)
#define CSIM_DECEL (110.0 / 1000000.0)

typedef struct {
    int dest;
    int via[MAX_VIA];
    int via_n;
    int via_i;
    uint64_t id;
} Rider;

typedef struct {
    double x, y;
    int shape;
    Rider *queue;
    int queue_count, queue_capacity;
    int crowd_ms;
    int crowd_active, crowd_grace_ms;
    int open_step;
    int interchange;
} Station;

/* One driven piece of a line: a hop between two stations, or the padding
   Python inserts between hops. start_at/end_at are indexes into Line.stations,
   or -1 on padding. */
typedef struct {
    double length;
    int start_at;
    int end_at;
    int point_first, point_last;
    int crossing_start, crossing_count;
} Seg;

typedef struct {
    uint64_t id;
    int stations[MAX_LINE_STATIONS];
    int station_count;
    int loop;
    double sx[MAX_POINTS];
    double sy[MAX_POINTS];
    int point_count;
    double arc[MAX_LINE_STATIONS];
    double length;
    Seg segs[MAX_SEGS];
    int seg_count;
    /* Configured mm12 hops; rebuilt only when topology changes. */
    double corner_x[MAX_LINE_STATIONS], corner_y[MAX_LINE_STATIONS];
    unsigned char has_corner[MAX_LINE_STATIONS], forced_stop[MAX_LINE_STATIONS];
    int tunnels;
} Line;

typedef struct {
    uint64_t id;
    int line;
    int forward;
    int seg;
    double along;
    double dist;
    double speed;
    int at;
    Rider *riders;
    int rider_count, rider_capacity;
    int unload_left;
    int board_left;
    int progress_ms;
    uint64_t pace_id;
    int serving;
    int leaving;
    int carriages;
    uint64_t relocation_line, carriage_target;
    uint64_t service_order;
    int relocation_hop;
    double relocation_at;
} Train;

typedef struct {
    int line, segment;
    double distance;
} CsimCrossing;
typedef struct NativeRouting NativeRouting;
typedef struct HeldRoute HeldRoute;

struct Csim {
    Station stations[MAX_STATIONS];
    int station_count;
    int station_total;
    Line lines[MAX_LINES];
    int line_count;
    Train *trains;
    int train_count, train_capacity;
    int deliveries;
    int game_over;
    long time_ms;
    int unlocked_lines;
    int max_lines;
    int locomotives;
    int per_line;
    int carriages;
    int interchange_inventory;
    int week_steps;
    int week_pending;
    int demand_due[MAX_DEMAND];
    int demand_station[MAX_DEMAND];
    int demand_dest[MAX_DEMAND];
    int demand_count;
    uint64_t next_rider_id;
    uint64_t next_train_id, next_line_id;
    uint64_t next_train_order;
    /* Day and open-station count already handed to the demand hook. */
    int generated_day;
    int generated_count;
    int native_rules;
    int tunnels;
    int demand_day[MAX_STATIONS];
    CsimRng rng, offer_rng, preview_rng;
    int preview_active;
    int offers[2], offers_n, tunnels_used;
    char native_error[192];
    long native_checked_hour;
    int native_hour_initialized, native_overcrowded_station;
    CsimCrossing *crossings;
    int crossing_count, crossings_dirty;
    NativeRouting *routing;
    uint64_t routing_epoch;
    HeldRoute *held;
    int held_count;
    int *service_indices;
    int service_capacity, service_count;
    uint64_t service_epoch;
};

void csim_native_age(Csim *world, int dt_ms);
void csim_native_week_grace(Csim *world);
int csim_native_geometry(const Csim *world, int index, const int *stations,
                         int count, int loop, Line *out);
int csim_polygon_entries(const double (*polygon)[2], int count,
                         double ax, double ay, double bx, double by);
int csim_native_water_entries(double ax, double ay, double bx, double by);
int csim_native_headway(const Csim *world, const Train *train);
double csim_native_speed_cap(Csim *world, const Train *train);
int csim_native_first_leg(Csim *world, int station, int shape, int riding, int *next_station);
int csim_native_boarder(Csim *world, const Train *train, int station);
int csim_native_boarder_plan(Csim *world, const Train *train, int station, int *alight);
int csim_native_leaves(Csim *world, const Train *train, int station, const Rider *rider);
int csim_native_generate(Csim *world);
void csim_native_week(Csim *world);
int csim_native_choose(Csim *world, int index);
void csim_spawn_due(Csim *world);
void csim_note_week(Csim *world, long old_steps);
int csim_seats(const Train *train);
int csim_queue_reserve(Csim *world, Station *station, int needed);
int csim_train_reserve(Csim *world, Train *train, int needed);
int csim_trains_reserve(Csim *world, int needed);
int csim_train_clone(Csim *world, Train *copy, const Train *source);
int csim_native_remove(Csim *world, int line, char *reason, int reason_n);
int csim_native_alight(Csim *world, Train *train, int station);
void csim_native_held_tick(Csim *world, int dt_ms);
void csim_native_held_free(Csim *world);
int csim_native_held_clone(Csim *copy, const Csim *source);
int csim_spare_locomotives(const Csim *world);
void csim_move_held(Csim *world, Train *train, const Line *line, int dt_ms);
int csim_native_fleet_arrivals(const Csim *world, uint64_t line);
void csim_native_settle_trains(Csim *world);
void csim_native_settle_carriages(Csim *world);
int csim_native_release_held(Csim *world, Train *train);
void csim_native_serve_all(Csim *world, int dt_ms);

int csim_place_line(Csim *world, int index, const int *stations, int count, int loop);
void csim_take_line(Csim *world, int index);
int csim_enqueue(Csim *world, Station *slot, int dest);
void csim_drain_leaving(Csim *world);
int csim_build_lane_points(
    const double *x,
    const double *y,
    int count,
    int loop,
    double *xy,
    int cap,
    int *out_count);
int csim_build_segments(Line *line);
int csim_plan_on_line(const Csim *world, int station, const Rider *rider, int line);
int csim_wants_board(
    const Csim *world,
    int station,
    const Rider *rider,
    int line,
    int *via,
    int *via_n,
    int *keep,
    int commit);
void csim_plan_waiting(Csim *world);
void csim_replan_waiting(Csim *world);
/* 1 when the passenger is already at their shape and must not join the queue. */
int csim_store_plan(Csim *world, int station, Rider *rider);
typedef struct {
    int on;
    int hop_a;
    int hop_b;
    double along;
    int at_end;
    int pad;
    int forward;
    int at_abs;
    int serving;
    double speed;
    int progress_ms;
    int leaving;
} Hold;

int csim_capture_holds(
    const Csim *world,
    int line,
    const int *stations,
    int count,
    int loop,
    Hold *holds);
int csim_restore_holds(Line *line, Train *trains, int train_count, int line_index, const Hold *holds);
int csim_rides_allow(const Csim *world, int line, const int *stations, int count);
void csim_collapse_rides(Csim *world);
void csim_note_generate(Csim *world);
void csim_shuffle(Csim *world, int *indices, int count, int commit);
void csim_preview(Csim *world, int begin);
void csim_move_train(Csim *world, Train *train, int dt_ms);
void csim_serve_train(Csim *world, Train *train, int dt_ms);
int csim_train_alight_station(const Csim *world, int train);
int csim_trains_on(const Csim *world, int line);
int csim_unassign_one(Csim *world, int line);

#endif
