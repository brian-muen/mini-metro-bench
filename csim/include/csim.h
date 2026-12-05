#ifndef CSIM_H
#define CSIM_H

/* One tick of travel when the train is heading for its top speed.
   Same arithmetic as entity.path._full_speed_travel. */
void csim_full_speed_travel(
    double speed,
    double max_speed,
    double acceleration_per_ms,
    double deceleration_per_ms,
    int dt_ms,
    double *new_speed,
    double *travel);

/* A small metro: stations, one polyline per line, trains, passengers.
   London train numbers (0.130 per ms, 6 seats, 500 ms a passenger) and the
   overcrowding rule (more than 6 waiting, 45 s). Not the Python object graph. */
typedef struct Csim Csim;

Csim *csim_new(void);
Csim *csim_clone(const Csim *world);
void csim_reseed(Csim *world, unsigned long long seed);
void csim_free(Csim *world);

/* shape is ShapeType's number (RECT 1 ... WEDGE 8). Returns the index, or -1. */
int csim_add_station(Csim *world, double x, double y, int shape);
/* A station that opens once time_ms * 60 / 1000 reaches step. Not active yet. */
int csim_schedule_station(Csim *world, double x, double y, int shape, int step);

/* Legacy raw-world fixture construction: stations in ride order, then the driven
   polyline (shared joints once). Returns the line index, or -1. Native-rule worlds
   reject this bypass; create configured routes with csim_act(CSIM_CREATE). */
int csim_add_line(
    Csim *world,
    const int *stations,
    int station_count,
    const double *xy,
    int point_count);

/* A train at the first station of the line, full speed, not yet dwelling.
   Returns the train index, or -1. */
int csim_add_train(Csim *world, int line);

/* A waiting passenger. dest_shape uses the same numbers as csim_add_station.
   Returns 0, or -1 when the station or the pool cannot take one. */
int csim_add_passenger(Csim *world, int station, int dest_shape);

void csim_tick(Csim *world, int dt_ms);

int csim_deliveries(const Csim *world);
int csim_game_over(const Csim *world);
int csim_waiting(const Csim *world, int station);
long csim_time_ms(const Csim *world);

/* Caps read from the Python preset. per_line 0 means no per-line cap. */
void csim_configure(
    Csim *world, int unlocked, int max_lines, int locomotives, int per_line);

enum {
    CSIM_NOOP = 0,
    CSIM_CREATE = 1,
    CSIM_REPLACE = 2,
    CSIM_REMOVE = 3,
    CSIM_ASSIGN = 4,
    CSIM_UNASSIGN = 5,
    CSIM_CHOOSE = 6,
    CSIM_INTERCHANGE = 7,
    CSIM_CANCEL = 8,
    CSIM_ATTACH = 9,
    CSIM_DETACH = 10,
    CSIM_MOVE_TRAIN = 11,
    CSIM_MOVE_CARRIAGE = 12
};

/* 1 accepted, 0 rejected. reason always receives a sentence when reason_n > 0.
   A rejection leaves the world unchanged. Time is not advanced. */
int csim_act(
    Csim *world,
    int kind,
    const int *stations,
    int station_count,
    int path_index,
    int loop,
    char *reason,
    int reason_n);

int csim_station_count(const Csim *world);
int csim_station_at(
    const Csim *world,
    int index,
    double *x,
    double *y,
    int *shape,
    int *waiting,
    int *crowd_ms);
int csim_line_count(const Csim *world);
int csim_line_at(
    const Csim *world,
    int index,
    int *stations,
    int capacity,
    int *count,
    int *loop,
    int *trains,
    int *riders);
void csim_fleet_at(
    const Csim *world,
    int *total,
    int *available,
    int *per_line,
    int *unlocked,
    int *max_lines);

/* A passenger who appears once time_ms reaches due_ms. 0, or -1. */
int csim_queue_passenger(Csim *world, int due_ms, int station, int dest);
void csim_set_week_steps(Csim *world, int steps);
int csim_week_pending(const Csim *world);
int csim_week_index(const Csim *world);
void csim_add_locomotive(Csim *world);
void csim_add_carriage(Csim *world);
void csim_unlock_line(Csim *world);
void csim_bank_interchange(Csim *world);

/* Run the 17/17/16 ms cadence. *budget_ms is what is left. *step_index advances.
   0 finished the budget, 1 game over, 2 week hold, 3 a station opened, -1 bad. */
int csim_coast(Csim *world, int *budget_ms, int *step_index);

int csim_train_count(const Csim *world);
int csim_train_at(
    const Csim *world, int index, int *line, int *riders, int *leaving, int *carriages);
int csim_train_position(const Csim *world, int train_index, double *x, double *y);
int csim_station_interchange(const Csim *world, int index);
void csim_resources(
    const Csim *world, int *carriages, int *interchanges, int *pending, int *week_index);
/* dest 0 counts every waiting passenger. */
int csim_queue_count(const Csim *world, int station, int dest);

/* Where this train's riders would get off if its line were removed now. */
int csim_train_alight(const Csim *world, int train);

/* London demand is generated when the day or the open-station count changes,
   and destination ties are shuffled with the game's RNG. commit 0 draws on
   the preview copy begun by the preview hook; commit 1 draws on the game. */
typedef void (*CsimGenerateFn)(Csim *world);
typedef void (*CsimShuffleFn)(Csim *world, int *indices, int count, int commit);
typedef void (*CsimPreviewFn)(Csim *world, int begin);
void csim_set_demand_hooks(
    CsimGenerateFn generate, CsimShuffleFn shuffle, CsimPreviewFn preview);

#endif
