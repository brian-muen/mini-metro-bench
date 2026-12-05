/* Rule data ported from london_demand.py at collaborator commit 2178707. */
#include "csim.h"
#include "internal.h"
#include <math.h>
#include <stdio.h>

typedef struct { int origin, hour, mask, destination; double count; } DemandRule;
static const DemandRule schedule[] = {
    {2,7,31,1,1}, {2,16,127,3,1}, {2,11,96,3,.75}, {2,10,127,4,.25},
    {2,14,96,8,.5}, {2,9,96,7,.25}, {2,11,96,5,.25},
    {3,18,127,2,1}, {3,15,96,2,.75}, {3,15,96,7,.25}, {3,9,96,6,.25},
    {1,17,31,2,1}, {1,12,31,3,.5}, {1,10,31,5,.25}, {1,13,31,6,.25},
    {6,9,31,3,.25}, {6,14,31,1,.25}, {5,10,31,1,.5},
    {7,12,31,3,.5}, {7,15,96,2,.5}, {4,4,127,2,.25}, {4,16,127,2,.25},
    {8,8,127,2,.25}, {8,16,127,2,.25}, {8,13,96,2,.5}
};

static int round_even(double value) {
    double base = floor(value), fraction = value - base;
    return (int)(base + (fraction > .5 || (fraction == .5 && fmod(base, 2) != 0)));
}

int csim_native_generate(Csim *w) {
    int day = (int)(w->time_ms / 20000), count = w->station_count;
    if (day == w->generated_day && count == w->generated_count) return 0;
    double cx = 0, cy = 0;
    for (int i = 0; i < count; i++) { cx += w->stations[i].x; cy += w->stations[i].y; }
    if (count) { cx /= count; cy /= count; }
    for (int i = 0; i < count; i++) {
        int previous = w->demand_day[i];
        if (previous == day) continue;
        const Station *s = &w->stations[i];
        double distance = hypot(s->x - cx, s->y - cy);
        double centrality = 1.1 - .6 * (fmin(27, fmax(9, sqrt(distance))) - 9) / 18;
        for (int d = previous < 0 ? day : previous + 1; d <= day; d++) {
            double scale = d < 7 && centrality > 1 ? 1 + (centrality - 1) * sin(d / 7.0) : centrality;
            int weekday = d % 7;
            double tension = 1 + .08 * (.2 * fmin(d / 7, 24) + (weekday < 5 ? .06 * weekday : 0));
            int hours[64], destinations[64], events = 0;
            for (unsigned r = 0; r < sizeof(schedule)/sizeof(schedule[0]); r++) {
                const DemandRule *rule = &schedule[r];
                if (rule->origin != s->shape || !(rule->mask & (1 << weekday))) continue;
                double expected = rule->count * scale * tension;
                int whole = (int)floor(expected);
                whole += csim_rng_unit(&w->rng) < expected - whole;
                for (int p = 0; p < whole; p++) {
                    if (events >= 64) {
                        snprintf(w->native_error, sizeof(w->native_error),
                            "station %d day %d exceeds 64 demand events; increase the native event capacity before using this rule", i, d);
                        return -1;
                    }
                    int hour = rule->hour + 2*p, at = events++;
                    while (at > 0 && hours[at-1] > hour) {
                        hours[at] = hours[at-1]; destinations[at] = destinations[at-1]; at--;
                    }
                    hours[at] = hour; destinations[at] = rule->destination;
                }
            }
            for (int k = 0; k < events; k++) {
                int due = round_even((d * 24.0 + hours[k]) * (20000.0 / 24));
                if (previous < 0 && due < w->time_ms) continue;
                if (csim_queue_passenger(w, due, i, destinations[k]) != 0) {
                    snprintf(w->native_error, sizeof(w->native_error),
                        "native demand queue full at station %d day %d (capacity %d); increase MAX_DEMAND before extending this horizon", i, d, MAX_DEMAND);
                    return -1;
                }
            }
        }
        w->demand_day[i] = day;
    }
    w->generated_day = day; w->generated_count = count;
    return 0;
}

int csim_native_pending_count(const Csim *w) { return w ? w->demand_count : -1; }
int csim_native_demand_at(const Csim *w, int index, int *due, int *station, int *dest) {
    if (!w || index < 0 || index >= w->demand_count) return -1;
    if (due) *due = w->demand_due[index];
    if (station) *station = w->demand_station[index];
    if (dest) *dest = w->demand_dest[index];
    return 0;
}
const char *csim_native_error(const Csim *w) { return w ? w->native_error : "native world is null; reset it first"; }
