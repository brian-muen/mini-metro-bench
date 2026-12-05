#include "csim_native.h"
#include "internal.h"
#include "native_city_data.h"
#include <math.h>
#include <stdio.h>

static int round_even(double value) {
    double base = floor(value), fraction = value - base;
    return (int)(base + (fraction > 0.5 || (fraction == 0.5 && fmod(base, 2.0) != 0)));
}

void csim_native_bounds(long time_ms, double *bounds) {
    double t = fmin(1.0, fmax(0.0, ((double)time_ms / 1000.0 - 20.0) / 1380.0));
    double pi = acos(-1.0);
    double early = 1.2 - 0.7 * (1 - cos(pi * pow(t, 0.58))) / 2;
    double late = 1.2 - 0.7 * (1 - cos(pi * pow(t, 0.375))) / 2;
    double scale = early + (late - early) * fmin(t / 0.1, 1.0);
    bounds[0] = 1600 - 1024 / scale; bounds[2] = 1600 + 1024 / scale;
    bounds[1] = 1200 - 768 / scale; bounds[3] = 1200 + 768 / scale;
}

static void station_plan(Csim *w, int *shapes, int *steps) {
    const int phases[3][10] = {{2,2,2,3,3}, {2,2,2,2,2,3,3,1,0}, {2,2,2,2,2,3,3,1,0,0}};
    const int days[3] = {7,13,16}, lengths[3] = {5,9,10};
    const double jitter[3] = {0,0.25,0.5};
    int specials[5] = {6,5,7,4,8}, special_n = 5;
    shapes[0] = 2; shapes[1] = 3; shapes[2] = 1;
    csim_rng_shuffle(&w->rng, shapes, 3);
    steps[0] = steps[1] = steps[2] = 0;
    int n = 3, phase = 0, start = 0;
    while (n < MAX_STATIONS) {
        int count = lengths[phase], bag[10], times[10];
        int slot = days[phase] * 24 / count, end = start + slot * count;
        for (int i = 0; i < count; i++) bag[i] = phases[phase][i];
        csim_rng_shuffle(&w->rng, bag, count);
        for (int i = 0; i < count; i++) {
            int value = start + (int)csim_rng_below(&w->rng, (uint32_t)(end-start));
            int at = i;
            while (at > 0 && times[at-1] > value) { times[at] = times[at-1]; at--; }
            times[at] = value;
        }
        for (int i = 0; i < count && n < MAX_STATIONS; i++, n++) {
            int shape = bag[i];
            if (shape == 0) {
                if (special_n) {
                    int at = (int)csim_rng_below(&w->rng, (uint32_t)special_n);
                    shape = specials[at];
                    for (int j = at; j < special_n-1; j++) specials[j] = specials[j+1];
                    special_n--;
                } else shape = 2;
            }
            int regular = start + slot / 2 + slot * i;
            shapes[n] = shape;
            steps[n] = round_even((1-jitter[phase]) * regular + jitter[phase] * times[i]) * 50;
        }
        start = end;
        if (phase < 2) phase++;
    }
}

static int place_stations(Csim *w, char *reason, int reason_n) {
    int shapes[MAX_STATIONS], steps[MAX_STATIONS], specials[8] = {0};
    station_plan(w, shapes, steps);
    for (int index = 0; index < MAX_STATIONS; index++) {
        double bounds[4];
        csim_native_bounds(round_even(steps[index] * 1000.0 / 60), bounds);
        int kind = shapes[index] == 2 ? 0 : shapes[index] == 3 ? 1 : shapes[index] == 1 ? 2 : 3;
        int eligible[8][1024], counts[8] = {0};
        double total = 0, weights[8];
        for (int area = 0; area < 8; area++) {
            const NativeArea *a = &native_areas[area];
            weights[area] = 0;
            if (a->odds[kind] <= 0 || (kind == 3 && specials[area] >= a->special_max)) continue;
            for (int p = 0; p < a->count; p++) {
                double x = a->grid[p][0], y = a->grid[p][1];
                if (x < bounds[0] || x > bounds[2] || y < bounds[1] || y > bounds[3]) continue;
                int valid = 1;
                for (int prev = 0; prev < index; prev++) {
                    double dx = x - w->stations[prev].x, dy = y - w->stations[prev].y;
                    if (dx*dx + dy*dy < 10000) { valid = 0; break; }
                }
                if (valid) eligible[area][counts[area]++] = p;
            }
            weights[area] = a->odds[kind] * counts[area];
            total += weights[area];
        }
        if (total <= 0) {
            if (reason && reason_n > 0) snprintf(reason, (size_t)reason_n,
                "native London cannot place station %d shape %d: no grid point in its opening window has 100-unit clearance; use another seed or expand the placement data", index, shapes[index]);
            return -1;
        }
        /* random.choices: bisect_right on the cumulative weights, hi = len-1. */
        int ids[8], n = 0, lo = 0;
        double cum[8], running = 0;
        for (int area = 0; area < 8; area++) {
            if (weights[area] <= 0) continue;
            running += weights[area];
            cum[n] = running;
            ids[n++] = area;
        }
        double x = csim_rng_unit(&w->rng) * total;
        int hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (x < cum[mid]) hi = mid;
            else lo = mid + 1;
        }
        int area = ids[lo];
        int p = eligible[area][csim_rng_below(&w->rng, (uint32_t)counts[area])];
        int added = index < 3 ? csim_add_station(w, native_areas[area].grid[p][0], native_areas[area].grid[p][1], shapes[index])
                             : csim_schedule_station(w, native_areas[area].grid[p][0], native_areas[area].grid[p][1], shapes[index], steps[index]);
        if (added != index) return -1;
        if (kind == 3) specials[area]++;
    }
    return 0;
}

Csim *csim_native_new(uint64_t seed, char *reason, int reason_n) {
    return csim_native_new_rules(seed, 12, reason, reason_n);
}

Csim *csim_native_new_rules(uint64_t seed, int rules, char *reason, int reason_n) {
    if (rules != 12 && rules != 13) {
        if (reason && reason_n > 0) snprintf(reason, (size_t)reason_n, "native rules %d are not available; use 12 or 13", rules);
        return NULL;
    }
    Csim *w = csim_new();
    if (!w) {
        if (reason && reason_n > 0) snprintf(reason, (size_t)reason_n, "cannot allocate native London world for seed %llu; free memory and retry", (unsigned long long)seed);
        return NULL;
    }
    csim_rng_seed_game(&w->rng, seed);
    if (place_stations(w, reason, reason_n) != 0) { csim_free(w); return NULL; }
    w->native_rules = rules;
    w->week_steps = 8400;
    w->tunnels = 3;
    w->generated_day = -1; w->generated_count = -1;
    for (int i = 0; i < MAX_STATIONS; i++) w->demand_day[i] = -1;
    if (csim_native_generate(w) != 0) {
        if (reason && reason_n > 0) snprintf(reason, (size_t)reason_n, "%s", w->native_error);
        csim_free(w); return NULL;
    }
    if (reason && reason_n > 0) reason[0] = '\0';
    return w;
}

int csim_native_station_total(const Csim *w) { return w ? w->station_total : 0; }
int csim_native_station_plan(const Csim *w, int index, double *x, double *y, int *shape, int *open_step) {
    if (!w || index < 0 || index >= w->station_total) return -1;
    if (x) *x = w->stations[index].x;
    if (y) *y = w->stations[index].y;
    if (shape) *shape = w->stations[index].shape;
    if (open_step) *open_step = w->stations[index].open_step;
    return 0;
}

static int area_of(double x, double y) {
    for (int area = 0; area < 8; area++)
        for (int p = 0; p < native_areas[area].count; p++)
            if (native_areas[area].grid[p][0] == x && native_areas[area].grid[p][1] == y) return area;
    return -1;
}

int csim_native_reseed_schedule(Csim *w, uint64_t seed) {
    if (!w) return -1;
    csim_rng_seed_game(&w->rng, seed);
    int shapes[MAX_STATIONS], steps[MAX_STATIONS], specials[8] = {0};
    station_plan(w, shapes, steps);
    int opened = w->station_count;
    for (int i = 0; i < opened; i++) {
        int s = w->stations[i].shape;
        if (s != 1 && s != 2 && s != 3) {
            int area = area_of(w->stations[i].x, w->stations[i].y);
            if (area >= 0) specials[area]++;
        }
    }
    long last = w->time_ms * 60 / 1000;
    for (int index = opened; index < w->station_total; index++) {
        /* Same plan slot, but never before now and never out of order. */
        long step = steps[index] > last ? steps[index] : last + 1;
        last = step;
        double bounds[4];
        csim_native_bounds(round_even(step * 1000.0 / 60), bounds);
        int shape = shapes[index];
        int kind = shape == 2 ? 0 : shape == 3 ? 1 : shape == 1 ? 2 : 3;
        static int eligible[8][1024];
        int counts[8] = {0};
        double total = 0, weights[8];
        for (int area = 0; area < 8; area++) {
            const NativeArea *a = &native_areas[area];
            weights[area] = 0;
            if (a->odds[kind] <= 0 || (kind == 3 && specials[area] >= a->special_max)) continue;
            for (int p = 0; p < a->count; p++) {
                double x = a->grid[p][0], y = a->grid[p][1];
                if (x < bounds[0] || x > bounds[2] || y < bounds[1] || y > bounds[3]) continue;
                int valid = 1;
                for (int prev = 0; prev < index; prev++) {
                    double dx = x - w->stations[prev].x, dy = y - w->stations[prev].y;
                    if (dx*dx + dy*dy < 10000) { valid = 0; break; }
                }
                if (valid) eligible[area][counts[area]++] = p;
            }
            weights[area] = a->odds[kind] * counts[area];
            total += weights[area];
        }
        if (total <= 0) continue;  /* nowhere legal: keep the original station */
        int ids[8], n = 0, lo = 0;
        double cum[8], running = 0;
        for (int area = 0; area < 8; area++) {
            if (weights[area] <= 0) continue;
            running += weights[area];
            cum[n] = running;
            ids[n++] = area;
        }
        double x = csim_rng_unit(&w->rng) * total;
        int hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (x < cum[mid]) hi = mid;
            else lo = mid + 1;
        }
        int area = ids[lo];
        int p = eligible[area][csim_rng_below(&w->rng, (uint32_t)counts[area])];
        Station *st = &w->stations[index];
        st->x = native_areas[area].grid[p][0];
        st->y = native_areas[area].grid[p][1];
        st->shape = shape;
        st->open_step = (int)step;
        if (kind == 3) specials[area]++;
    }
    return 0;
}
