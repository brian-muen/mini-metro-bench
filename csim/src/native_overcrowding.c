/* mm-current-12 inherits the timer contract in overcrowding_original.py at
   collaborator commit 2178707. All timers and grace belong to the native world. */
#include "csim.h"
#include "internal.h"

void csim_native_age(Csim *world, int dt_ms) {
    unsigned char stopped[MAX_STATIONS] = {0};
    for (int i = 0; i < world->train_count; i++) {
        const Train *train = &world->trains[i];
        if (train->line < 0 || train->line >= world->line_count) continue;
        const Line *line = &world->lines[train->line];
        if (train->at >= 0 && train->at < line->station_count) {
            int station = line->stations[train->at];
            if (station >= 0 && station < world->station_count) stopped[station] = 1;
        }
    }
    for (int i = 0; i < world->station_count; i++) {
        Station *s = &world->stations[i];
        int threshold = s->interchange ? 18 : 6;
        if (s->queue_count > threshold) {
            if (!s->crowd_active) {
                s->crowd_active = 1; s->crowd_grace_ms = 2000; s->crowd_ms = 0;
            } else if (!stopped[i] && s->crowd_ms < 45000 + s->crowd_grace_ms) {
                int ceiling = 45000 + s->crowd_grace_ms;
                s->crowd_ms = dt_ms > ceiling - s->crowd_ms ? ceiling : s->crowd_ms + dt_ms;
            }
        } else if (s->crowd_active) {
            if (s->crowd_ms > 45000) s->crowd_ms = 45000;
            s->crowd_ms -= dt_ms;
            s->crowd_grace_ms = 2000;
            if (s->crowd_ms <= 0) { s->crowd_ms = 0; s->crowd_active = 0; }
        }
    }
    long hour = world->time_ms * 24 / 20000;
    int check = world->native_hour_initialized && hour != world->native_checked_hour;
    world->native_checked_hour = hour;
    world->native_hour_initialized = 1;
    if (!check) return;
    for (int i = 0; i < world->station_count; i++) {
        Station *s = &world->stations[i];
        if (s->crowd_active && s->crowd_ms >= 45000 + s->crowd_grace_ms) {
            world->game_over = 1;
            world->native_overcrowded_station = i;
            return;
        }
    }
}

void csim_native_week_grace(Csim *world) {
    for (int i = 0; i < world->station_count; i++) {
        Station *s = &world->stations[i];
        if (s->crowd_active) {
            int grace = 5000 - (45000 - s->crowd_ms);
            if (s->crowd_grace_ms < grace) s->crowd_grace_ms = grace;
        }
    }
}
