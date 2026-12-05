#include "csim.h"

void csim_full_speed_travel(
    double speed,
    double max_speed,
    double acceleration_per_ms,
    double deceleration_per_ms,
    int dt_ms,
    double *new_speed,
    double *travel) {
    double updated = speed;
    double dt = (double)dt_ms;
    if (speed < max_speed) {
        double accelerated = speed + acceleration_per_ms * dt;
        updated = accelerated < max_speed ? accelerated : max_speed;
    } else if (speed > max_speed) {
        double decelerated = speed - deceleration_per_ms * dt;
        updated = decelerated > max_speed ? decelerated : max_speed;
    }
    *new_speed = updated;
    *travel = ((speed + updated) / 2.0) * dt;
}
