#include "csim.h"
#include "internal.h"

#include <math.h>

/* Python's line_geometry.lane_polyline at shift 0: the octilinear hop with a
   rounded bend, in travel order. New lines keep path_order 0, so the lane is
   not shifted and the padding between hops has no length. */

static int push(double *xy, int *count, int cap, double x, double y) {
    if (*count > 0 && xy[2 * (*count - 1)] == x && xy[2 * (*count - 1) + 1] == y) {
        return 0;
    }
    if (*count >= cap) {
        return -1;
    }
    xy[2 * (*count)] = x;
    xy[2 * (*count) + 1] = y;
    (*count)++;
    return 0;
}

static void unit(double x0, double y0, double x1, double y1, double *ux, double *uy) {
    double length = hypot(x1 - x0, y1 - y0);
    if (length == 0.0) {
        *ux = 0.0;
        *uy = 0.0;
        return;
    }
    *ux = (x1 - x0) / length;
    *uy = (y1 - y0) / length;
}

static int append_fillet(
    double *xy,
    int *count,
    int cap,
    double x0,
    double y0,
    double bx,
    double by,
    double x1,
    double y1) {
    double first = hypot(bx - x0, by - y0);
    double second = hypot(x1 - bx, y1 - by);
    double distance = LANE_SETBACK;
    double uix, uiy, uox, uoy;
    double p0x, p0y, p2x, p2y;
    int k;
    if (first / 2.0 < distance) {
        distance = first / 2.0;
    }
    if (second / 2.0 < distance) {
        distance = second / 2.0;
    }
    if (distance < 0.0) {
        distance = 0.0;
    }
    unit(x0, y0, bx, by, &uix, &uiy);
    unit(bx, by, x1, y1, &uox, &uoy);
    p0x = bx - uix * distance;
    p0y = by - uiy * distance;
    p2x = bx + uox * distance;
    p2y = by + uoy * distance;
    if (push(xy, count, cap, p0x, p0y) != 0) {
        return -1;
    }
    for (k = 1; k < 8; k++) {
        double t = (double)k / 8.0;
        double a = (1.0 - t) * (1.0 - t);
        double b = 2.0 * t * (1.0 - t);
        double c = t * t;
        if (push(
                xy,
                count,
                cap,
                a * p0x + b * bx + c * p2x,
                a * p0y + b * by + c * p2y) != 0) {
            return -1;
        }
    }
    return push(xy, count, cap, p2x, p2y);
}

static int append_hop(
    double *xy, int *count, int cap, double x0, double y0, double x1, double y1) {
    int flip;
    double sx, sy, ex, ey;
    double dx, dy, ax, ay, bend_x, bend_y;
    double leg0, leg1;
    if (x0 < x1 || (x0 == x1 && y0 <= y1)) {
        flip = 0;
        sx = x0;
        sy = y0;
        ex = x1;
        ey = y1;
    } else {
        flip = 1;
        sx = x1;
        sy = y1;
        ex = x0;
        ey = y0;
    }
    dx = ex - sx;
    dy = ey - sy;
    ax = fabs(dx);
    ay = fabs(dy);
    if (!(ax == 0.0 || ay == 0.0 || ax == ay)) {
        if (ax > ay) {
            bend_x = sx + copysign(ax - ay, dx);
            bend_y = sy;
        } else {
            bend_x = sx;
            bend_y = sy + copysign(ay - ax, dy);
        }
        leg0 = hypot(bend_x - sx, bend_y - sy);
        leg1 = hypot(ex - bend_x, ey - bend_y);
        if (leg0 >= LANE_MIN_LEG && leg1 >= LANE_MIN_LEG) {
            double local[32];
            int local_n = 0;
            int i;
            if (push(local, &local_n, 16, sx, sy) != 0 ||
                append_fillet(local, &local_n, 16, sx, sy, bend_x, bend_y, ex, ey) !=
                    0 ||
                push(local, &local_n, 16, ex, ey) != 0) {
                return -1;
            }
            if (flip) {
                for (i = local_n - 1; i >= 0; i--) {
                    if (push(xy, count, cap, local[2 * i], local[2 * i + 1]) != 0) {
                        return -1;
                    }
                }
            } else {
                for (i = 0; i < local_n; i++) {
                    if (push(xy, count, cap, local[2 * i], local[2 * i + 1]) != 0) {
                        return -1;
                    }
                }
            }
            return 0;
        }
    }
    if (push(xy, count, cap, x0, y0) != 0) {
        return -1;
    }
    return push(xy, count, cap, x1, y1);
}

int csim_build_lane_points(
    const double *x,
    const double *y,
    int count,
    int loop,
    double *xy,
    int cap,
    int *out_count) {
    int i;
    if (x == NULL || y == NULL || xy == NULL || out_count == NULL || count < 2) {
        return -1;
    }
    *out_count = 0;
    for (i = 1; i < count; i++) {
        if (append_hop(xy, out_count, cap, x[i - 1], y[i - 1], x[i], y[i]) != 0) {
            return -1;
        }
    }
    if (loop &&
        append_hop(xy, out_count, cap, x[count - 1], y[count - 1], x[0], y[0]) != 0) {
        return -1;
    }
    return *out_count >= 2 ? 0 : -1;
}
