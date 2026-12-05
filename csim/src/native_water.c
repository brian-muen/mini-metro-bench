/* Strict polygon-entry semantics from crossings.py, collaborator 2178707.
   Boundary touches and traverses already inside the river incur no new entry. */
#include "csim.h"
#include "internal.h"
#include "native_city_data.h"
#include <math.h>

static int inside(const double (*polygon)[2], int count, double x, double y) {
    int wet = 0;
    for (int i = 0; i < count; i++) {
        const double *a = polygon[i], *b = polygon[(i + 1) % count];
        double cross = (b[0]-a[0])*(y-a[1]) - (b[1]-a[1])*(x-a[0]);
        if (fabs(cross) <= 1e-9 &&
            x >= fmin(a[0],b[0])-1e-9 && x <= fmax(a[0],b[0])+1e-9 &&
            y >= fmin(a[1],b[1])-1e-9 && y <= fmax(a[1],b[1])+1e-9) return 0;
        if ((a[1] > y) != (b[1] > y) &&
            x < a[0] + (y-a[1])*(b[0]-a[0])/(b[1]-a[1])) wet = !wet;
    }
    return wet;
}

int csim_polygon_entries(const double (*polygon)[2], int count,
                         double ax, double ay, double bx, double by) {
    /* London has 48 edges. Fixed storage avoids allocations in candidate edits. */
    if (!polygon || count < 3 || count > 128) return -1;
    double cuts[130] = {0, 1}, dx = bx-ax, dy = by-ay;
    int n = 2;
    for (int i = 0; i < count; i++) {
        const double *a = polygon[i], *b = polygon[(i+1)%count];
        double ex = b[0]-a[0], ey = b[1]-a[1], denominator = dx*ey-dy*ex;
        if (fabs(denominator) <= 1e-9) continue;
        double t = ((a[0]-ax)*ey-(a[1]-ay)*ex)/denominator;
        double u = ((a[0]-ax)*dy-(a[1]-ay)*dx)/denominator;
        if (t <= 0 || t >= 1 || u < -1e-9 || u > 1+1e-9) continue;
        int at = 0;
        while (at < n && cuts[at] < t) at++;
        if (at < n && cuts[at] == t) continue;
        for (int j = n; j > at; j--) cuts[j] = cuts[j-1];
        cuts[at] = t; n++;
    }
    int entries = 0, wet = 0;
    for (int i = 0; i < n-1; i++) {
        double mid = (cuts[i]+cuts[i+1])*0.5;
        int next = inside(polygon, count, ax+mid*dx, ay+mid*dy);
        if (next && !wet && cuts[i] > 0) entries++;
        wet = next;
    }
    return entries;
}

int csim_native_water_entries(double ax, double ay, double bx, double by) {
    return csim_polygon_entries(native_water,
        (int)(sizeof(native_water)/sizeof(native_water[0])), ax, ay, bx, by);
}
