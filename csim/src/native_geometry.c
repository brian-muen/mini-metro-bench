/* original-routed centerlines and original circular bends, collaborator 2178707:
   bend_order.py, original_bend.py, turn_stops.py. All geometry is edit-time work. */
#include "csim.h"
#include "internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double PI = 3.14159265358979323846;
typedef struct { double x, y; } Point;
static Point point(const Csim *w, int i) { return (Point){w->stations[i].x,w->stations[i].y}; }
static double cross(Point a, Point b, Point c) {
    return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}
static int direction(Point a, Point b) {
    /* nearbyint has Python round's ties-to-even under the default FP mode. */
    int d = (int)nearbyint(atan2(b.x-a.x, a.y-b.y)/(PI/4));
    return (d%8+8)%8;
}
static int difference(int a, int b) {
    int d = abs(a-b); return d < 8-d ? d : 8-d;
}
static int crossings(const Csim *w, int exclude, Point a, Point c, Point b) {
    int count = 0;
    Point legs[3] = {a,c,b};
    for (int line = 0; line < w->line_count; line++) {
        if (line == exclude) continue;
        const Line *other = &w->lines[line];
        for (int i = 0; i < 2; i++) {
            for (int j = 1; j < other->point_count; j++) {
                Point p = {other->sx[j-1],other->sy[j-1]}, q = {other->sx[j],other->sy[j]};
                if (cross(p,q,legs[i])*cross(p,q,legs[i+1]) < 0 &&
                    cross(legs[i],legs[i+1],p)*cross(legs[i],legs[i+1],q) < 0) count++;
            }
        }
    }
    return count;
}

static int choose(const Csim *w, int exclude, Point a, Point b, int previous, Point *corner) {
    const double s = 0.7071067811865475244;
    const Point units[8] = {{0,-1},{s,-s},{1,0},{s,s},{0,1},{-s,s},{-1,0},{-s,-s}};
    double dx = b.x-a.x, dy = b.y-a.y, scale = fmax(fmax(fabs(dx),fabs(dy)),1e-12);
    if (fabs(dx) <= 1e-9*scale || fabs(dy) <= 1e-9*scale || fabs(fabs(dx)-fabs(dy)) <= 1e-9*scale) return 0;
    double angle = atan2(dx,-dy)/(PI/4);
    int near = direction(a,b), other = (near+(angle-nearbyint(angle)>0 ? 1 : 7))%8;
    Point u = units[near], v = units[other];
    double det = u.x*v.y-u.y*v.x;
    double first = (dx*v.y-dy*v.x)/det, second = (u.x*dy-u.y*dx)/det;
    Point shapes[2] = {{a.x+u.x*first,a.y+u.y*first},{a.x+v.x*second,a.y+v.y*second}};
    int aim = hypot(dx,dy) < 65.0*30/36 && previous >= 0 ? previous : 0;
    int best = 0, best_wet = 2, best_cross = 0, best_diff = 0;
    for (int i = 0; i < 2; i++) {
        Point c = shapes[i];
        int wet = csim_native_water_entries(a.x,a.y,c.x,c.y) || csim_native_water_entries(c.x,c.y,b.x,b.y);
        int crossed = crossings(w,exclude,a,c,b), diff = difference(i ? other : near,aim);
        if (wet < best_wet || (wet == best_wet &&
            (crossed < best_cross || (crossed == best_cross && diff < best_diff)))) {
            best = i; best_wet = wet; best_cross = crossed; best_diff = diff;
        }
    }
    *corner = shapes[best]; return 1;
}

static int push(Line *line, Point p) {
    int n = line->point_count;
    if (n && line->sx[n-1] == p.x && line->sy[n-1] == p.y) return 0;
    if (n >= MAX_POINTS) return -1;
    if (n) line->length += hypot(p.x-line->sx[n-1],p.y-line->sy[n-1]);
    line->sx[n] = p.x; line->sy[n] = p.y; line->point_count++;
    return 0;
}

/* One hop's length the way Python's time routing measures it
   (time_routing._hop_lengths): math.dist summed over that hop's own points
   with sum()'s compensated (Neumaier) addition, Python 3.12+. A difference
   of arc[to] - arc[from] rounds differently, and routing ties between two
   lines' copies of the same hop are decided in that last bit. */
static double hop_length(const Line *line, int first, int last) {
    double sum = 0.0, compensation = 0.0;
    for (int p = first; p < last; p++) {
        double step = hypot(line->sx[p+1]-line->sx[p], line->sy[p+1]-line->sy[p]);
        double total = sum + step;
        if (fabs(sum) >= fabs(step)) compensation += (sum - total) + step;
        else compensation += (step - total) + sum;
        sum = total;
    }
    return sum + compensation;
}

/* The bend's vertices between the two ends, as original_bend._bend computes
   them for a zero-shift lane: same operations in the same order, so every
   vertex is bit-identical to Python's (routing ties hang on the last bit). */
static int bend_vertices(Point first, Point corner, Point last, Point *out) {
    double dist_in = hypot(corner.x-first.x,corner.y-first.y);
    double dist_out = hypot(last.x-corner.x,last.y-corner.y);
    if (dist_in == 0 || dist_out == 0) return -1;
    Point u = {(corner.x-first.x)/dist_in,(corner.y-first.y)/dist_in};
    Point v = {(last.x-corner.x)/dist_out,(last.y-corner.y)/dist_out};
    double length_in = (corner.x-first.x)*u.x+(corner.y-first.y)*u.y;
    double length_out = (last.x-corner.x)*v.x+(last.y-corner.y)*v.y;
    if (length_in <= 0 || length_out <= 0) return -1;
    double side = u.x*v.y-u.y*v.x > 0 ? 1.0 : -1.0;
    Point inward = {-u.y*side,u.x*side};
    const double unit = 30.0/36, tan8 = tan(PI/8);
    const double full_lateral = 22.173107*unit;
    double radius = 24*unit;
    double lateral = fabs((last.x-first.x)*inward.x+(last.y-first.y)*inward.y);
    if (lateral < full_lateral) radius *= lateral/full_lateral;
    double tangent = radius*tan8;
    if (length_in < tangent) tangent = length_in;
    if (length_out < tangent) tangent = length_out;
    radius = tangent/tan8;
    if (radius <= 1*unit) { out[0] = corner; return 1; }
    Point start = {corner.x-u.x*tangent,corner.y-u.y*tangent};
    Point end = {corner.x+v.x*tangent,corner.y+v.y*tangent};
    Point centre = {start.x+inward.x*radius,start.y+inward.y*radius};
    double angle = atan2(start.y-centre.y,start.x-centre.x);
    double step = side*(PI/4)/4;
    int n = 0;
    if (tangent != length_in) out[n++] = start;
    for (int k = 1; k < 4; k++)
        out[n++] = (Point){centre.x+radius*cos(angle+step*k),centre.y+radius*sin(angle+step*k)};
    if (tangent != length_out) out[n++] = end;
    return n;
}

static int append_hop(Line *line, Point a, Point b, int bent, Point corner) {
    if (push(line,a)) return -1;
    if (!bent) return push(line,b);
    /* Python draws a hop from its lesser end (tuple order) and reverses. */
    int flipped = a.x > b.x || (a.x == b.x && a.y > b.y);
    Point first = flipped ? b : a, last = flipped ? a : b, bend[6];
    int n = bend_vertices(first, corner, last, bend);
    for (int k = 0; k < n; k++)
        if (push(line, bend[flipped ? n-1-k : k])) return -1;
    return push(line,b);
}

int csim_native_geometry(const Csim *w, int index, const int *stations,
                         int count, int loop, Line *out) {
    if (!w || !stations || !out || count < 2 || count > MAX_LINE_STATIONS ||
        index < -1 || index >= w->line_count) return -1;
    for (int i = 0; i < count; i++) {
        if (stations[i] < 0 || stations[i] >= w->station_count) return -1;
        for (int j = 0; j < i; j++) if (stations[i] == stations[j]) return -1;
    }
    memset(out,0,sizeof(*out));
    out->station_count = count; out->loop = !!loop;
    memcpy(out->stations,stations,(size_t)count*sizeof(*stations));
    int hops = count-1+!!loop, previous = -1;
    int first[MAX_LINE_STATIONS], last[MAX_LINE_STATIONS];
    const Line *old = index < 0 ? NULL : &w->lines[index];
    for (int i = 0; i < hops; i++) {
        int start = stations[i], end = stations[(i+1)%count], kept = 0;
        Point a = point(w,start), b = point(w,end), c = {0,0};
        if (old) {
            int old_hops = old->station_count-1+old->loop;
            for (int j = 0; j < old_hops; j++) {
                if (old->stations[j] == start && old->stations[(j+1)%old->station_count] == end) {
                    kept = 1; out->has_corner[i] = old->has_corner[j];
                    c = (Point){old->corner_x[j],old->corner_y[j]}; break;
                }
            }
        }
        if (loop && count == 2 && i == 1) {
            out->has_corner[i] = out->has_corner[0];
            c = (Point){out->corner_x[0],out->corner_y[0]};
        } else if (!kept) out->has_corner[i] = choose(w,index,a,b,previous,&c);
        out->corner_x[i] = c.x; out->corner_y[i] = c.y;
        previous = direction(out->has_corner[i] ? c : a,b);
        if (!(loop && count == 2 && i == 1)) {
            if (out->has_corner[i]) out->tunnels += csim_native_water_entries(a.x,a.y,c.x,c.y)+csim_native_water_entries(c.x,c.y,b.x,b.y);
            else out->tunnels += csim_native_water_entries(a.x,a.y,b.x,b.y);
        }
        first[i] = out->point_count ? out->point_count-1 : 0;
        if (append_hop(out,a,b,out->has_corner[i],c)) return -1;
        last[i] = out->point_count-1;
        if (i+1 < count) out->arc[i+1] = out->length;
    }
    int total = out->tunnels;
    for (int i = 0; i < w->line_count; i++) if (i != index) total += w->lines[i].tunnels;
    if (total > w->tunnels) return -1;
    for (int i = 0; i < count; i++) {
        if (!(loop && count >= 3) && (i == 0 || i == count-1)) { out->forced_stop[i] = 1; continue; }
        int before = (i-1+count)%count, after = i%hops;
        Point here = point(w,stations[i]);
        Point back = out->has_corner[before] ? (Point){out->corner_x[before],out->corner_y[before]} : point(w,stations[before]);
        Point on = out->has_corner[after] ? (Point){out->corner_x[after],out->corner_y[after]} : point(w,stations[(i+1)%count]);
        out->forced_stop[i] = difference(direction(here,back),direction(here,on)) <= 1;
    }
    if (csim_build_segments(out) != 0) return -1;
    for (int i = 0; i < hops; i++) {
        out->segs[2*i].point_first = first[i];
        out->segs[2*i].point_last = last[i];
        out->segs[2*i].length = hop_length(out, first[i], last[i]);
    }
    return 0;
}
