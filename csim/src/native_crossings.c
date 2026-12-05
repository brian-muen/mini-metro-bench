/* crossing_slowdown.py at collaborator 2178707. Cache sparse crossing marks
   once after route edits; the hot path reads only the train's current hop. */
#include "csim.h"
#include "internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int line, segment;
    double ax, ay, bx, by, offset, length;
} Leg;

static int compare(const void *left, const void *right) {
    const CsimCrossing *a = left, *b = right;
    if (a->line != b->line) return a->line < b->line ? -1 : 1;
    if (a->segment != b->segment) return a->segment < b->segment ? -1 : 1;
    return (a->distance > b->distance)-(a->distance < b->distance);
}

static int add(CsimCrossing **marks, int *count, int *capacity,
               const Leg *leg, double fraction, const Csim *w) {
    double distance = leg->offset+fraction*leg->length;
    double total = w->lines[leg->line].segs[leg->segment].length;
    if (distance <= 1e-6 || distance >= total-1e-6) return 0;
    if (*count == *capacity) {
        int next = *capacity ? *capacity*2 : 16;
        /* At most two marks per pair of the <= MAX_LINES*MAX_POINTS legs. */
        CsimCrossing *grown = realloc(*marks,(size_t)next*sizeof(**marks));
        if (!grown) return -1;
        *marks = grown; *capacity = next;
    }
    (*marks)[(*count)++] = (CsimCrossing){leg->line,leg->segment,distance};
    return 0;
}

static int rebuild(Csim *w) {
    int leg_capacity = 0;
    for (int l = 0; l < w->line_count; l++) leg_capacity += w->lines[l].point_count-1;
    Leg *legs = leg_capacity > 0 ? malloc((size_t)leg_capacity*sizeof(*legs)) : NULL;
    if (leg_capacity > 0 && !legs) {
        snprintf(w->native_error,sizeof(w->native_error),
            "cannot allocate %d crossing geometry legs; free memory and reset this world",leg_capacity);
        return -1;
    }
    int n = 0, count = 0, capacity = 0;
    CsimCrossing *marks = NULL;
    for (int l = 0; l < w->line_count; l++) {
        Line *line = &w->lines[l];
        for (int s = 0; s < line->seg_count; s++) {
            Seg *seg = &line->segs[s];
            if (seg->start_at < 0) continue;
            double offset = 0;
            for (int p = seg->point_first; p < seg->point_last; p++) {
                double ax = line->sx[p], ay = line->sy[p], bx = line->sx[p+1], by = line->sy[p+1];
                double length = hypot(bx-ax,by-ay);
                legs[n++] = (Leg){l,s,ax,ay,bx,by,offset,length};
                offset += length;
            }
        }
    }
    for (int i = 0; i < n; i++) {
        const Leg *a = &legs[i];
        for (int j = i+1; j < n; j++) {
            const Leg *b = &legs[j];
            if (a->line == b->line) continue;
            double dx = a->bx-a->ax, dy = a->by-a->ay;
            double ex = b->bx-b->ax, ey = b->by-b->ay;
            double denominator = dx*ey-dy*ex;
            if (denominator == 0) continue;
            double x = b->ax-a->ax, y = b->ay-a->ay;
            double t = (x*ey-y*ex)/denominator, u = (x*dy-y*dx)/denominator;
            if (t < 0 || t > 1 || u < 0 || u > 1) continue;
            if (add(&marks,&count,&capacity,a,t,w) || add(&marks,&count,&capacity,b,u,w)) {
                free(marks);
                free(legs);
                snprintf(w->native_error,sizeof(w->native_error),
                    "cannot allocate crossing marks for %d lines; free memory and reset this world", w->line_count);
                return -1;
            }
        }
    }
    free(legs);
    if (count > 1) qsort(marks,(size_t)count,sizeof(*marks),compare);
    int unique = 0;
    for (int i = 0; i < count; i++) {
        if (!unique || marks[i].line != marks[unique-1].line ||
            marks[i].segment != marks[unique-1].segment ||
            marks[i].distance-marks[unique-1].distance > 1e-6) marks[unique++] = marks[i];
    }
    for (int l = 0; l < w->line_count; l++) {
        for (int s = 0; s < w->lines[l].seg_count; s++) {
            w->lines[l].segs[s].crossing_start = 0;
            w->lines[l].segs[s].crossing_count = 0;
        }
    }
    for (int i = 0; i < unique; i++) {
        Seg *seg = &w->lines[marks[i].line].segs[marks[i].segment];
        if (!seg->crossing_count) seg->crossing_start = i;
        seg->crossing_count++;
    }
    free(w->crossings); w->crossings = marks; w->crossing_count = unique;
    w->crossings_dirty = 0;
    return 0;
}

double csim_native_speed_cap(Csim *w, const Train *train) {
    if (w->crossings_dirty && rebuild(w)) return 0;
    if (train->line < 0 || train->line >= w->line_count) return CSIM_MAX_SPEED;
    const Line *line = &w->lines[train->line];
    if (train->seg < 0 || train->seg >= line->seg_count) return CSIM_MAX_SPEED;
    const Seg *seg = &line->segs[train->seg];
    double slow = 0.4*CSIM_MAX_SPEED, brake = 0;
    if (train->speed > slow) brake = (train->speed*train->speed-slow*slow)/(2*CSIM_DECEL);
    double ahead = train->along+(train->forward ? brake : -brake);
    for (int i = 0; i < seg->crossing_count; i++) {
        double mark = w->crossings[seg->crossing_start+i].distance;
        if (fabs(train->along-mark) < 25 || fabs(ahead-mark) < 25) return slow;
    }
    return CSIM_MAX_SPEED;
}
