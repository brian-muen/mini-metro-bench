/* Native rule contracts, independent of the Python game implementation. */
#include "csim.h"
#include "internal.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void stopped_timer(void) {
    Csim *w = csim_new();
    assert(w);
    for (int i = 0; i < 4; i++) assert(csim_add_station(w, i * 100, 0, i % 3 + 1) == i);
    w->lines[0].station_count = 2;
    w->lines[0].stations[0] = 3;
    w->lines[0].stations[1] = 2;
    w->line_count = 1;
    assert(csim_add_train(w,0) == 0);
    w->trains[0].line = 0;
    w->trains[0].at = 0; /* Line index zero is world station three. */
    w->stations[0].queue_count = w->stations[3].queue_count = 7;
    csim_native_age(w, 10);
    csim_native_age(w, 1000);
    assert(w->stations[0].crowd_ms == 1000);
    assert(w->stations[3].crowd_ms == 0);
    csim_free(w);
}

static void rounded_route(void) {
    Csim *w = csim_new();
    assert(w);
    w->native_rules = 12;
    w->tunnels = 3;
    csim_add_station(w, 0, 0, 1);
    csim_add_station(w, 200, 100, 2);
    csim_add_station(w, 400, 100, 3);
    int stations[] = {0, 1, 2};
    Line line;
    assert(csim_native_geometry(w, -1, stations, 3, 0, &line) == 0);
    assert(line.has_corner[0]);
    assert(fabs(line.corner_x[0] - 100) < 1e-9);
    assert(fabs(line.corner_y[0]) < 1e-9);
    assert(line.point_count == 8); /* Two endpoints, five arc points, last station. */
    assert(line.forced_stop[0] && !line.forced_stop[1] && line.forced_stop[2]);
    assert(line.arc[1] > 230 && line.arc[1] < 242);
    assert(fabs(line.length - line.arc[1] - 200) < 1e-9);
    assert(line.tunnels == 0);
    w->lines[0] = line;
    w->line_count = 1;
    /* Keeping a directed pair preserves its corner after extending. */
    csim_add_station(w, 600, 200, 2);
    int extended[] = {0, 1, 2, 3};
    assert(csim_native_geometry(w, 0, extended, 4, 0, &line) == 0);
    assert(line.corner_x[0] == w->lines[0].corner_x[0]);
    assert(line.corner_y[0] == w->lines[0].corner_y[0]);
    /* A hairpin's exits are only 45 degrees apart. */
    int hairpin[] = {0, 1, 3};
    w->stations[3].x = 0; w->stations[3].y = 100;
    assert(csim_native_geometry(w, -1, hairpin, 3, 0, &line) == 0);
    assert(line.forced_stop[1]);
    csim_free(w);
}

static void water_budget(void) {
    const double square[][2] = {{0,0},{10,0},{10,10},{0,10}};
    assert(csim_polygon_entries(square,4,-5,5,15,5) == 1);
    assert(csim_polygon_entries(square,4,5,5,15,5) == 0);
    assert(csim_polygon_entries(square,4,-5,0,15,0) == 0);
    assert(csim_polygon_entries(square,4,-5,5,5,-5) == 0);
    Csim *w = csim_new();
    assert(w); w->native_rules = 12;
    csim_add_station(w,3000,1300,1);
    csim_add_station(w,3000,1500,2);
    int stations[] = {0,1};
    char reason[256];
    Csim *before = csim_clone(w);
    assert(csim_act(w,CSIM_CREATE,stations,2,0,0,reason,sizeof(reason)) == 0);
    assert(memcmp(w,before,sizeof(*w)) == 0);
    csim_free(before);
    w->tunnels = 1;
    assert(csim_act(w,CSIM_CREATE,stations,2,0,1,reason,sizeof(reason)) == 1);
    assert(w->tunnels_used == 1 && w->lines[0].tunnels == 1);
    assert(w->lines[0].seg_count == 4);
    assert(csim_act(w,CSIM_REMOVE,NULL,0,0,0,reason,sizeof(reason)) == 1);
    assert(w->tunnels_used == 0);
    csim_free(w);
}

static void independent_worlds(void) {
    Csim *a = csim_new(), *b = csim_new();
    assert(a && b);
    csim_add_station(a,0,0,1); csim_add_station(b,0,0,1);
    assert(csim_add_passenger(a,0,2) == 0);
    assert(csim_add_passenger(b,0,2) == 0);
    assert(a->stations[0].queue[0].id == b->stations[0].queue[0].id);
    Csim *copy = csim_clone(a);
    assert(copy);
    assert(csim_add_passenger(a,0,3) == 0);
    assert(csim_add_passenger(copy,0,3) == 0);
    assert(a->next_rider_id == copy->next_rider_id);
    assert(a->stations[0].queue_count == copy->stations[0].queue_count);
    assert(memcmp(a->stations[0].queue,copy->stations[0].queue,
        (size_t)a->stations[0].queue_count*sizeof(Rider)) == 0);
    csim_free(a); csim_free(b); csim_free(copy);
}

static void forced_arrival(void) {
    Csim *w = csim_new();
    assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,100,0,2);
    int stations[] = {0,1};
    assert(csim_place_line(w,-1,stations,2,0) == 0);
    assert(csim_add_train(w,0) == 0);
    Train *train = &w->trains[0];
    train->along = 99; train->speed = 0.01;
    for (int i = 0; i < 1000 && train->forward; i++) csim_move_train(w,train,10);
    assert(!train->forward && train->speed == 0 && train->at == 1);
    csim_move_train(w,train,10);
    assert(train->speed > 0 && train->along < 100);
    csim_free(w);
}

static void headway(void) {
    Csim *w = csim_new(); assert(w);
    w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,1000,0,2);
    int stations[] = {0,1};
    assert(csim_place_line(w,-1,stations,2,0) == 0);
    csim_add_train(w,0); csim_add_train(w,0);
    Train *first = &w->trains[0], *second = &w->trains[1];
    first->speed = second->speed = 0;
    assert(!csim_native_headway(w,first));
    assert(csim_native_headway(w,second));
    second->along = 100;
    assert(csim_native_headway(w,first));
    second->along = 500;
    assert(!csim_native_headway(w,first));
    second->along = 100; second->forward = 0;
    assert(!csim_native_headway(w,first)); /* Out-and-back circuit, not Euclidean. */
    w->lines[0].loop = 1;
    assert(!csim_native_headway(w,first)); /* Opposite loop directions don't block. */
    csim_free(w);
}

static void pass_through_timer(void) {
    Csim *w = csim_new(); assert(w);
    w->native_rules = 12; w->tunnels = 3;
    for (int i = 0; i < 3; i++) csim_add_station(w,i*100,0,i+1);
    int stations[] = {0,1,2};
    assert(csim_place_line(w,-1,stations,3,0) == 0);
    csim_add_train(w,0);
    Train *train = &w->trains[0];
    train->along = 99.9;
    for (int i = 0; i < 7; i++) csim_add_passenger(w,1,4);
    Station *station = &w->stations[1];
    station->crowd_active = 1; station->crowd_grace_ms = 2000; station->crowd_ms = 1000;
    csim_move_train(w,train,1);
    assert(train->speed > 0 && !train->serving);
    csim_native_age(w,1);
    assert(station->crowd_ms == 1000);
    csim_move_train(w,train,1); /* Zero-length padding has no station. */
    csim_native_age(w,1);
    assert(station->crowd_ms == 1001);
    csim_free(w);
}

static void route_capacity(void) {
    Csim *w = csim_new(); assert(w);
    w->native_rules = 12; w->tunnels = 3;
    int route[MAX_LINE_STATIONS+2]; char reason[256];
    for (int i = 0; i < MAX_LINE_STATIONS; i++) {
        csim_add_station(w,i*100,0,i%3+1); route[i] = i;
    }
    assert(csim_act(w,CSIM_CREATE,route,MAX_LINE_STATIONS,0,1,reason,sizeof(reason)));
    Line expected = w->lines[0];
    assert(csim_act(w,CSIM_REMOVE,NULL,0,0,0,reason,sizeof(reason)));
    route[MAX_LINE_STATIONS] = 0;
    assert(csim_act(w,CSIM_CREATE,route,MAX_LINE_STATIONS+1,0,1,reason,sizeof(reason)));
    assert(expected.id != w->lines[0].id);
    expected.id = w->lines[0].id;
    assert(memcmp(&expected,&w->lines[0],sizeof(expected)) == 0);
    route[MAX_LINE_STATIONS] = MAX_LINE_STATIONS;
    Csim *before = csim_clone(w);
    assert(!csim_act(w,CSIM_CREATE,route,MAX_LINE_STATIONS+1,0,1,reason,sizeof(reason)));
    char limit[64]; snprintf(limit,sizeof(limit),"at most %d distinct stations",MAX_LINE_STATIONS);
    assert(strstr(reason,limit));
    assert(memcmp(w,before,sizeof(*w)) == 0);
    csim_free(before); csim_free(w);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    if (strcmp(argv[1], "timer") == 0) stopped_timer();
    else if (strcmp(argv[1], "geometry") == 0) rounded_route();
    else if (strcmp(argv[1], "water") == 0) water_budget();
    else if (strcmp(argv[1], "worlds") == 0) independent_worlds();
    else if (strcmp(argv[1], "arrival") == 0) forced_arrival();
    else if (strcmp(argv[1], "headway") == 0) headway();
    else if (strcmp(argv[1], "passing") == 0) pass_through_timer();
    else if (strcmp(argv[1], "capacity") == 0) route_capacity();
    else return 2;
    puts("native rule contract passed");
    return 0;
}
