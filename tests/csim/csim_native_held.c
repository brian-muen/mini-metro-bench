/* Removed-line trains conserve riders and reserve assets until arrival. */
#include "csim.h"
#include "internal.h"
#include <assert.h>
#include <stdio.h>

static void two_removed_routes(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,1000,0,3); csim_add_station(w,0,1000,2);
    int a[] = {0,1}, b[] = {0,2}; char reason[256];
    csim_place_line(w,-1,a,2,0); csim_place_line(w,-1,b,2,0);
    for (int i = 0; i < 2; i++) {
        csim_add_train(w,i); w->trains[i].along = 500;
        w->trains[i].carriages = i+1; w->trains[i].rider_count = 1;
        w->trains[i].riders[0].dest = i ? 2 : 3;
    }
    assert(csim_act(w,CSIM_REMOVE,NULL,0,0,0,reason,sizeof(reason)));
    assert(csim_act(w,CSIM_REMOVE,NULL,0,0,0,reason,sizeof(reason)));
    assert(w->held_count == 2 && w->carriages == 0 && w->deliveries == 0);
    Csim *copy = csim_clone(w); assert(copy); csim_free(w);
    for (int i = 0; i < 600; i++) csim_tick(copy,17);
    assert(copy->held_count == 0 && copy->carriages == 3 && copy->deliveries == 2);
    csim_free(copy);
}

static void returned_carriages(void) {
    for (int mode = 0; mode < 3; mode++) {
        Csim *w = csim_new(); assert(w);
        csim_add_station(w,0,0,1); csim_add_station(w,1000,0,2);
        int route[] = {0,1}; assert(csim_place_line(w,-1,route,2,0) == 0);
        csim_add_train(w,0); w->trains[0].carriages = 1; w->carriages = 1;
        w->trains[0].at = mode == 1 ? -1 : 0;
        w->trains[0].along = 999;
        if (mode == 2) w->trains[0].leaving = 1; /* Already queued at tick entry. */
        else assert(csim_unassign_one(w,0) == 0);
        if (mode) csim_tick(w,17);
        assert(w->train_count == 0 && w->carriages == 2);
        csim_free(w);
    }
}

int main(void) {
    two_removed_routes();
    returned_carriages();
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3; w->locomotives = 2;
    csim_add_station(w,0,0,1); csim_add_station(w,1000,0,3); csim_add_station(w,0,1000,2);
    int route[] = {0,1}, reuse[] = {0,2}; char reason[256];
    assert(csim_place_line(w,-1,route,2,0) == 0);
    for (int i = 0; i < 2; i++) {
        csim_add_train(w,0);
        w->trains[i].along = 500;
        w->trains[i].carriages = 4;
        assert(csim_train_reserve(w,&w->trains[i],30) == 0);
        for (int r = 0; r < 30; r++) { w->trains[i].riders[r].dest = 2; w->trains[i].riders[r].id = 1+i*30+r; }
        w->trains[i].rider_count = 30;
    }
    for (int i = 0; i < 20; i++) assert(csim_add_passenger(w,1,2) == 0);
    assert(csim_act(w,CSIM_REMOVE,NULL,0,0,0,reason,sizeof(reason)));
    assert(w->line_count == 0 && w->train_count == 0);
    assert(w->stations[1].queue_count == 20 && w->deliveries == 0);
    assert(w->carriages == 0);
    assert(csim_place_line(w,-1,reuse,2,0) == 0);
    assert(!csim_act(w,CSIM_ASSIGN,NULL,0,0,0,reason,sizeof(reason)));
    Csim *copy = csim_clone(w); assert(copy);
    csim_free(w);
    for (int i = 0; i < 600; i++) csim_tick(copy,17);
    assert(copy->stations[1].queue_count == 80); /* Overflow-permitted unload, no 64-rider loss. */
    assert(copy->carriages == 8 && copy->deliveries == 0);
    assert(csim_act(copy,CSIM_ASSIGN,NULL,0,0,0,reason,sizeof(reason)));
    Csim *fork = csim_clone(copy); assert(fork); csim_free(copy);
    assert(fork->stations[1].queue_count == 80);
    for (int i = 0; i < 80; i++) assert(fork->stations[1].queue[i].dest == 2);
    csim_free(fork);
    /* A train already at a station unloads and returns its assets immediately. */
    w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,1000,0,3);
    assert(csim_place_line(w,-1,route,2,0) == 0); csim_add_train(w,0);
    assert(!csim_act(w,CSIM_UNASSIGN,NULL,0,0,0,reason,sizeof(reason)));
    assert(!csim_act(w,CSIM_CANCEL,NULL,0,0,0,reason,sizeof(reason)));
    assert(!csim_act(w,CSIM_DETACH,NULL,0,0,0,reason,sizeof(reason)));
    w->trains[0].at = 0; w->trains[0].carriages = 1;
    w->trains[0].rider_count = 1; w->trains[0].riders[0].dest = 1;
    assert(csim_act(w,CSIM_REMOVE,NULL,0,0,0,reason,sizeof(reason)));
    assert(w->deliveries == 1 && w->carriages == 1);
    csim_free(w);
    puts("native held-train contracts passed");
    return 0;
}
