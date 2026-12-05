/* Native mm12 route choice: specific trains, seats, direction and travel time. */
#include "csim.h"
#include "internal.h"
#include <assert.h>
#include <stdio.h>

static void specific_train(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,200,0,2);
    int route[] = {0,1}; assert(csim_place_line(w,-1,route,2,0) == 0);
    csim_add_train(w,0); csim_add_train(w,0);
    w->trains[0].at = w->trains[1].at = 0;
    int next = -1;
    assert(csim_native_first_leg(w,0,2,-1,&next) == 0 && next == 1);
    w->trains[0].rider_count = 6;
    for (int i = 0; i < 6; i++) w->trains[0].riders[i].dest = 2;
    assert(csim_native_first_leg(w,0,2,-1,&next) == 1 && next == 1);
    assert(csim_native_first_leg(w,0,2,0,&next) == 0 && next == 1);
    w->trains[1].leaving = 1;
    assert(csim_native_first_leg(w,0,2,-1,&next) == 0);
    w->trains[0].leaving = 1;
    assert(csim_native_first_leg(w,0,2,-1,&next) == -1);
    csim_free(w);
}

static void faster_route(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,10000,0,2);
    csim_add_station(w,0,100,3); csim_add_station(w,200,100,2);
    int direct[] = {0,1}, quick[] = {0,2,3};
    assert(csim_place_line(w,-1,direct,2,0) == 0);
    assert(csim_place_line(w,-1,quick,3,0) == 1);
    csim_add_train(w,0); csim_add_train(w,1);
    w->trains[0].at = w->trains[1].at = 0;
    int next;
    assert(csim_native_first_leg(w,0,2,-1,&next) == 1 && next == 2);
    assert(csim_native_first_leg(w,0,8,-1,&next) == -1);
    /* Occupancy changes do not need a new pose/timetable. */
    w->trains[1].rider_count = 6;
    for (int i = 0; i < 6; i++) w->trains[1].riders[i].dest = 3;
    assert(csim_native_first_leg(w,0,2,-1,&next) == 1); /* One lap still beats the long line. */
    Csim *copy = csim_clone(w); assert(copy); csim_free(w);
    assert(csim_native_first_leg(copy,0,2,-1,&next) == 1 && next == 2);
    csim_free(copy);
}

static void timed_service(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,200,0,2);
    int route[] = {0,1}; assert(csim_place_line(w,-1,route,2,0) == 0);
    csim_add_train(w,0); csim_add_train(w,0);
    w->trains[0].at = w->trains[1].at = 0;
    assert(csim_add_passenger(w,0,2) == 0);
    csim_plan_waiting(w);
    w->trains[1].serving = 1;
    csim_serve_train(w,&w->trains[1],500);
    assert(w->trains[1].rider_count == 0 && w->stations[0].queue_count == 1);
    w->trains[0].serving = 1;
    csim_serve_train(w,&w->trains[0],500);
    assert(w->trains[0].rider_count == 1 && w->stations[0].queue_count == 0);
    csim_free(w);

    w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,200,0,3);
    csim_add_station(w,10000,0,2); csim_add_station(w,200,100,2);
    int long_line[] = {0,1,2}, shortcut[] = {1,3};
    assert(csim_place_line(w,-1,long_line,3,0) == 0);
    assert(csim_place_line(w,-1,shortcut,2,0) == 1);
    csim_add_train(w,0); csim_add_train(w,1);
    w->trains[0].at = 1; w->trains[0].seg = 2; w->trains[1].at = 0;
    csim_add_passenger(w,0,2); csim_plan_waiting(w);
    w->trains[0].riders[0] = w->stations[0].queue[0];
    w->trains[0].rider_count = 1; w->stations[0].queue_count = 0;
    assert(csim_native_leaves(w,&w->trains[0],1,&w->trains[0].riders[0]));
    w->trains[0].serving = 1;
    csim_serve_train(w,&w->trains[0],500);
    assert(w->trains[0].rider_count == 0 && w->stations[1].queue_count == 1);
    csim_free(w);
}

static void change_cost_and_slack(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,100,0,3);
    csim_add_station(w,1300,0,2); csim_add_station(w,850,0,2);
    int through[] = {0,1,2}, shortcut[] = {1,3};
    assert(csim_place_line(w,-1,through,3,0) == 0);
    assert(csim_place_line(w,-1,shortcut,2,0) == 1);
    csim_add_train(w,0); csim_add_train(w,1);
    w->trains[0].at = 1; w->trains[0].seg = 2; w->trains[1].at = 0;
    w->trains[0].riders[0].dest = 2; w->trains[0].rider_count = 1;
    int next;
    assert(csim_native_first_leg(w,1,2,-1,&next) == 1);
    assert(csim_native_first_leg(w,1,2,0,&next) == 0); /* Five seconds to change trains. */
    csim_free(w);

    w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,650,1); csim_add_station(w,0,0,3);
    csim_add_station(w,200,0,1); csim_add_station(w,0,200,2);
    csim_add_station(w,2000,650,2);
    int incoming[] = {0,1}, connection[] = {2,1,3}, direct[] = {0,4};
    assert(csim_place_line(w,-1,incoming,2,0) == 0);
    assert(csim_place_line(w,-1,connection,3,0) == 1);
    assert(csim_place_line(w,-1,direct,2,0) == 2);
    for (int i = 0; i < 3; i++) { csim_add_train(w,i); w->trains[i].at = 0; }
    /* Incoming reaches the transfer in 5s; departure in 5.038s is inside its
       one-stop 0.2s catch margin, so that option costs a whole extra lap. */
    assert(csim_native_first_leg(w,0,2,-1,&next) == 2 && next == 4);
    csim_free(w);
}

static void tied_arrivals_prefer_fewer_hops(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,1300,0,2);
    csim_add_station(w,130,0,3); csim_add_station(w,845,0,2);
    int two_hops[] = {0,2,3}, one_hop[] = {0,1};
    assert(csim_place_line(w,-1,two_hops,3,0) == 0);
    assert(csim_place_line(w,-1,one_hop,2,0) == 1);
    for (int i = 0; i < 2; i++) { csim_add_train(w,i); w->trains[i].at = 0; }
    int next;
    assert(csim_native_first_leg(w,0,2,-1,&next) == 1 && next == 1);
    csim_free(w);
}

static void full_city_route(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    int route[128];
    for (int i = 0; i < 128; i++) {
        assert(csim_add_station(w,i*100,0,i%3+1) == i); route[i] = i;
    }
    assert(csim_place_line(w,-1,route,128,0) == 0);
    for (int i = 0; i < 32; i++) { assert(csim_add_train(w,0) == i); w->trains[i].at = 0; }
    int next;
    assert(csim_native_first_leg(w,0,2,-1,&next) == 0 && next == 1);
    assert(csim_native_first_leg(w,0,8,-1,&next) == -1); /* Exhaust the full-sized search. */
    csim_free(w);
}

int main(void) {
    specific_train(); faster_route(); timed_service();
    change_cost_and_slack(); tied_arrivals_prefer_fewer_hops();
    full_city_route();
    puts("native routing contracts passed");
    return 0;
}
