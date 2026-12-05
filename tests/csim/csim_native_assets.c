/* Native assets have stable identities and no inherited 30-rider/32-train cap. */
#include "csim.h"
#include "csim_native.h"
#include "internal.h"
#include <assert.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

static Csim *two_lines(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,1000,0,2);
    csim_add_station(w,0,200,3); csim_add_station(w,1000,200,1);
    int a[] = {0,1}, b[] = {2,3};
    assert(csim_place_line(w,-1,a,2,0) == 0);
    assert(csim_place_line(w,-1,b,2,0) == 1);
    return w;
}

static void move_train_and_held_release(void) {
    char reason[256];
    for (int held = 0; held < 2; held++) {
        Csim *w = two_lines(); csim_add_train(w,0);
        Train *train = &w->trains[0]; uint64_t id = train->id;
        uint64_t order = train->service_order;
        train->along = 500; train->carriages = 1; train->rider_count = 1; train->riders[0].dest = 2;
        assert(!csim_native_fleet_act(w,CSIM_MOVE_TRAIN,0,0,0,0,0.75,1,reason,sizeof(reason)));
        assert(csim_native_fleet_act(w,CSIM_MOVE_TRAIN,0,0,1,0,0.25,1,reason,sizeof(reason)));
        if (held) assert(csim_act(w,CSIM_REMOVE,NULL,0,0,0,reason,sizeof(reason)));
        Csim *copy = csim_clone(w); assert(copy); csim_free(w); w = copy;
        int target = held ? 0 : 1;
        for (int i = 0; i < 600 && (!w->train_count || w->trains[0].line != target); i++) csim_tick(w,17);
        assert(w->held_count == 0 && w->train_count == 1);
        train = &w->trains[0];
        assert(train->id == id && train->line == target && train->carriages == 1);
        assert(held ? train->service_order > order : train->service_order == order);
        assert(train->rider_count == 0 && w->deliveries == 1 && w->carriages == 0);
        assert(!train->forward && train->along == 250 && train->speed == 0);
        csim_free(w);
    }
}

static void carriage_drop_and_busy_guards(void) {
    Csim *w = two_lines(); char reason[256];
    csim_add_train(w,0); csim_add_train(w,1); csim_add_train(w,1);
    w->trains[0].along = 999; w->trains[0].carriages = 1;
    assert(csim_train_reserve(w,&w->trains[0],8) == 0);
    w->trains[0].rider_count = 8;
    for (int i = 0; i < 8; i++) w->trains[0].riders[i].dest = i >= 6 ? 2 : 3;
    w->trains[1].along = 100; w->trains[2].along = 800;
    assert(csim_native_fleet_act(w,CSIM_MOVE_CARRIAGE,0,0,1,0,0.9,1,reason,sizeof(reason)));
    Csim *copy = csim_clone(w); assert(copy); csim_free(w); w = copy;
    assert(!csim_native_fleet_act(w,CSIM_MOVE_TRAIN,1,1,0,0,0.1,1,reason,sizeof(reason)));
    assert(!csim_native_fleet_act(w,CSIM_MOVE_CARRIAGE,0,0,1,0,0.9,1,reason,sizeof(reason)));
    csim_tick(w,17);
    assert(w->trains[0].carriages == 0 && w->trains[0].rider_count == 6);
    assert(w->trains[1].carriages == 0 && w->trains[2].carriages == 1);
    assert(w->deliveries == 2 && w->carriages == 0);
    csim_free(w);
}

static void toolbar_drops_and_target_cancellation(void) {
    Csim *w = two_lines(); char reason[256];
    assert(csim_native_fleet_act(w,CSIM_ASSIGN,1,0,0,0,0.7,1,reason,sizeof(reason)));
    assert(w->trains[0].line == 1 && w->trains[0].along == 700 && w->trains[0].speed == 0);
    assert(!csim_native_fleet_act(w,CSIM_ASSIGN,1,0,0,0,NAN,1,reason,sizeof(reason)));
    csim_add_train(w,1); w->trains[1].along = 100;
    w->carriages = 1;
    assert(csim_native_fleet_act(w,CSIM_ATTACH,1,0,0,0,0.2,1,reason,sizeof(reason)));
    assert(w->trains[1].carriages == 1 && w->trains[0].carriages == 0);
    assert(csim_native_fleet_act(w,CSIM_MOVE_TRAIN,1,0,0,0,0.25,1,reason,sizeof(reason)));
    assert(csim_act(w,CSIM_REMOVE,NULL,0,0,0,reason,sizeof(reason)));
    csim_tick(w,17);
    assert(w->train_count == 2 && !w->trains[0].relocation_line && !w->trains[0].leaving);
    csim_free(w);
}

static void large_consist(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,1000,0,2);
    int route[] = {0,1}; char reason[256];
    assert(csim_place_line(w,-1,route,2,0) == 0);
    assert(csim_act(w,CSIM_ASSIGN,NULL,0,0,0,reason,sizeof(reason)));
    w->carriages = 8;
    for (int i = 0; i < 8; i++) assert(csim_act(w,CSIM_ATTACH,NULL,0,0,0,reason,sizeof(reason)));
    assert(csim_seats(&w->trains[0]) == 54);
    for (int i = 0; i < 100; i++) assert(csim_add_passenger(w,0,2) == 0);
    csim_plan_waiting(w);
    w->trains[0].at = 0; w->trains[0].serving = 1;
    csim_serve_train(w,&w->trains[0],27000);
    assert(w->trains[0].rider_count == 54 && w->stations[0].queue_count == 46);
    Csim *copy = csim_clone(w); assert(copy); csim_free(w);
    assert(copy->trains[0].rider_count == 54);
    assert(csim_native_alight(copy,&copy->trains[0],1) == 0 && copy->deliveries == 54);
    csim_free(copy);
}

static void many_trains(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,1000,0,2);
    int route[] = {0,1}; assert(csim_place_line(w,-1,route,2,0) == 0);
    for (int i = 0; i < 40; i++) { assert(csim_add_train(w,0) == i); w->trains[i].at = 0; }
    int next;
    assert(csim_native_first_leg(w,0,2,-1,&next) == 0 && next == 1);
    /* Replacement must allocate holds for every live train. */
    assert(csim_place_line(w,0,route,2,1) == 0);
    Csim *copy = csim_clone(w); assert(copy); csim_free(w);
    assert(copy->train_count == 40);
    csim_free(copy);
}

static void failed_replacement_is_atomic(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    for (int i = 0; i < 3; i++) csim_add_station(w,i*100,0,i+1);
    int route[] = {0,1,2}, shortened[] = {1,2}; char reason[256];
    assert(csim_place_line(w,-1,route,3,0) == 0); csim_add_train(w,0);
    w->trains[0].seg = 1; w->trains[0].along = 0;
    csim_native_speed_cap(w,&w->trains[0]);
    int next; assert(csim_native_first_leg(w,1,3,-1,&next) == 0 && next == 2);
    Line before = w->lines[0]; Train pose = w->trains[0];
    uint64_t epoch = w->routing_epoch, identity = w->next_line_id;
    assert(!csim_act(w,CSIM_REPLACE,shortened,2,0,0,reason,sizeof(reason)));
    assert(memcmp(&before,&w->lines[0],sizeof(before)) == 0);
    assert(memcmp(&pose,&w->trains[0],sizeof(pose)) == 0);
    assert(w->routing_epoch == epoch && w->next_line_id == identity && !w->crossings_dirty);
    assert(csim_native_first_leg(w,1,3,-1,&next) == 0 && next == 2);
    csim_free(w);
}

static void held_arrival_after_target_fills(void) {
    Csim *w = two_lines(); char reason[256]; w->locomotives = 6;
    csim_add_train(w,0); uint64_t id = w->trains[0].id;
    w->trains[0].along = 500;
    for (int i = 0; i < 3; i++) csim_add_train(w,1);
    assert(csim_native_fleet_act(w,CSIM_MOVE_TRAIN,0,0,1,0,0.25,1,reason,sizeof(reason)));
    assert(!csim_native_fleet_act(w,CSIM_ASSIGN,1,0,0,0,0,0,reason,sizeof(reason)));
    assert(csim_act(w,CSIM_REMOVE,NULL,0,0,0,reason,sizeof(reason)));
    /* The reference only counts live incoming reservations. A held arrival can
       join after the target has filled, so storage cannot assume four trains. */
    assert(csim_native_fleet_act(w,CSIM_ASSIGN,0,0,0,0,0,0,reason,sizeof(reason)));
    for (int i = 0; i < 600 && w->held_count; i++) csim_tick(w,17);
    assert(w->held_count == 0 && csim_trains_on(w,0) == 5 && w->trains[4].id == id);
    assert(csim_spare_locomotives(w) == 1);
    csim_free(w);
}

int main(void) {
    large_consist(); many_trains();
    failed_replacement_is_atomic();
    held_arrival_after_target_fills();
    move_train_and_held_release(); carriage_drop_and_busy_guards(); toolbar_drops_and_target_cancellation();
    puts("native asset contracts passed");
    return 0;
}
