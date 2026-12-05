/* C-only crossing contracts: range, braking, direction and cache ownership. */
#include "csim.h"
#include "internal.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static void current_hop_and_loop(void) {
    Csim *w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,100,0,2);
    csim_add_station(w,200,0,3); csim_add_station(w,150,-100,1);
    csim_add_station(w,150,100,2);
    int route[] = {0,1,2}, crossing[] = {3,4};
    assert(csim_place_line(w,-1,route,3,0) == 0);
    assert(csim_place_line(w,-1,crossing,2,0) == 1);
    csim_add_train(w,0); Train *train = &w->trains[0];
    train->along = 90;
    assert(csim_native_speed_cap(w,train) == CSIM_MAX_SPEED); /* Next hop is excluded. */
    train->seg = 2; train->along = 50;
    assert(fabs(csim_native_speed_cap(w,train)-0.052) < 1e-12);
    csim_free(w);

    w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,200,0,2);
    csim_add_station(w,200,200,3); csim_add_station(w,-50,100,1);
    csim_add_station(w,250,100,2);
    assert(csim_place_line(w,-1,route,3,1) == 0);
    assert(csim_place_line(w,-1,crossing,2,0) == 1);
    csim_add_train(w,0); train = &w->trains[0];
    train->seg = 4; train->along = sqrt(20000);
    assert(fabs(csim_native_speed_cap(w,train)-0.052) < 1e-12);
    csim_free(w);
}

int main(void) {
    current_hop_and_loop();
    Csim *w = csim_new(); assert(w);
    w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,200,0,2);
    csim_add_station(w,100,-100,2); csim_add_station(w,100,100,3);
    int horizontal[] = {0,1}, vertical[] = {2,3};
    assert(csim_place_line(w,-1,horizontal,2,0) == 0);
    csim_add_train(w,0);
    assert(csim_native_speed_cap(w,&w->trains[0]) == CSIM_MAX_SPEED);
    double raw[] = {100,-100,100,100};
    assert(csim_add_line(w,vertical,2,raw,2) == -1); /* Native routes need configured rules. */
    assert(w->line_count == 1);
    assert(csim_place_line(w,-1,vertical,2,0) == 1);
    Train *train = &w->trains[0];
    train->along = 100;
    assert(fabs(csim_native_speed_cap(w,train)-0.052) < 1e-12);
    train->along = 0;
    assert(csim_native_speed_cap(w,train) == CSIM_MAX_SPEED);
    train->along = 11;
    assert(fabs(csim_native_speed_cap(w,train)-0.052) < 1e-12); /* Brake look-ahead. */
    train->forward = 0;
    assert(csim_native_speed_cap(w,train) == CSIM_MAX_SPEED);
    train->along = 189;
    assert(fabs(csim_native_speed_cap(w,train)-0.052) < 1e-12);
    train->speed = 0.052; train->along = 75;
    assert(csim_native_speed_cap(w,train) == CSIM_MAX_SPEED); /* Strict 25-unit window. */
    train->along = 75.001;
    assert(fabs(csim_native_speed_cap(w,train)-0.052) < 1e-12);
    train->along = 100; train->speed = CSIM_MAX_SPEED; train->forward = 1;
    csim_move_train(w,train,100);
    assert(fabs(train->speed-0.119) < 1e-12);
    Csim *copy = csim_clone(w); assert(copy);
    csim_take_line(w,1);
    assert(csim_native_speed_cap(w,train) == CSIM_MAX_SPEED); /* Invalidated after removal. */
    csim_free(w);
    assert(fabs(csim_native_speed_cap(copy,&copy->trains[0])-0.052) < 1e-12);
    csim_free(copy);
    /* Touches at this hop's endpoint and parallel lanes have no cap. */
    w = csim_new(); assert(w); w->native_rules = 12; w->tunnels = 3;
    csim_add_station(w,0,0,1); csim_add_station(w,200,0,2);
    csim_add_station(w,200,-100,3);
    int touching[] = {1,2};
    assert(csim_place_line(w,-1,horizontal,2,0) == 0);
    assert(csim_place_line(w,-1,touching,2,0) == 1);
    csim_add_train(w,0); w->trains[0].along = 190;
    assert(csim_native_speed_cap(w,&w->trains[0]) == CSIM_MAX_SPEED);
    csim_free(w);
    puts("native crossing contracts passed");
    return 0;
}
