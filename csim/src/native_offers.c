/* Weekly effects and weighted distinct offers, owned by the C world. */
#include "csim.h"
#include "internal.h"

void csim_native_week(Csim *w) {
    csim_rng_reseed_offers(&w->offer_rng, &w->rng, csim_week_index(w));
    w->locomotives++;
    int placed = 0;
    for (int i = 0; i < w->station_count; i++) placed += !!w->stations[i].interchange;
    int kinds[4], count = 0;
    double weights[4];
    if (w->unlocked_lines < w->max_lines) { kinds[count] = 0; weights[count++] = 1; }
    kinds[count] = 2; weights[count++] = 1;
    kinds[count] = 3; weights[count++] = .4;
    if (csim_week_index(w) + 1 >= 3 && placed + w->interchange_inventory < 2 &&
        w->station_count > placed) { kinds[count] = 4; weights[count++] = .5; }
    w->offers_n = 0;
    /* The used-crossings count is populated by the native geometry port. */
    int available = w->tunnels - w->tunnels_used;
    double force = available >= 2 ? 0 : available == 1 ? .4 : .7;
    if (csim_rng_unit(&w->offer_rng) < force) {
        w->offers[w->offers_n++] = 3;
        for (int i = 0; i < count; i++) if (kinds[i] == 3) {
            for (int j = i; j < count-1; j++) { kinds[j] = kinds[j+1]; weights[j] = weights[j+1]; }
            count--; break;
        }
    }
    while (w->offers_n < 2 && count > 0) {
        double total = 0;
        for (int i = 0; i < count; i++) total += weights[i];
        double draw = csim_rng_unit(&w->offer_rng) * total;
        int chosen = 0;
        while (chosen < count-1 && draw >= weights[chosen]) draw -= weights[chosen++];
        w->offers[w->offers_n++] = kinds[chosen];
        for (int i = chosen; i < count-1; i++) { kinds[i] = kinds[i+1]; weights[i] = weights[i+1]; }
        count--;
    }
}

int csim_native_choose(Csim *w, int index) {
    if (!w->week_pending || index < 0 || index >= w->offers_n) return -1;
    switch (w->offers[index]) {
        case 0: csim_unlock_line(w); break;
        case 2: w->carriages++; break;
        case 3: w->tunnels += 2; break;
        case 4: w->interchange_inventory++; break;
        default: return -1;
    }
    w->offers_n = 0;
    csim_native_week_grace(w);
    return 0;
}

int csim_native_offer_kind(const Csim *w, int index) {
    return w && index >= 0 && index < w->offers_n ? w->offers[index] : -1;
}
