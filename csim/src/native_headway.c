/* headway.py at collaborator 2178707. Runs only for a train resting at a track
   endpoint. Geometry lengths are already cached by route construction. */
#include "csim.h"
#include "internal.h"
#include <math.h>

static double circuit_position(const Line *line, const Train *train) {
    double offset = train->along;
    for (int i = 0; i < train->seg; i++) offset += line->segs[i].length;
    if (train->forward) return offset;
    return (line->loop ? line->length : 2*line->length)-offset;
}

int csim_native_headway(const Csim *world, const Train *train) {
    if (train->speed != 0 || train->serving || train->line < 0 || train->line >= world->line_count) return 0;
    const Line *line = &world->lines[train->line];
    if (train->seg < 0 || train->seg >= line->seg_count || line->length <= 0) return 0;
    double along = train->along, length = line->segs[train->seg].length;
    if (along != 0 && along != length) return 0;
    int count = csim_trains_on(world,train->line);
    if (count < 2) return 0;
    double place = circuit_position(line,train);
    double circuit = line->length*(line->loop ? 1 : 2);
    double threshold = 0.8*line->length/count;
    for (int i = 0; i < world->train_count; i++) {
        const Train *other = &world->trains[i];
        if (other == train || other->line != train->line ||
            (line->loop && other->forward != train->forward)) continue;
        double gap = fmod(circuit_position(line,other)-place,circuit);
        if (gap < 0) gap += circuit;
        if ((gap > 0 || other < train) && gap < threshold) return 1;
    }
    return 0;
}
