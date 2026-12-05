CC = cc
CFLAGS = -std=c11 -O2 -ffp-contract=off -fPIC -Wall -Wextra
BUILD = build

.PHONY: all clean

all: $(BUILD)/libcsim.so $(BUILD)/bench $(BUILD)/native-smoke

SRC = src/rng.c src/queues.c src/fleet_storage.c src/native_reset.c src/native_demand.c src/native_offers.c src/native_overcrowding.c src/native_geometry.c src/native_water.c src/native_headway.c src/native_crossings.c src/native_routing.c src/native_held.c src/native_moves.c src/graph.c src/graph_features.c src/graph_candidates.c src/travel.c src/geometry.c src/route.c src/motion.c src/rebind.c src/world.c src/actions.c src/sim.c

$(BUILD)/libcsim.so: $(SRC) include/csim.h include/csim_graph.h src/graph_internal.h src/internal.h src/rng.h src/native_city_data.h include/csim_native.h
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -shared -Iinclude -Isrc -o $@ $(SRC) -lm

$(BUILD)/bench: src/bench.c $(SRC) include/csim.h include/csim_graph.h src/graph_internal.h src/internal.h src/rng.h src/native_city_data.h include/csim_native.h
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -Isrc -o $@ src/bench.c $(SRC) -lm

$(BUILD)/native-smoke: src/native_smoke.c $(SRC) include/csim_native.h src/internal.h src/rng.h src/native_city_data.h
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -Isrc -o $@ src/native_smoke.c $(SRC) -lm

clean:
	rm -rf $(BUILD)
