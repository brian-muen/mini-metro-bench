# Third-party notices

This repository's own code is under the MIT licence in [`LICENSE`](LICENSE). Two kinds of material in it are not the project's own work, and the MIT licence does not grant any rights in the game data described below.

## python_mini_metro (MIT)

Much of the Python game in `src/` and its tests in `tests/game/` derive from [python_mini_metro](https://github.com/yanfengliu/python_mini_metro) by Yanfeng Liu, at commit `6c215b9` (2026-08-02). It is licensed under the MIT License, and its copyright notice is kept in `LICENSE`.

## Mini Metro game data (not licensed)

Mini Metro is a game by Dinosaur Polo Club, who own its name, art and content. This repository is an unofficial research project, not affiliated with or endorsed by Dinosaur Polo Club.

Mini Metro game data in the following files is the property of Dinosaur Polo Club:

- `data/cities/london.json` and `data/cities/nyc.json`: the game's city definitions
- `src/london_world.py` and `src/london_demand.py`: London's placement areas, zoom curve and daily demand
- `src/maps.py`: London's station schedule and special shapes
- `csim/src/native_city_data.h`, `csim/src/native_demand.c` and `csim/src/native_reset.c`: the same London data for the C simulation

That data remains Dinosaur Polo Club's. It is kept here for private research use only. It is not covered by this repository's licence, and you may not redistribute it under that licence.
