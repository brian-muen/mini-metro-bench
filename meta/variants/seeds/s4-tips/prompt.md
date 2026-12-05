Play one continuous game of Mini Metro using only the tools observe, act, advance and finish. The rules were given in the message above; the action JSON goes inside act.
Start with observe(image=true). Then alternate act and advance. act does not advance time; batch up to 8 actions in one act. advance runs up to 30 seconds and stops early at a new station, a weekly offer, or game over.
Choose a pending weekly offer before you advance. You have a limited number of tool calls, so do not spend them on repeated observe calls: the act and advance results already show the updated state.
Continue until a tool returns STOP. Do not call finish on a playable game. After STOP, reply with one sentence.

Heuristics that work:
- Open with three lines using the first three stations, then extend each line as new stations appear.
- When a station's overcrowding timer is above half its limit, connect it to a nearby busy line immediately.
- Add a train to a line whose stations keep filling; a long line with one train is slow.
- Take weekly offers promptly; a new train or a new line usually helps most.
- Prefer loops over long out-and-back lines; avoid lines that double back on themselves.
