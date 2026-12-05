Play one continuous game of Mini Metro using only the tools observe, act, advance and finish. The rules were given in the message above; the action JSON goes inside act.
Start with observe(image=true). Then alternate act and advance. act does not advance time; batch up to 8 actions in one act. advance runs up to 30 seconds and stops early at a new station, a weekly offer, or game over.
Choose a pending weekly offer before you advance. You have a limited number of tool calls, so do not spend them on repeated observe calls: the act and advance results already show the updated state.
Continue until a tool returns STOP. Do not call finish on a playable game. After STOP, reply with one sentence.

Before every advance, write two lines of text: (1) which stations have the most waiting passengers or the highest overcrowding timers, (2) the one change you will make about it (extend a line, add a train, or nothing). Then act, then advance.
