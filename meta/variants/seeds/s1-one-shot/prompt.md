Play one continuous game of Mini Metro using only the tools observe, act, advance and finish. The rules were given in the message above; the action JSON goes inside act.
Start with observe(image=true). Then alternate act and advance. act does not advance time; batch up to 8 actions in one act. advance runs up to 30 seconds and stops early at a new station, a weekly offer, or game over.
Choose a pending weekly offer before you advance. You have a limited number of tool calls, so do not spend them on repeated observe calls: the act and advance results already show the updated state.
Continue until a tool returns STOP. Do not call finish on a playable game. After STOP, reply with one sentence.

Worked example 1 (a strong game by gpt-6.1-sol, an older rules version):
act plan='Run three short overlapping services, extending each into a separate district as stations appear.' actions=[{"type":"create_path","stations":[0,1,2]},{"type":"create_path","stations":[0,2]},{"type":"create_path","stations":[1,2]}]
advance 30s -> t=13s delivered=0
act actions=[{"type":"replace_path","path_index":2,"stations":[1,2,3]}]
advance 30s -> t=41s delivered=6
act actions=[{"type":"replace_path","path_index":1,"stations":[0,2,4]}]
advance 30s -> t=68s delivered=17
act actions=[{"type":"replace_path","path_index":1,"stations":[5,0,2,4]}]
advance 30s -> t=96s delivered=27
act actions=[{"type":"replace_path","path_index":2,"stations":[6,1,2,3]}]
advance 30s -> t=123s delivered=36
act actions=[{"type":"replace_path","path_index":0,"stations":[7,0,1,2]}]
advance 30s -> t=140s delivered=39
act plan='Add a western direct service through the square; keep eastern lines short and expand at endpoints.' actions=[{"type":"choose_offer","offer_index":0},{"type":"create_path","stations":[5,7,2,4,3]}]
advance 30s -> t=163s delivered=49
act actions=[{"type":"replace_path","path_index":0,"stations":[7,0,1,2,8]}]
advance 30s -> t=187s delivered=62
act actions=[{"type":"replace_path","path_index":2,"stations":[9,6,1,2,3]}]
advance 30s -> t=208s delivered=72
act actions=[{"type":"replace_path","path_index":2,"stations":[10,9,6,1,2,3]}]
advance 30s -> t=238s delivered=92
advance 30s -> t=242s delivered=93
act actions=[{"type":"replace_path","path_index":0,"stations":[11,7,0,1,2,8]}]
advance 30s -> t=269s delivered=110
act actions=[{"type":"replace_path","path_index":3,"stations":[12,5,7,2,4,3]}]
advance 30s -> t=280s delivered=122
act actions=[{"type":"choose_offer","offer_index":0},{"type":"create_path","stations":[10,9,6,11,0]}]
advance 30s -> t=302s delivered=137
act actions=[{"type":"replace_path","path_index":3,"stations":[13,12,5,7,2,4,3]}]
advance 30s -> t=325s delivered=151
act actions=[{"type":"replace_path","path_index":4,"stations":[10,9,6,11,0,14]}]
advance 30s -> t=348s delivered=168
act actions=[{"type":"replace_path","path_index":1,"stations":[5,0,2,4,8]},{"type":"replace_path","path_index":4,"stations":[10,9,6,11,0,14,15]}]
advance 30s -> t=378s delivered=193
advance 30s -> t=381s delivered=196
act actions=[{"type":"replace_path","path_index":2,"stations":[16,10,9,6,1,2,3]}]
advance 30s -> t=403s delivered=210
act actions=[{"type":"replace_path","path_index":3,"stations":[17,13,12,5,7,2,4,3]}]
advance 30s -> t=420s delivered=224
act plan='New southern service connects the diamond, square and triangle; western queues need next capacity investment.' actions=[{"type":"choose_offer","offer_index":0},{"type":"create_path","stations":[14,15,18,11,8,2]}]
(first 40 calls shown, 224 delivered by then; the full game reached 1105 delivered by game over after 105 tool calls)
