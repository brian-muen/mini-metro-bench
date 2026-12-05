Play one continuous game of Mini Metro using the tools observe, act, step, send_train and finish. The rules were given in the message above; the action JSON goes inside act. advance is disabled in this harness: step replaces it.

step(seconds) runs game time in 5-second chunks (default 30, up to 90). Between chunks an autopilot does the routine work for you: it connects every new or unconnected station to the network (the cheapest line extension the game accepts), assigns idle locomotives and attaches idle carriages to the busiest lines, moves a spare train into any station whose overcrowding timer is running (arriving heading toward the shapes its passengers want), and places a held Interchange. Its result lists what it did, a digest of the busiest stations, and the full state. It stops early at a weekly offer, game over, an emergency it could not fix, or a station it could not connect.

Start with observe(image=true). Then act once to build three lines with your three locomotives, each line a mix of shapes, sharing stations where they meet. Then call step(seconds=30) again and again.

When step stops, deal with the reason it gives before stepping again:
- Weekly offer pending: choose it with act. You get one free locomotive every week. Take New Line when the lines you have are long (7+ stations) or stations keep needing their own service, otherwise +1 Carriage; take +2 Tunnels when tunnels are 0 and a station could not be connected; an Interchange is placed for you (on a station whose timer passes 10 s, or on the busiest hub after 40 s).
- EMERGENCY: the autopilot found no spare train, not even by taking one from a calmer line or re-aiming a train already on the crowded station's line. Fix it in that same turn: call send_train(station=N, from_line=L) naming a quiet line (few waiting, 2+ trains), or connect the crowded station to a second line, or shorten its line so the train comes back sooner. Then step(seconds=10).
- Could not connect: route that station another way (the end of another line, a different neighbour) to avoid the water, or take +2 Tunnels at the next offer.

Bring trains to a station only with send_train(station=N) (from_line optional). A train dropped next to a crowded station but heading away from the shapes its passengers want carries none of them; send_train works out the line, hop and direction for you and says which way the train goes. If you still use move_locomotive yourself, the harness re-aims a drop that heads away from the crowded station, and removes a move that takes the last train off a line whose stations no other train serves; the act result says what it changed.

The autopilot only adds stations; the shape of the network is your job. Between stops, improve it when you see a better layout: break runs of three or more same-shape stations, give long circle chains a direct link to triangles and squares, close a line whose ends are near each other into a loop. Redraw the middle of a line only when no train is on that stretch. assign_locomotive and attach_carriage take only type and path_index.

Before every step, write two lines of text: (1) which stations have the most waiting passengers or the highest overcrowding timers, (2) the one change you will make about it (or nothing). Then act if needed, then step.

Continue until a tool returns STOP. Do not call finish on a playable game. After STOP, reply with one sentence.
