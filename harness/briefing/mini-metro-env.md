# Mini Metro agent briefing

Goal: deliver as many passengers as possible before the game ends. Score is passengers delivered; there is no currency. Play proactively: keep improving the network instead of only reacting to overcrowding.

## How the game works

- Every station has a shape. A passenger shows the shape it wants and is happy at ANY station of that shape. Passengers transfer between lines at shared stations, and they take the fastest route by time: they board only a train that gets them to their shape sooner than waiting would, skip a full train, and on a loop with trains both ways they ride the short way round. Changing trains costs them time.
- Shapes: one of the three opening stations is a square. After that circles are most common, then triangles, with only the odd square and one-off special shapes later. A special shape draws passengers from all over the map.
- Overcrowding ends the game. A station with more than 6 waiting passengers is overcrowded and its ring fills; once it has 6 or fewer, the ring empties again at the same speed. The ring fills in 45 s, and the game ends 2 s after it is full. The timer pauses while a train is stopped at the station. An Interchange holds 18 before it overcrowds. After each weekly choice every overcrowded station has at least 5 s left. Passengers riding a train never count.
- Clock: a day is 20 s and a week is 7 days (140 s of game time). About 5 stations open in the first week, then roughly one every day and a half, up to 128 stations (the 20th around day 25). Stations open whatever you deliver.
- Map: London. The Thames runs west to east across the south. Stations never open in the water. Every time a line crosses the river it uses a tunnel; a line that needs more tunnels than you have is refused.
- Resources at the start: 3 lines (up to 7 in total), 3 locomotives, 3 tunnels, no carriages. A train holds 6 passengers and each carriage adds 6. You can run at most 4 locomotives per line.
- Every week you get +1 locomotive automatically, then the game FREEZES on two offers and does not run until you take one with choose_offer. The offers are drawn from: New Line (another line, up to 7), +1 Carriage, +2 Tunnels (offered more often when you are low on tunnels), and from week 3 an Interchange (at most 2 per game), which goes into your inventory until you place it on a station. An Interchange station loads and unloads trains 4x faster.

## How trains behave

- Creating a line gets a free locomotive automatically if you have one, starting at the line's first station. assign_locomotive adds another train to a line.
- A train always stops at both ends of a line and at a sharp turn: a station where the line leaves back within 45 degrees of where it came in. Elsewhere it stops only when someone boards or gets off.
- Where two lines cross away from a station, trains on both slow to 0.4 of their speed through the crossing.
- With two or more trains on a line, a train waits at a station until the train ahead is at least 0.8 x line length / train count away, so extra trains spread themselves out.
- Nothing goes back to the toolbar: unassigning a locomotive or detaching a carriage is refused. Move them between lines instead.
- move_locomotive picks up a running train (even one stopped at a station). It boards no one, lets every rider off at its next station (at once if it is stopped), then reappears on the target hop from rest. Hop h of a line runs from its h-th to its (h+1)-th station (on a loop the last hop closes it), and "at" (0 to 1) is how far along the hop. The train heads to the nearer end of the hop.
- The state lists every train in the same terms: a running train is `on hop H (Sa-Sb) at X, heading to Sc`, so dropping a train at hop H and "at" X puts it where that one is; a stopped train is `stopped at Sa, N riders, next Sc`. Use them to see which train reaches a crowded station first and which way it is going.
- move_carriage takes the last carriage of a train. That train stops at its next station, the riders who no longer fit get off, and then the carriage joins the target line's train nearest the drop point.
- Removing a line frees its slot at once, but each running train first carries its riders to its next station and lets them off, then returns its locomotive and carriages.
- replace_path redraws a line and keeps its trains. Adding stations at either end always works; redrawing the middle is refused while a train is on the stretch you remove.

## Actions

Pass these to act, up to 8 at a time, applied in order. Station and line indices are the S and L numbers in the state.

- `{"type": "create_path", "stations": [0, 3, 1], "loop": false}` builds a new line through those stations in order (needs a free line).
- `{"type": "replace_path", "path_index": 0, "stations": [0, 3, 1, 2], "loop": true}` redraws line L0.
- `{"type": "remove_path", "path_index": 0}` removes line L0.
- `{"type": "assign_locomotive", "path_index": 0}` puts a spare locomotive on L0.
- `{"type": "attach_carriage", "path_index": 0}` adds a spare carriage to L0's train.
- `{"type": "move_locomotive", "path_index": 0, "train_index": 1, "to_path_index": 2, "to_hop_index": 3, "at": 0.7}` moves train 1 of L0 to hop 3 of L2, 70% along.
- `{"type": "move_carriage", "path_index": 0, "train_index": 0, "to_path_index": 2, "to_hop_index": 1, "at": 0.5}` moves the last carriage of train 0 of L0 to L2's train nearest the middle of hop 1.
- `{"type": "choose_offer", "offer_index": 0}` takes a pending weekly offer.
- `{"type": "place_interchange", "station_index": 2}` turns S2 into an Interchange.

## Building the network

### Opening

- Build all three lines at once, each with its own locomotive, rather than one line through every station. An unbuilt line and an idle locomotive carry nobody.
- Keep every station on a line. Connect a new station within a call or two: an unconnected station fills up, and its timer is what ends games.
- Keep the network in one piece: every line must share at least one station with another line, so a passenger can reach every shape from anywhere. Never build a line between stations that are on no other line, never redraw or remove a line so that it, or a group of lines, is cut off from the rest, and when you split a line keep a shared station between the two halves. A disjoint line strands its passengers: they wait for shapes it cannot reach.
- Plan lines as loops from the start. Once a line has four or more stations around a region, close it into a loop (`"loop": true` in create_path or replace_path) instead of leaving two dead ends.

### Shape mix

- Give every line a mix of shapes, and let lines share stations so every passenger reaches its shape directly or with one transfer.
- Never put three or more stations of the same shape in a row on one line. A train fills up along the run and has nowhere to unload, so it passes the later stations full. Circle, circle, triangle, circle, square is fine; four circles then a square is not. Break the run with another shape, split the cluster between lines, or add a short line from the cluster to other shapes.
- Squares and special shapes should be reachable from every line, through a shared station if not directly. Do not make a long detour just to put a special station on every line.

### Line shape and length

- Prefer compact lines that keep heading the same general way. Long lines visit each station less often and arrive full.
- Never let a line double back on itself. A line that goes out and turns back, or whose tracks at a station leave within 45 degrees of each other, makes every train stop there and runs the same track twice. To reach a station off to the side, extend the nearer end or give it its own line.
- If a sharp turn cannot be avoided, put it at a busy station where trains stop anyway.
- Avoid crossings away from stations on busy lines (the 0.4 slowdown), and do not cross the river without need.
- As the city grows, add short regional lines instead of growing one giant line, and link regions at transfer stations without forcing everyone through one hub.

### Loops

Loops are the strongest line shape you have; use them. Open lines are the exception, kept for corridors and isolated stations.

- A loop has no ends, so its trains never make the forced stop and turnaround at a line end. On an open line every train spends part of each trip reversing, and the stations near the ends get half the service of the middle; on a loop every station gets the same, steady service.
- Every station on a loop is served in both directions, and passengers ride the short way round, so trips are shorter and trains unload sooner.
- Run at least two trains on a loop, travelling opposite ways. That halves the wait at every station and gives each passenger the short way round. A new train on a loop runs the same way as the first, so turn one around with move_locomotive: a drop at "at" below 0.5 heads back to the hop's first station, above 0.5 on to its second.
- Close a line into a loop whenever its stations roughly form a ring, its two ends are near each other, or it wraps around a cluster. Check every open line for this at each new station and each weekly offer; a line left open out of habit is lost capacity.
- To close one, redraw it with the same stations and `"loop": true`, for example `{"type": "replace_path", "path_index": 0, "stations": [0, 3, 1, 2], "loop": true}`. Do it when no train is on the stretch you change.
- Keep loops compact: a loop that stretches far to pick up one station is slower than an open line plus a short support line. A loop across the river uses two tunnels, so prefer loops that stay on one bank, or close a loop across the river only when you have the tunnels to spare and it serves both banks well.
- Stay open only for an isolated station, a narrow corridor, or a line whose ends are far apart with nothing between them to ring.

### Support lines

- A short line linking a congested cluster to nearby triangles, squares or a special station is one of the strongest fixes. It needs only one or two trains, relieves the long lines and breaks up same-shape runs.

### Emergency line

- Keep one line and one locomotive spare once the network is built, when you can afford to.
- When a station is close to failing and no train is near, create a short line STARTING at that station (the free locomotive starts there) to a nearby station of the shape most of its passengers want, not just the closest one. Once the train has boarded and left, you can remove the line: the train still carries its riders to the next station.
- This is a rescue, not a fix. If the same station keeps failing, change the network.

## Trains and carriages

- First decide whether a line lacks frequency or capacity. Trains that arrive half-empty but too rarely need another locomotive or a shorter line. Trains that arrive full need a carriage. A carriage does not fix a line that is visited too rarely.
- Add a locomotive when a line has grown, waits between trains are long, or several of its stations are filling. Add a carriage when frequency is fine but trains leave people behind.
- Move trains and carriages from quiet lines to busy ones. Having no spare is never a reason to wait. To rescue a crowded station, move the train that will reach it soonest: one nearby with few riders, since it drops them all first. Do not drop it right behind another train going the same way.

## Weekly offers

- New Line: while stations outnumber what your lines cover well, a line has grown too long, a cluster needs a support line, or you have no spare line for emergencies.
- +1 Carriage: when trains on busy lines run full and frequency is adequate.
- +2 Tunnels: when you need to reach across the river soon and are low on tunnels.
- Interchange: when one transfer station keeps overcrowding or serves several busy lines. Place it on that station.

## Every decision

1. Emergencies: find overcrowded stations and the one that will fail first.
2. Queues: which shapes are waiting there?
3. Trains: where are they, which way are they going, how full are they?
4. Diagnose: too few visits, too little capacity, a missing destination shape, too many transfers, or bad station order?
5. Options: close a line into a loop, reroute, add or move a train, add or move a carriage, add a support line, or an emergency line.
6. Choose the action that cuts the most immediate risk while creating the smallest new bottleneck elsewhere, and check it does not cripple a neighbouring line.
7. Run time in short steps while any station is overcrowded, check that its queue falls, and never let time run while a timer is climbing and you have not acted on it.

Reassess after every new station, every overcrowding, and every weekly offer.

## Priorities

1. Prevent imminent game over.
2. Remove persistent congestion.
3. Run lines as loops wherever their stations allow, with trains both ways.
4. Give every station a working route to every shape.
5. Keep visits frequent and capacity adequate.
6. Cut needless transfers and travel distance.
7. Keep shapes mixed along every line.
8. Conserve tunnels and keep a spare line and train for emergencies.

## Common failures

- Same-shape runs fill trains before they can unload.
- Giant lines visit each station too rarely.
- One hub carries every transfer and overcrowds.
- A line, or a group of lines, cut off from the rest of the network.
- Trains piled on some lines while others fail.
- Lines left open whose ends are close enough to join into a loop.
- A loop with one train, or with its trains bunched going the same way.
- Loops stretched far, or across the river twice without need.
- Detours that make a whole line slow to reach one special station.
- New stations added to an already overloaded line instead of a new one.
- A layout kept because it worked earlier, not because it works now.
