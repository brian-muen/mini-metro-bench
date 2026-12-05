// Candidate r3-b: r1-a autopilot + r3-a aiming + escalation (fleet options before an emergency is handed back) + r2-b strip guard.
// Registers one tool, `step`, that replaces `advance`. It runs game time in short chunks and, between
// chunks, does deterministic housekeeping the player model kept neglecting in round-0 trajectories:
// connect every unconnected station, put idle locomotives and carriages to work, rescue a station
// whose overcrowding timer is running by moving a spare train onto the hop leading into it, and place
// a held Interchange. It hands control back to the model at weekly offers, game over, an emergency it
// could not fix, a station it could not connect, or when the requested time has run.
// Everything is computed from the game's own state text; the game is only touched through metroCall.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

// ---------------------------------------------------------------- state parsing

export type Station = {
  id: number;
  shape: string;
  x: number;
  y: number;
  waiting: number;
  wants: Record<string, number>;
  timer: number;
  limit: number;
  interchange: boolean;
};
export type Train = { idx: number; status: string; riders: number; at?: number };
export type Line = {
  id: number;
  stations: number[];
  loop: boolean;
  trains: number;
  carriages: number;
  trainList: Train[];
};
export type State = {
  over: boolean;
  time: number;
  delivered: number;
  stations: Map<number, Station>;
  lines: Line[];
  locos: number;
  carriages: number;
  tunnels: number;
  linesUsed: number;
  linesUnlocked: number;
  offerPending: boolean;
  offers: string;
  interchanges: number;
  text: string;
};

export function parseState(text: string): State {
  const stations = new Map<number, Station>();
  const stRe =
    /^S(\d+) (INTERCHANGE )?(\w+) at \((-?[\d.]+), (-?[\d.]+)\); waiting: (.*?); overcrowding timer ([\d.]+) of ([\d.]+) s/gm;
  let m: RegExpExecArray | null;
  while ((m = stRe.exec(text))) {
    const wants: Record<string, number> = {};
    let waiting = 0;
    if (m[6] !== "none") {
      for (const part of m[6].split(",")) {
        const w = /(\w+) x(\d+)/.exec(part.trim());
        if (w) {
          wants[w[1]] = (wants[w[1]] ?? 0) + Number(w[2]);
          waiting += Number(w[2]);
        }
      }
    }
    stations.set(Number(m[1]), {
      id: Number(m[1]),
      shape: m[3],
      x: Number(m[4]),
      y: Number(m[5]),
      waiting,
      wants,
      timer: Number(m[7]),
      limit: Number(m[8]),
      interchange: !!m[2],
    });
  }
  const lines: Line[] = [];
  const lnRe = /^L(\d+): stations \[([\d,\s]*)\]([^\n]*?); trains (\d+), carriages (\d+)([^\n]*)$/gm;
  while ((m = lnRe.exec(text))) {
    const trainList: Train[] = [];
    const tRe = /train (\d+) (running, (\d+) riders|stopped at S(\d+)|moving to another spot|[a-z][^,]*)/g;
    let t: RegExpExecArray | null;
    while ((t = tRe.exec(m[6]))) {
      const status = t[2].startsWith("running")
        ? "running"
        : t[2].startsWith("stopped")
          ? "stopped"
          : t[2].startsWith("moving")
            ? "moving"
            : "other";
      trainList.push({ idx: Number(t[1]), status, riders: t[3] !== undefined ? Number(t[3]) : status === "stopped" ? 3 : 6, at: t[4] !== undefined ? Number(t[4]) : undefined });
    }
    lines.push({
      id: Number(m[1]),
      stations: m[2]
        .split(",")
        .map((s) => s.trim())
        .filter((s) => s.length)
        .map(Number),
      loop: /loop/i.test(m[3]),
      trains: Number(m[4]),
      carriages: Number(m[5]),
      trainList,
    });
  }
  const num = (re: RegExp, d = 0) => {
    const r = re.exec(text);
    return r ? Number(r[1]) : d;
  };
  const lu = /lines in use: (\d+) of (\d+) unlocked/.exec(text);
  const offersM = /Offers: ([^\n]*)/.exec(text);
  return {
    over: /GAME OVER/.test(text) || /^STOP/m.test(text),
    time: num(/Game time ([\d.]+) s/),
    delivered: num(/Delivered (\d+)/),
    stations,
    lines,
    locos: num(/locomotives available: (\d+)/),
    carriages: num(/carriages available: (\d+)/),
    tunnels: num(/tunnels available: (\d+)/),
    linesUsed: lu ? Number(lu[1]) : lines.length,
    linesUnlocked: lu ? Number(lu[2]) : 3,
    offerPending: /WEEKLY UPGRADE PENDING/.test(text),
    offers: offersM ? offersM[1] : "",
    interchanges: num(/Interchanges in inventory: (\d+)/),
    text,
  };
}

// ---------------------------------------------------------------- geometry helpers

const dist = (a: Station, b: Station) => Math.hypot(a.x - b.x, a.y - b.y);

// Angle in degrees at `at` between the directions to `p` and to `q` (180 = straight through).
function angleAt(at: Station, p: Station, q: Station): number {
  const ax = p.x - at.x, ay = p.y - at.y, bx = q.x - at.x, by = q.y - at.y;
  const na = Math.hypot(ax, ay), nb = Math.hypot(bx, by);
  if (na === 0 || nb === 0) return 180;
  const c = Math.max(-1, Math.min(1, (ax * bx + ay * by) / (na * nb)));
  return (Math.acos(c) * 180) / Math.PI;
}

function maxShapeRun(seq: number[], S: Map<number, Station>): number {
  let best = 0, run = 0, prev = "";
  for (const id of seq) {
    const sh = S.get(id)?.shape ?? "?";
    run = sh === prev ? run + 1 : 1;
    prev = sh;
    best = Math.max(best, run);
  }
  return best;
}

function sharpTurns(seq: number[], loop: boolean, S: Map<number, Station>): number {
  let n = 0;
  const L = seq.length;
  for (let i = 0; i < L; i++) {
    if (!loop && (i === 0 || i === L - 1)) continue;
    const a = S.get(seq[(i - 1 + L) % L]), b = S.get(seq[i]), c = S.get(seq[(i + 1) % L]);
    if (a && b && c && angleAt(b, a, c) < 45) n++;
  }
  return n;
}

function lineLength(l: Line, S: Map<number, Station>): number {
  let len = 0;
  const seq = l.stations;
  for (let i = 0; i + 1 < seq.length; i++) {
    const a = S.get(seq[i]), b = S.get(seq[i + 1]);
    if (a && b) len += dist(a, b);
  }
  if (l.loop && seq.length > 2) {
    const a = S.get(seq[seq.length - 1]), b = S.get(seq[0]);
    if (a && b) len += dist(a, b);
  }
  return len;
}

export function connectedSet(st: State, needTrains = false): Set<number> {
  const s = new Set<number>();
  for (const l of st.lines) if (!needTrains || l.trains > 0) for (const id of l.stations) s.add(id);
  return s;
}

// ---------------------------------------------------------------- candidate generators

export type Cand = { action: any; cost: number; desc: string };

// Ways to put unconnected station `u` on the network, cheapest first.
export function connectCandidates(st: State, uId: number): Cand[] {
  const S = st.stations;
  const u = S.get(uId);
  if (!u) return [];
  const out: Cand[] = [];
  const quality = (seq: number[], loop: boolean, old: number[], oldLoop: boolean) => {
    let pen = 0;
    const turnsAdded = sharpTurns(seq, loop, S) - sharpTurns(old, oldLoop, S);
    if (turnsAdded > 0) pen += 450 * turnsAdded;
    const run = maxShapeRun(seq, S);
    if (run >= 3 && run > maxShapeRun(old, S)) pen += 250;
    return pen;
  };
  for (const l of st.lines) {
    const seq = l.stations;
    if (!seq.length) continue;
    const lenFactor = 1 + 0.04 * seq.length + (l.trains === 0 ? 0.6 : 0);
    const mk = (stations: number[], desc: string, base: number) => {
      const action = { type: "replace_path", path_index: l.id, stations, loop: l.loop };
      out.push({ action, cost: base * lenFactor + quality(stations, l.loop, seq, l.loop), desc: `L${l.id} ${desc}` });
    };
    const first = S.get(seq[0]), last = S.get(seq[seq.length - 1]);
    if (!l.loop) {
      if (last) mk([...seq, uId], `append after S${last.id}`, dist(last, u));
      if (first) mk([uId, ...seq], `prepend before S${first.id}`, dist(first, u));
    }
    const hops = l.loop ? seq.length : seq.length - 1;
    for (let i = 0; i < hops; i++) {
      const a = S.get(seq[i]), b = S.get(seq[(i + 1) % seq.length]);
      if (!a || !b) continue;
      const detour = dist(a, u) + dist(u, b) - dist(a, b);
      const ns = [...seq.slice(0, i + 1), uId, ...seq.slice(i + 1)];
      // inserting into the middle is refused while a train is on that stretch; small extra cost
      mk(ns, `insert between S${a.id} and S${b.id}`, detour + 60);
    }
  }
  if (st.linesUsed < st.linesUnlocked && st.locos > 0) {
    // a new short line from u to the nearest station of another shape
    let best: Station | null = null;
    for (const s of S.values()) {
      if (s.id === uId || s.shape === u.shape) continue;
      if (!best || dist(u, s) < dist(u, best)) best = s;
    }
    if (best) {
      out.push({
        action: { type: "create_path", stations: [uId, best.id], loop: false },
        cost: dist(u, best) + 150,
        desc: `new line S${uId}-S${best.id}`,
      });
    }
  }
  out.sort((a, b) => a.cost - b.cost);
  return out;
}

// Hop index and drop point that put a train just before station k on line l, heading into k.
export function hopInto(l: Line, k: number): { hop: number; at: number } | null {
  const i = l.stations.indexOf(k);
  if (i < 0) return null;
  const n = l.stations.length;
  if (n < 2) return null;
  if (i > 0) return { hop: i - 1, at: 0.9 }; // heads on to the hop's second station = k
  if (l.loop) return { hop: n - 1, at: 0.9 }; // closing hop ends at stations[0]
  return { hop: 0, at: 0.1 }; // nearer end of hop 0 is stations[0] = k
}

// ---------------------------------------------------------------- aiming (round 3)
// A dropped train heads to the nearer end of its hop (at >= 0.5: the hop's second station) and then keeps going the
// same way, turning back at a line end. Passengers board only a train that takes them toward their shape, so a drop
// that arrives at a crowded station heading away from the shapes its passengers want relieves nothing.

// The station a drop on (hop, at) heads into, then the stations the train serves after it, in order.
export function travelAfter(l: Line, hop: number, at: number): { next: number; after: number[] } | null {
  const seq = l.stations;
  const n = seq.length;
  const hops = l.loop ? n : n - 1;
  if (n < 2 || !Number.isInteger(hop) || hop < 0 || hop >= hops) return null;
  const idx = at >= 0.5 ? (hop + 1) % n : hop;
  let dir = at >= 0.5 ? 1 : -1;
  const next = seq[idx];
  const after: number[] = [];
  if (l.loop) {
    for (let j = 1; j < n; j++) after.push(seq[(((idx + dir * j) % n) + n) % n]);
    return { next, after };
  }
  if (idx + dir < 0 || idx + dir >= n) dir = -dir; // the train turns back at a line end
  for (let j = idx + dir; j >= 0 && j < n; j += dir) after.push(seq[j]);
  return { next, after };
}

// Share of the passengers waiting at k that a train on line l serving `after` (in that order) takes toward their
// shape: 1 when a station of that shape is ahead, 0.6 when a station ahead is shared with another staffed line that
// reaches the shape (one transfer), halved for the far half of a loop.
export function reachScore(st: State, k: number, after: number[], l: Line): number {
  const s = st.stations.get(k);
  if (!s || s.waiting === 0) return 0;
  let tot = 0;
  for (const [w, c] of Object.entries(s.wants)) {
    let best = 0;
    after.forEach((id, j) => {
      const wt = l.loop && j >= Math.ceil(after.length / 2) ? 0.5 : 1;
      const x = st.stations.get(id);
      if (!x || best >= wt) return;
      if (x.shape === w) best = wt;
      else if (
        best < 0.6 * wt &&
        st.lines.some((o) => o.id !== l.id && o.trains > 0 && o.stations.includes(id) && o.stations.some((q) => q !== id && st.stations.get(q)?.shape === w))
      )
        best = 0.6 * wt;
    });
    tot += c * best;
  }
  return tot / s.waiting;
}

// The (at most two) drops that bring a train into station k on line l: arriving from the previous station
// (it then carries on toward the line's later stations) or from the next one (toward the earlier stations).
export function dropsInto(l: Line, k: number): { hop: number; at: number }[] {
  const i = l.stations.indexOf(k);
  const n = l.stations.length;
  if (i < 0 || n < 2) return [];
  const out: { hop: number; at: number }[] = [];
  if (i > 0) out.push({ hop: i - 1, at: 0.9 });
  else if (l.loop) out.push({ hop: n - 1, at: 0.9 });
  if (i < n - 1 || l.loop) out.push({ hop: i, at: 0.1 });
  return out;
}

export type Aim = { hop: number; at: number; score: number; toward: number[] };
// Best drop into k on l, judged by reachScore of the stations the train serves after k.
export function bestDrop(st: State, l: Line, k: number): Aim | null {
  let best: Aim | null = null;
  for (const d of dropsInto(l, k)) {
    const tr = travelAfter(l, d.hop, d.at);
    if (!tr || tr.next !== k) continue;
    const score = reachScore(st, k, tr.after, l);
    if (!best || score > best.score + 1e-9) best = { ...d, score, toward: tr.after.slice(0, 3) };
  }
  return best;
}

export const isCrowded = (s: Station | undefined) => !!s && (s.timer > 0 || s.waiting > (s.interchange ? 18 : 6));

// Re-aim the player's own move_locomotive drops: a drop whose hop's departure end is the crowded station (the
// hop arithmetic was off by one), or one that arrives at a crowded station heading away from the shapes its
// passengers want, is moved to the best drop into that station on the same line. Returns the rewritten list.
export function aimActions(st: State, acts: any[]): { acts: any[]; notes: string[] } {
  const notes: string[] = [];
  const out = acts.map((a) => {
    if (a?.type !== "move_locomotive" || a.to_hop_index === undefined) return a;
    const T = st.lines.find((l) => l.id === a.to_path_index);
    if (!T) return a;
    const at = Number(a.at ?? 0.5);
    const tr = travelAfter(T, Number(a.to_hop_index), at);
    if (!tr) return a;
    const n = T.stations.length;
    const h = Number(a.to_hop_index);
    const other = at >= 0.5 ? T.stations[h] : T.stations[(h + 1) % n];
    const S = st.stations;
    let k: number | null = null;
    if (isCrowded(S.get(tr.next))) k = tr.next;
    else if (isCrowded(S.get(other))) k = other;
    if (k === null) return a;
    const best = bestDrop(st, T, k);
    if (!best || (best.hop === h && Math.abs(best.at - at) < 0.3)) return a;
    const cur = k === tr.next ? reachScore(st, k, tr.after, T) : -1;
    if (k === tr.next && best.score < cur + 0.25) return a;
    const fixed = { ...a, to_hop_index: best.hop, at: best.at };
    notes.push(
      k === tr.next
        ? `move to L${T.id} hop ${h} at ${at} reached S${k} heading toward S${tr.after.slice(0, 3).join(", S")}, where only ${Math.round(100 * cur)}% of its passengers' shapes lie; re-aimed to hop ${best.hop} at ${best.at} (heading on toward S${best.toward.join(", S")}, ${Math.round(100 * best.score)}%).`
        : `move to L${T.id} hop ${h} at ${at} would have headed into S${tr.next} (not crowded), away from crowded S${k}; re-aimed to hop ${best.hop} at ${best.at}, into S${k} heading on toward S${best.toward.join(", S")}.`,
    );
    return fixed;
  });
  return { acts: out, notes };
}

// Stations served only by `l` (no other line with a train passes them).
export function orphansOf(st: State, l: Line): number[] {
  return l.stations.filter((id) => !st.lines.some((o) => o.id !== l.id && o.trains > 0 && o.stations.includes(id)));
}

function lineLoad(l: Line, S: Map<number, Station>): number {
  let w = 0, t = 0;
  for (const id of l.stations) {
    const s = S.get(id);
    if (!s) continue;
    w += s.waiting;
    t = Math.max(t, s.timer);
  }
  return w + 4 * t;
}

// Lines that can give up a train without leaving any station unserved, best donor first.
export function donorTrains(st: State, exclude: Set<number>, targetLine: number): { line: Line; train: Train; score: number }[] {
  const S = st.stations;
  const out: { line: Line; train: Train; score: number }[] = [];
  for (const l of st.lines) {
    if (l.trains === 0) continue;
    const lineMaxTimer = Math.max(0, ...l.stations.map((id) => S.get(id)?.timer ?? 0));
    if (lineMaxTimer > 3) continue;
    let ok = l.trains >= 2;
    if (!ok) {
      // a single-train line is a donor only if every one of its stations is on another line with a train
      ok = l.stations.every((id) => st.lines.some((o) => o.id !== l.id && o.trains > 0 && o.stations.includes(id)));
    }
    if (!ok) continue;
    if (l.stations.some((id) => exclude.has(id)) && l.id !== targetLine) {
      // a line through the crowded station keeps its trains unless it is the target itself
      continue;
    }
    for (const tr of l.trainList) {
      if (tr.status === "moving" || tr.status === "other") continue;
      const score = tr.riders + lineLoad(l, S) / Math.max(1, l.trains) / 4 + (l.id === targetLine ? 2 : 0);
      out.push({ line: l, train: tr, score });
    }
  }
  out.sort((a, b) => a.score - b.score);
  return out;
}

// Candidate actions (each a short list of actions applied in one act) that bring a train to station k.
export function rescueCandidates(st: State, k: number): { actions: any[]; desc: string }[] {
  const S = st.stations;
  const lines = st.lines.filter((l) => l.stations.includes(k) && l.stations.length >= 2);
  if (!lines.length) return [];
  // aim first: the line and direction that carry most of k's waiting passengers toward their shapes
  const aim = new Map(lines.map((l) => [l.id, bestDrop(st, l, k)]));
  const bin = (l: Line) => Math.round(4 * (aim.get(l.id)?.score ?? 0));
  lines.sort((a, b) => bin(b) - bin(a) || a.trains - b.trains || lineLength(a, S) - lineLength(b, S));
  const out: { actions: any[]; desc: string }[] = [];
  for (const T of lines) {
    if (T.trains >= 4) continue;
    const h = aim.get(T.id);
    if (!h) continue;
    if (st.locos > 0) {
      out.push({
        actions: [
          { type: "assign_locomotive", path_index: T.id },
          { type: "move_locomotive", path_index: T.id, train_index: T.trains, to_path_index: T.id, to_hop_index: h.hop, at: h.at },
        ],
        desc: `spare locomotive onto L${T.id} hop ${h.hop} at ${h.at} heading into S${k} then on toward S${h.toward.join(", S")} (${Math.round(100 * h.score)}% of its passengers' shapes that way)`,
      });
    }
    for (const d of donorTrains(st, new Set([k]), T.id).slice(0, 4)) {
      out.push({
        actions: [
          {
            type: "move_locomotive",
            path_index: d.line.id,
            train_index: d.train.idx,
            to_path_index: T.id,
            to_hop_index: h.hop,
            at: h.at,
          },
        ],
        desc: `train ${d.train.idx} of L${d.line.id} (${d.train.riders} riders) onto L${T.id} hop ${h.hop} at ${h.at} heading into S${k} then on toward S${h.toward.join(", S")} (${Math.round(100 * h.score)}% of its passengers' shapes that way)`,
      });
    }
  }
  return out;
}

// Round 3 (r3-b) escalation: fleet options the normal rescue refuses, tried before an emergency is handed to the
// player. (a) a train from a line not through k with 2+ trains whose worst timer is well below k's, calmest first,
// or from a one-train line whose stations are all served by other staffed lines; (b) re-aim a train already on a
// line through k (fewest riders) so it arrives at k heading toward its passengers' shapes.
export function escalationCandidates(st: State, k: number): { actions: any[]; desc: string }[] {
  const S = st.stations;
  const s = S.get(k);
  if (!s) return [];
  const through = st.lines.filter((l) => l.stations.includes(k) && l.stations.length >= 2);
  // a train already standing at k is serving it (the timer pauses while it is stopped there)
  if (through.some((l) => l.trainList.some((t) => t.status === "stopped" && t.at === k))) return [];
  const aims = through
    .map((l) => ({ l, aim: bestDrop(st, l, k) }))
    .filter((x) => x.aim !== null)
    .sort((a, b) => Math.round(4 * b.aim!.score) - Math.round(4 * a.aim!.score) || a.l.trains - b.l.trains);
  const out: { actions: any[]; desc: string }[] = [];
  const worstOf = (l: Line) => Math.max(0, ...l.stations.map((id) => S.get(id)?.timer ?? 0));
  const donors = st.lines
    .filter((l) => !l.stations.includes(k) && l.trains > 0)
    .filter((l) => (l.trains >= 2 ? worstOf(l) < s.timer - 5 : orphansOf(st, l).length === 0 && worstOf(l) < s.timer - 5))
    .sort((a, b) => worstOf(a) - worstOf(b) || b.trains - a.trains);
  for (const { l: T, aim } of aims) {
    if (T.trains >= 4) continue;
    for (const d of donors.slice(0, 3)) {
      const t = d.trainList.filter((x) => x.status === "running" || x.status === "stopped").sort((a, b) => a.riders - b.riders)[0];
      if (!t) continue;
      out.push({
        actions: [{ type: "move_locomotive", path_index: d.id, train_index: t.idx, to_path_index: T.id, to_hop_index: aim!.hop, at: aim!.at }],
        desc: `escalation: train ${t.idx} of L${d.id} (${t.riders} riders, its worst timer ${worstOf(d).toFixed(0)} s) onto L${T.id} hop ${aim!.hop} at ${aim!.at} into S${k} then on toward S${aim!.toward.join(", S")} (${Math.round(100 * aim!.score)}%)`,
      });
    }
  }
  for (const { l: T, aim } of aims) {
    const t = T.trainList.filter((x) => x.status === "running" || x.status === "stopped").sort((a, b) => a.riders - b.riders)[0];
    if (!t || t.riders > 3) continue;
    out.push({
      actions: [{ type: "move_locomotive", path_index: T.id, train_index: t.idx, to_path_index: T.id, to_hop_index: aim!.hop, at: aim!.at }],
      desc: `escalation: re-aimed train ${t.idx} of L${T.id} (${t.riders} riders) to hop ${aim!.hop} at ${aim!.at}, into S${k} then on toward S${aim!.toward.join(", S")} (${Math.round(100 * aim!.score)}%)`,
    });
  }
  return out;
}

// Simulate the train counts through a list of player actions and drop moves that strand stations (the last train
// of a line that alone serves them) or touch a train already being moved (ported from r2-b).
export function guardActions(st: State, acts: any[]): { kept: any[]; notes: string[] } {
  const trains = new Map(st.lines.map((l) => [l.id, l.trains]));
  const moved = new Set<string>();
  for (const l of st.lines) for (const t of l.trainList) if (t.status === "moving") moved.add(`${l.id}:${t.idx}`);
  const kept: any[] = [];
  const notes: string[] = [];
  for (const a of acts) {
    if (a?.type === "move_locomotive" && a.path_index !== a.to_path_index) {
      const src = st.lines.find((l) => l.id === a.path_index);
      if (src && moved.has(`${src.id}:${a.train_index}`)) {
        notes.push(`${JSON.stringify(a)}: train ${a.train_index} of L${src.id} is already being moved; wait for it to arrive.`);
        continue;
      }
      if (src && (trains.get(src.id) ?? 0) <= 1) {
        const view: State = { ...st, lines: st.lines.map((l) => ({ ...l, trains: trains.get(l.id) ?? l.trains })) };
        const orphans = orphansOf(view, { ...src, trains: trains.get(src.id) ?? src.trains });
        if (orphans.length) {
          notes.push(
            `${JSON.stringify(a)}: it takes the last train of L${src.id}, and ${orphans.map((x) => `S${x}`).join(", ")} would then have no train at all. Take a train from a line with 2 or more trains (send_train picks one), or connect those stations to another line first.`,
          );
          continue;
        }
      }
      if (src) {
        trains.set(src.id, (trains.get(src.id) ?? 1) - 1);
        trains.set(a.to_path_index, (trains.get(a.to_path_index) ?? 0) + 1);
      }
    }
    kept.push(a);
  }
  return { kept, notes };
}

// Best line for an extra locomotive: trainless lines first, then the most loaded line per train.
export function locoTargets(st: State): Line[] {
  const S = st.stations;
  return st.lines
    .filter((l) => l.trains < 4 && l.stations.length >= 2)
    .map((l) => ({ l, score: l.trains === 0 ? 1e6 + lineLoad(l, S) : (lineLoad(l, S) + lineLength(l, S) / 400) / l.trains }))
    .sort((a, b) => b.score - a.score)
    .map((x) => x.l);
}

export function carriageTargets(st: State): Line[] {
  const S = st.stations;
  return st.lines
    .filter((l) => l.trains > 0)
    .map((l) => ({ l, score: (lineLoad(l, S) + lineLength(l, S) / 400) / (l.trains + l.carriages) }))
    .sort((a, b) => b.score - a.score)
    .map((x) => x.l);
}

// ---------------------------------------------------------------- live game wrapper

type Call = (name: string, args: object) => Promise<any>;

// True when the first action listed under "Last turn results" was accepted.
export function firstResultAccepted(text: string): boolean {
  const i = text.indexOf("Last turn results");
  if (i < 0) return false;
  const first = text
    .slice(i)
    .split("\n")
    .find((x) => /^(ACCEPTED|REJECTED)/.test(x));
  return !!first && first.startsWith("ACCEPTED");
}
const textOf = (res: any): string =>
  (res?.content ?? [])
    .filter((p: any) => p.type === "text")
    .map((p: any) => p.text ?? "")
    .join("\n");

export class Autopilot {
  call: Call;
  st: State | null = null;
  lastText = "";
  log: string[] = [];
  failedConnect = new Map<number, number>(); // station -> game time of last failed attempt
  reported = new Set<number>();
  rescueAt = new Map<number, number>(); // station -> game time of last rescue
  interchangeSince = -1;
  constructor(call: Call) {
    this.call = call;
  }
  async refresh(): Promise<State> {
    const res = await this.call("observe", { image: false });
    this.lastText = textOf(res);
    this.st = parseState(this.lastText);
    return this.st;
  }
  // Apply a list of actions in one act; returns true if the first action was accepted.
  async tryAct(actions: any[], desc: string): Promise<boolean> {
    const res = await this.call("act", { actions, plan: `autopilot: ${desc}` });
    const text = textOf(res);
    if (res?.isError || !/Last turn results/.test(text)) return false;
    this.lastText = text;
    this.st = parseState(text);
    if (firstResultAccepted(text)) {
      this.log.push(`t=${this.st.time.toFixed(0)} ${desc}`);
      return true;
    }
    return false;
  }

  async housekeeping(): Promise<void> {
    let st = this.st ?? (await this.refresh());
    if (st.over || st.offerPending) return;
    let budget = 14;
    // 1. rescue stations whose timer runs (most urgent first)
    const crowded = [...st.stations.values()]
      .filter((s) => s.timer >= 4 && s.waiting > (s.interchange ? 18 : 6))
      .sort((a, b) => b.timer - a.timer);
    for (const s of crowded) {
      if (budget <= 0) break;
      const last = this.rescueAt.get(s.id) ?? -1e9;
      if (st.time - last < 12) continue;
      if (st.interchanges > 0 && s.timer >= 10 && !s.interchange) {
        budget--;
        if (await this.tryAct([{ type: "place_interchange", station_index: s.id }], `placed Interchange on crowded S${s.id}`)) {
          st = this.st!;
          this.rescueAt.set(s.id, st.time);
          continue;
        }
      }
      if (!connectedSet(st).has(s.id)) continue; // connection pass below handles it (r3-b: stations on trainless lines are rescued too)
      let done = false;
      for (const c of rescueCandidates(st, s.id)) {
        if (budget-- <= 0) break;
        if (await this.tryAct(c.actions, `rescue: ${c.desc} (timer ${s.timer.toFixed(0)} s, ${s.waiting} waiting)`)) {
          st = this.st!;
          this.rescueAt.set(s.id, st.time);
          done = true;
          break;
        }
      }
      if (done || s.timer < 10) continue;
      for (const c of escalationCandidates(st, s.id).slice(0, 5)) {
        if (budget-- <= 0) break;
        if (await this.tryAct(c.actions, `rescue ${c.desc} (timer ${s.timer.toFixed(0)} s, ${s.waiting} waiting)`)) {
          st = this.st!;
          this.rescueAt.set(s.id, st.time);
          break;
        }
      }
    }
    // 2. connect stations that are on no line
    const on = connectedSet(st);
    const unc = [...st.stations.values()].filter((s) => !on.has(s.id)).sort((a, b) => b.waiting - a.waiting);
    for (const u of unc) {
      if (budget <= 0) break;
      const lastFail = this.failedConnect.get(u.id);
      if (lastFail !== undefined && st.time - lastFail < 10) continue;
      let done = false;
      for (const c of connectCandidates(st, u.id).slice(0, 6)) {
        if (budget-- <= 0) break;
        if (await this.tryAct([c.action], `connected S${u.id} (${u.shape}): ${c.desc}`)) {
          done = true;
          st = this.st!;
          break;
        }
      }
      if (done) {
        this.failedConnect.delete(u.id);
        this.reported.delete(u.id);
      } else this.failedConnect.set(u.id, st.time);
    }
    // 3. idle locomotives to work
    let guard = 0;
    while (st.locos > 0 && budget > 0 && guard++ < 4) {
      let placed = false;
      for (const l of locoTargets(st).slice(0, 3)) {
        if (budget-- <= 0) break;
        if (await this.tryAct([{ type: "assign_locomotive", path_index: l.id }], `idle locomotive assigned to L${l.id}`)) {
          placed = true;
          st = this.st!;
          break;
        }
      }
      if (!placed) break;
    }
    // 4. idle carriages to work
    guard = 0;
    while (st.carriages > 0 && budget > 0 && guard++ < 4) {
      let placed = false;
      for (const l of carriageTargets(st).slice(0, 3)) {
        if (budget-- <= 0) break;
        if (await this.tryAct([{ type: "attach_carriage", path_index: l.id }], `idle carriage attached to L${l.id}`)) {
          placed = true;
          st = this.st!;
          break;
        }
      }
      if (!placed) break;
    }
    // 5. a held Interchange goes on the busiest hub after 40 s if no emergency used it
    if (st.interchanges > 0) {
      if (this.interchangeSince < 0) this.interchangeSince = st.time;
      if (st.time - this.interchangeSince >= 40 && budget > 0) {
        const hub = [...st.stations.values()]
          .filter((s) => !s.interchange && on.has(s.id))
          .map((s) => ({ s, score: st.lines.filter((l) => l.stations.includes(s.id)).length * 4 + s.waiting + s.timer }))
          .sort((a, b) => b.score - a.score)[0];
        if (hub && (await this.tryAct([{ type: "place_interchange", station_index: hub.s.id }], `placed Interchange on hub S${hub.s.id}`))) {
          st = this.st!;
        }
      }
    } else this.interchangeSince = -1;
  }

  // The player's rescue instrument: bring one more train to station k, aimed so it arrives heading toward the shapes
  // k's passengers want. The source is the train the player names, else an idle locomotive, else the least needed
  // train of a line that can spare one (never the last train of a line that alone serves stations).
  async sendTrain(k: number, fromLine?: number, trainIdx?: number): Promise<string> {
    let st = await this.refresh();
    const s = st.stations.get(k);
    if (!s) return `send_train: there is no station S${k}; pick a station number from the Stations list.`;
    if (st.over) return "send_train: the game is over.";
    if (st.offerPending) return "send_train: a weekly offer is pending; choose it with act first (time is frozen until you do).";
    const S = st.stations;
    const through = st.lines.filter((l) => l.stations.includes(k) && l.stations.length >= 2);
    if (!through.length) return `send_train: S${k} is on no line, so no train can reach it; connect it with act (replace_path or create_path) first.`;
    const targets = through
      .map((l) => ({ l, aim: bestDrop(st, l, k)! }))
      .filter((x) => x.aim && (x.l.trains < 4 || x.l.id === fromLine))
      .sort((a, b) => Math.round(4 * b.aim.score) - Math.round(4 * a.aim.score) || a.l.trains - b.l.trains || lineLength(a.l, S) - lineLength(b.l, S));
    if (!targets.length)
      return `send_train: every line through S${k} (${through.map((l) => `L${l.id}`).join(", ")}) already has 4 trains. Instead connect S${k} to another line, shorten one of those lines, or attach a carriage to one of them.`;
    type Src = { from: number | null; idx: number; riders: number; why: string };
    const sources: Src[] = [];
    const notes: string[] = [];
    let lockToOwn = false;
    if (fromLine !== undefined) {
      const src = st.lines.find((l) => l.id === fromLine);
      if (!src || src.trains === 0) return `send_train: L${fromLine} has no train to send (lines: ${st.lines.map((l) => `L${l.id}:${l.trains}t`).join(" ")}).`;
      const orphans = src.trains <= 1 ? orphansOf(st, src) : [];
      // its last train may only be re-aimed along its own line (when that line passes k)
      lockToOwn = orphans.length > 0;
      if (orphans.length && !targets.some((x) => x.l.id === src.id))
        return `send_train: L${fromLine} has only one train and ${orphans.map((x) => `S${x}`).join(", ")} are on no other staffed line, so taking it would leave them with no service at all. Call send_train(station=${k}) without from_line to let the harness pick a spare train, or name a line with 2+ trains.`;
      const cands = src.trainList.filter((t) => t.status !== "moving" && t.status !== "other" && (trainIdx === undefined || t.idx === trainIdx));
      if (!cands.length) return `send_train: L${fromLine} has no train${trainIdx !== undefined ? ` ${trainIdx}` : ""} that can be moved now (trains: ${src.trainList.map((t) => `${t.idx} ${t.status}`).join(", ")}).`;
      cands.sort((a, b) => a.riders - b.riders);
      for (const t of cands.slice(0, 2)) sources.push({ from: src.id, idx: t.idx, riders: t.riders, why: `train ${t.idx} of L${src.id} (${t.riders} riders)` });
    } else {
      if (st.locos > 0) sources.push({ from: null, idx: -1, riders: 0, why: "an idle locomotive" });
      for (const d of donorTrains(st, new Set([k]), -1).slice(0, 4))
        sources.push({ from: d.line.id, idx: d.train.idx, riders: d.train.riders, why: `train ${d.train.idx} of L${d.line.id} (${d.train.riders} riders)` });
      if (!sources.length) {
        // relaxed: any line not through k with 2+ trains, calmest first
        const relaxed = st.lines
          .filter((l) => l.trains >= 2 && !l.stations.includes(k))
          .map((l) => ({ l, worst: Math.max(0, ...l.stations.map((id) => S.get(id)?.timer ?? 0)) }))
          .filter((x) => x.worst < s.timer)
          .sort((a, b) => a.worst - b.worst);
        for (const { l, worst } of relaxed.slice(0, 3)) {
          const t = l.trainList.filter((x) => x.status === "running" || x.status === "stopped").sort((a, b) => a.riders - b.riders)[0];
          if (t) sources.push({ from: l.id, idx: t.idx, riders: t.riders, why: `train ${t.idx} of L${l.id} (${t.riders} riders; its worst timer ${worst.toFixed(0)} s)` });
        }
      }
      if (!sources.length)
        return `send_train: no train can be spared for S${k}: no idle locomotive, and every other line has one train or a worse timer. Options: send_train(station=${k}, from_line=L) naming a line yourself, connect S${k} to a second line, or shorten its line with replace_path.`;
    }
    for (const { l: T, aim } of targets.slice(0, 3)) {
      for (const src of sources) {
        if (src.from !== null && src.from !== T.id && lockToOwn) continue;
        const actions =
          src.from === null
            ? [
                { type: "assign_locomotive", path_index: T.id },
                { type: "move_locomotive", path_index: T.id, train_index: T.trains, to_path_index: T.id, to_hop_index: aim.hop, at: aim.at },
              ]
            : [{ type: "move_locomotive", path_index: src.from, train_index: src.idx, to_path_index: T.id, to_hop_index: aim.hop, at: aim.at }];
        const desc = `send_train: ${src.why} onto L${T.id} hop ${aim.hop} at ${aim.at}, into S${k} then on toward S${aim.toward.join(", S")} (${Math.round(100 * aim.score)}% of the ${s.waiting} waiting want a shape that way)`;
        const res = await this.call("act", { actions, plan: desc });
        const text = textOf(res);
        if (res?.isError || !/Last turn results/.test(text)) {
          notes.push(`${desc}: the game refused the call: ${text.slice(0, 200)}`);
          continue;
        }
        this.lastText = text;
        st = this.st = parseState(text);
        const lines = text.slice(text.indexOf("Last turn results")).split("\n").filter((x) => /^(ACCEPTED|REJECTED)/.test(x));
        if (lines.length && lines.every((x) => x.startsWith("ACCEPTED"))) {
          this.rescueAt.set(k, st.time);
          return [`SEND_TRAIN done: ${desc}.`, ...(notes.length ? [`Earlier tries refused: ${notes.join(" | ")}`] : []), this.digest(st), "", text].join("\n");
        }
        notes.push(`${desc}: ${lines.filter((x) => x.startsWith("REJECTED")).join(" ").slice(0, 220)}`);
        if (src.from === null && lines[0]?.startsWith("ACCEPTED")) {
          // the locomotive was assigned to T even though the drop was refused: it still serves T
          return [`SEND_TRAIN partly done: an idle locomotive was assigned to L${T.id} but the drop into S${k} was refused (${notes[notes.length - 1]}).`, this.digest(st), "", text].join("\n");
        }
      }
    }
    return [`SEND_TRAIN failed for S${k}: every try was refused:`, ...notes.map((n) => `  ${n}`), this.digest(st)].join("\n");
  }

  digest(st: State): string {
    const S = st.stations;
    const out: string[] = [];
    const crowd = [...S.values()].filter((s) => s.timer > 0 || s.waiting >= 5).sort((a, b) => b.timer - a.timer || b.waiting - a.waiting);
    if (crowd.length) {
      out.push("Busiest stations (timer, waiting, lines through it with train counts and the share of its waiting passengers a train arriving the best way carries toward their shape):");
      for (const s of crowd.slice(0, 6)) {
        const ls = st.lines
          .filter((l) => l.stations.includes(s.id))
          .map((l) => {
            const a = bestDrop(st, l, s.id);
            return `L${l.id}:${l.trains}t` + (a && s.waiting ? `(best way ${Math.round(100 * a.score)}%)` : "");
          });
        const wants = Object.entries(s.wants).map(([k, v]) => `${k} x${v}`).join(", ");
        out.push(`  S${s.id} ${s.shape}: timer ${s.timer.toFixed(1)} s, ${s.waiting} waiting (${wants}); lines ${ls.join(" ") || "NONE"}`);
      }
    }
    const on = connectedSet(st);
    const unc = [...S.values()].filter((s) => !on.has(s.id));
    if (unc.length) out.push(`Unconnected stations the autopilot could not attach: ${unc.map((s) => `S${s.id} ${s.shape}`).join(", ")}`);
    const trainless = st.lines.filter((l) => l.trains === 0);
    if (trainless.length) out.push(`Lines with no train: ${trainless.map((l) => `L${l.id}`).join(", ")}`);
    out.push(
      `Fleet: ${st.lines.reduce((a, l) => a + l.trains, 0)} trains on ${st.lines.length} lines (${st.linesUnlocked} unlocked); idle locomotives ${st.locos}, idle carriages ${st.carriages}, tunnels ${st.tunnels}, interchanges held ${st.interchanges}.`,
    );
    return out.join("\n");
  }

  async step(seconds: number): Promise<{ text: string; stopText: string }> {
    this.log = [];
    let st = await this.refresh();
    const t0 = st.time, d0 = st.delivered;
    let reason = "requested time ran";
    let stopText = "";
    await this.housekeeping();
    st = this.st!;
    if (st.offerPending) reason = "a weekly offer is pending: choose it with act";
    const target = t0 + Math.max(1, Math.min(90, Number.isFinite(seconds) ? seconds : 30));
    let stalls = 0;
    while (st.time < target - 0.05 && !st.over && !st.offerPending) {
      const chunk = Math.max(0.1, Math.min(5, target - st.time));
      const before = st.time;
      const res = await this.call("advance", { seconds: Number(chunk.toFixed(2)) });
      const parts = (res?.content ?? []).filter((p: any) => p.type === "text").map((p: any) => p.text ?? "");
      if (res?.isError || !parts.length) {
        reason = `the game refused advance: ${parts.join(" ").slice(0, 300)}`;
        break;
      }
      this.lastText = parts[0];
      stopText = parts.slice(1).join("\n");
      st = this.st = parseState(this.lastText + "\n" + stopText);
      if (st.time <= before + 0.01 && ++stalls >= 3) {
        reason = "game time is not advancing";
        break;
      }
      if (st.over) {
        reason = "game over";
        break;
      }
      if (st.offerPending) {
        reason = "a weekly offer is pending: choose it with act";
        break;
      }
      const logBefore = new Set(this.log);
      await this.housekeeping();
      st = this.st!;
      if (st.offerPending) {
        reason = "a weekly offer is pending: choose it with act";
        break;
      }
      // hand back when an emergency is beyond the autopilot
      const urgent = [...st.stations.values()].filter((s) => s.timer >= 18 && s.waiting > (s.interchange ? 18 : 6));
      const acted = this.log.some((l) => !logBefore.has(l) && (l.includes("rescue") || l.includes("Interchange")));
      if (urgent.length && !acted) {
        reason = `EMERGENCY: ${urgent.map((s) => `S${s.id} timer ${s.timer.toFixed(0)} s`).join(", ")} and no automatic rescue was possible; act now: send_train(station=N, from_line=L) naming a quiet line, or connect/shorten`;
        break;
      }
      const on = connectedSet(st);
      const stuck = [...st.stations.values()].filter((s) => !on.has(s.id) && !this.reported.has(s.id));
      if (stuck.length) {
        stuck.forEach((s) => this.reported.add(s.id));
        reason = `could not connect ${stuck.map((s) => `S${s.id}`).join(", ")} automatically (water/tunnels or a train on the stretch); connect it with act`;
        break;
      }
    }
    const head = [
      `STEP: game time ${t0.toFixed(1)} -> ${st.time.toFixed(1)} s, delivered ${d0} -> ${st.delivered}. Stopped: ${reason}.`,
      this.log.length ? `Autopilot did:\n  ${this.log.join("\n  ")}` : "Autopilot did nothing this step.",
      this.digest(st),
      "",
      this.lastText,
    ];
    if (stopText) head.push(stopText);
    return { text: head.join("\n"), stopText };
  }
}

// ---------------------------------------------------------------- extension

export default function (pi: ExtensionAPI) {
  let ap: Autopilot | null = null;
  const get = () => {
    if (!ap) ap = new Autopilot((name, args) => (globalThis as any).metroCall(name, args));
    return ap;
  };
  pi.registerTool({
    name: "step",
    label: "step",
    description:
      "Run game time (default 30 s, up to 90) in 5-second chunks with an autopilot between chunks: it connects every new or " +
      "unconnected station, assigns idle locomotives and carriages, moves a spare train into any station whose overcrowding " +
      "timer runs (arriving heading toward the shapes its passengers want), and places a held Interchange. Stops early at a weekly offer, game over, an emergency it " +
      "could not fix, or a station it could not connect. Returns what it did, a short digest, and the full state.",
    parameters: Type.Unsafe({
      type: "object",
      properties: { seconds: { type: "number", minimum: 1, maximum: 90 } },
      additionalProperties: false,
    }),
    async execute(_id: any, params: any) {
      const r = await get().step(Number(params?.seconds ?? 30));
      return { content: [{ type: "text", text: r.text }], details: {} };
    },
  });
  pi.registerTool({
    name: "send_train",
    label: "send_train",
    description:
      "Bring one more train to a crowded station, aimed for you: it picks the line through the station and the drop point " +
      "so the train arrives there heading toward the shapes its waiting passengers want (a train heading the other way " +
      "carries none of them). The train comes from from_line (optionally train index `train`) if you name one, else an idle " +
      "locomotive, else the least needed train of a line that can spare one; it never strands a line's only stations. " +
      "Use it instead of computing move_locomotive hops yourself. Does not advance time. Returns what it did and the state.",
    parameters: Type.Unsafe({
      type: "object",
      properties: {
        station: { type: "integer", minimum: 0, description: "the crowded station's number (S number)" },
        from_line: { type: "integer", minimum: 0, description: "optional: take the train from this line" },
        train: { type: "integer", minimum: 0, description: "optional: which train of from_line" },
      },
      required: ["station"],
      additionalProperties: false,
    }),
    async execute(_id: any, params: any) {
      const k = Number(params?.station);
      const fl = params?.from_line === undefined || params?.from_line === null ? undefined : Number(params.from_line);
      const tr = params?.train === undefined || params?.train === null ? undefined : Number(params.train);
      let text: string;
      try {
        text = await get().sendTrain(k, fl, tr);
      } catch (e: any) {
        text = `send_train failed with an internal error (${String(e?.message ?? e).slice(0, 200)}); use act with move_locomotive instead.`;
      }
      return { content: [{ type: "text", text }], details: {} };
    },
  });
  // Aim guard: the player's own move_locomotive drops are re-aimed before they run (see aimActions) and the act
  // result says what changed.
  let aimNotes: string[] = [];
  pi.on("tool_result", async (event: any) => {
    if (event?.toolName !== "act" || !aimNotes.length) return;
    const extra = { type: "text", text: `HARNESS FLEET GUARD changed your train moves before they ran:\n  ${aimNotes.join("\n  ")}\nNext time call send_train(station=N) and the harness aims for you.` };
    aimNotes = [];
    return { content: [...(event.content ?? []), extra] };
  });
  // The model must use step; plain advance would skip the autopilot.
  pi.on("tool_call", async (event: any) => {
    if (event?.toolName === "advance") {
      return { block: true, reason: "advance is disabled in this harness: call step instead (same stopping rules plus the autopilot)." };
    }
    if (event?.toolName !== "act") return;
    try {
      aimNotes = [];
      const acts = event.input?.actions;
      if (!Array.isArray(acts) || !acts.some((a: any) => a?.type === "move_locomotive")) return;
      const st = parseState(textOf(await (globalThis as any).metroCall("observe", { image: false })));
      const g = guardActions(st, acts);
      const r = aimActions(st, g.kept);
      const notes = [...g.notes.map((n) => `REMOVED ${n}`), ...r.notes];
      if (notes.length) {
        aimNotes = notes;
        event.input.actions = r.acts.length ? r.acts : [{ type: "noop" }];
      }
    } catch {
      aimNotes = [];
    }
  });
  pi.on("before_agent_start", async () => {
    try {
      const active = pi.getActiveTools();
      if (Array.isArray(active) && active.includes("advance")) pi.setActiveTools(active.filter((n: string) => n !== "advance"));
    } catch {
      // tool list not ready: the tool_call block still applies
    }
  });
}
