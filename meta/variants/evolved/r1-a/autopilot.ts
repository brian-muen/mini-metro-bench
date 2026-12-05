// Candidate r1-a: "autopilot" harness.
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
export type Train = { idx: number; status: string; riders: number };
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
    const tRe = /train (\d+) (running, (\d+) riders|stopped at S\d+|moving to another spot|[a-z][^,]*)/g;
    let t: RegExpExecArray | null;
    while ((t = tRe.exec(m[6]))) {
      const status = t[2].startsWith("running")
        ? "running"
        : t[2].startsWith("stopped")
          ? "stopped"
          : t[2].startsWith("moving")
            ? "moving"
            : "other";
      trainList.push({ idx: Number(t[1]), status, riders: t[3] !== undefined ? Number(t[3]) : status === "stopped" ? 3 : 6 });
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
  lines.sort((a, b) => a.trains - b.trains || lineLength(a, S) - lineLength(b, S));
  const out: { actions: any[]; desc: string }[] = [];
  for (const T of lines) {
    if (T.trains >= 4) continue;
    const h = hopInto(T, k);
    if (!h) continue;
    if (st.locos > 0) {
      out.push({
        actions: [
          { type: "assign_locomotive", path_index: T.id },
          { type: "move_locomotive", path_index: T.id, train_index: T.trains, to_path_index: T.id, to_hop_index: h.hop, at: h.at },
        ],
        desc: `spare locomotive onto L${T.id} hop ${h.hop} heading into S${k}`,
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
        desc: `train ${d.train.idx} of L${d.line.id} (${d.train.riders} riders) onto L${T.id} hop ${h.hop} heading into S${k}`,
      });
    }
  }
  return out;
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
      if (!connectedSet(st, true).has(s.id)) continue; // connection pass below handles it
      for (const c of rescueCandidates(st, s.id)) {
        if (budget-- <= 0) break;
        if (await this.tryAct(c.actions, `rescue: ${c.desc} (timer ${s.timer.toFixed(0)} s, ${s.waiting} waiting)`)) {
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

  digest(st: State): string {
    const S = st.stations;
    const out: string[] = [];
    const crowd = [...S.values()].filter((s) => s.timer > 0 || s.waiting >= 5).sort((a, b) => b.timer - a.timer || b.waiting - a.waiting);
    if (crowd.length) {
      out.push("Busiest stations (timer, waiting, lines through it with their train counts):");
      for (const s of crowd.slice(0, 6)) {
        const ls = st.lines.filter((l) => l.stations.includes(s.id)).map((l) => `L${l.id}:${l.trains}t`);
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
        reason = `EMERGENCY: ${urgent.map((s) => `S${s.id} timer ${s.timer.toFixed(0)} s`).join(", ")} and no automatic rescue was possible; act now`;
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
      "unconnected station, assigns idle locomotives and carriages, moves a spare train onto the hop leading into any station " +
      "whose overcrowding timer runs, and places a held Interchange. Stops early at a weekly offer, game over, an emergency it " +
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
  // The model must use step; plain advance would skip the autopilot.
  pi.on("tool_call", async (event: any) => {
    if (event?.toolName === "advance") {
      return { block: true, reason: "advance is disabled in this harness: call step instead (same stopping rules plus the autopilot)." };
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
