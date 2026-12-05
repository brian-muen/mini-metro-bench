// Pi extension: expose the game MCP server (harness/serve.py) as pi tools.
// Configure through env: METRO_PYTHON, METRO_SERVER_ARGS (JSON array of server arguments).
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

type Pending = { resolve: (value: any) => void; reject: (error: Error) => void };

export default function (pi: ExtensionAPI) {
  const python = process.env.METRO_PYTHON;
  const serverArgs = process.env.METRO_SERVER_ARGS;
  if (!python || !serverArgs) {
    throw new Error(
      "mini_metro_mcp needs METRO_PYTHON (python path) and METRO_SERVER_ARGS (JSON array, e.g. " +
        '["harness/serve.py","--run-dir","output/pi/run1"]); launch through scripts/play_agent.py --provider pi',
    );
  }
  const child = spawn(python, JSON.parse(serverArgs), { stdio: ["pipe", "pipe", "inherit"] });
  const pending = new Map<number, Pending>();
  let nextId = 1;
  let instructions = "";

  createInterface({ input: child.stdout }).on("line", (line) => {
    let message: any;
    try {
      message = JSON.parse(line);
    } catch {
      return;
    }
    const waiting = pending.get(message.id);
    if (!waiting) return;
    pending.delete(message.id);
    if (message.error) waiting.reject(new Error(message.error.message ?? JSON.stringify(message.error)));
    else waiting.resolve(message.result);
  });
  child.on("exit", (code) => {
    for (const waiting of pending.values()) {
      waiting.reject(new Error(`game server exited with code ${code}; see the run directory's logs`));
    }
    pending.clear();
  });

  const request = (method: string, params: object = {}) =>
    new Promise<any>((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject });
      child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
    });

  // The Cursor provider supplies its own system prompt, so the rules go in as a message.
  pi.on("before_agent_start", async () => ({
    message: { customType: "mini-metro-rules", content: instructions, display: false },
  }));
  pi.on("session_shutdown", async () => {
    child.stdin.end();
    child.kill("SIGTERM");
  });

  return (async () => {
    const init = await request("initialize", {
      protocolVersion: "2025-06-18",
      capabilities: {},
      clientInfo: { name: "pi", version: "1.0.0" },
    });
    instructions = init.instructions ?? "";
    // Candidate extensions call game tools directly (e.g. to compose their own tools) through this.
    (globalThis as any).metroCall = (name: string, args: object) =>
      request("tools/call", { name, arguments: args });
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");
    const { tools } = await request("tools/list");
    for (const tool of tools) {
      pi.registerTool({
        name: tool.name,
        label: tool.name,
        description: tool.description,
        parameters: Type.Unsafe(tool.inputSchema),
        async execute(_id, params) {
          const result = await request("tools/call", { name: tool.name, arguments: params });
          const content = (result.content ?? []).map((part: any) =>
            part.type === "image"
              ? { type: "image", data: part.data, mimeType: part.mimeType }
              : { type: "text", text: part.text ?? JSON.stringify(part) },
          );
          if (result.isError) content.unshift({ type: "text", text: "TOOL ERROR:" });
          return { content, details: {} };
        },
      });
    }
  })();
}
