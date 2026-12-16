// Runs one Codex turn through @openai/codex-sdk and prints its events as JSON Lines.
//
// Input: one JSON object on standard input
//   { nodeModules, codexPath, model, workingDirectory, configOverrides: [...], prompt, images: [...] }
// Output: the SDK's ThreadEvent objects, one per line (same shape as `codex exec --json`),
//   plus {"type":"runner.error","message":...} when the SDK itself fails.
//
// The process environment is passed on unchanged; the Python adapter has already
// reduced it to PATH, HOME, CODEX_HOME and the one provider key variable.
import { pathToFileURL } from "node:url";
import path from "node:path";

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}

const emit = (event) => process.stdout.write(JSON.stringify(event) + "\n");

async function main() {
  const request = JSON.parse(await readStdin());
  const sdkEntry = path.join(request.nodeModules, "@openai", "codex-sdk", "dist", "index.js");
  const { Codex } = await import(pathToFileURL(sdkEntry).href);

  const codex = new Codex({
    codexPathOverride: request.codexPath,
    configOverrides: request.configOverrides,
  });
  const thread = codex.startThread({
    model: request.model,
    sandboxMode: "read-only",
    workingDirectory: request.workingDirectory,
    skipGitRepoCheck: true,
    approvalPolicy: "never",
    webSearchMode: "disabled",
    networkAccessEnabled: false,
  });

  const input = [{ type: "text", text: request.prompt }];
  for (const image of request.images ?? []) input.push({ type: "local_image", path: image });

  // SIGTERM from the harness loop (wall-clock limit) aborts the turn cleanly.
  const controller = new AbortController();
  process.on("SIGTERM", () => controller.abort());

  const { events } = await thread.runStreamed(input, { signal: controller.signal });
  for await (const event of events) emit(event);
}

main().catch((error) => {
  emit({ type: "runner.error", message: String(error?.message ?? error) });
  process.exitCode = 1;
});
