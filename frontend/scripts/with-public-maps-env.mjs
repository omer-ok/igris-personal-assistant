import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { spawn } from "node:child_process";

const publicKeys = new Set(["NEXT_PUBLIC_GOOGLE_MAPS_API_KEY", "NEXT_PUBLIC_GOOGLE_MAP_ID"]);
const blockedKeys = new Set([
  "OPENAI_API_KEY",
  "GOOGLE_MAPS_SERVER_API_KEY",
  "GOOGLE_CLIENT_ID",
  "GOOGLE_CLIENT_SECRET",
  "GOOGLE_REDIRECT_URI",
  "IGRIS_GOOGLE_OAUTH_CLIENT_ID",
  "IGRIS_GOOGLE_OAUTH_CLIENT_SECRET",
  "IGRIS_GOOGLE_OAUTH_REDIRECT_URI",
]);

function publicRootEnvironment() {
  const path = resolve(process.cwd(), "..", ".env");
  if (!existsSync(path)) return {};
  const values = {};
  for (const rawLine of readFileSync(path, "utf8").split(/\r?\n/u)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const separator = line.indexOf("=");
    if (separator < 1) continue;
    const key = line.slice(0, separator).trim();
    if (!publicKeys.has(key)) continue;
    values[key] = line.slice(separator + 1).trim().replace(/^['"]|['"]$/gu, "");
  }
  return values;
}

const [command, ...args] = process.argv.slice(2);
if (!command) {
  process.exitCode = 64;
} else {
  const environment = { ...process.env, ...publicRootEnvironment() };
  for (const key of blockedKeys) delete environment[key];
  const child = spawn(command, args, { env: environment, stdio: "inherit" });
  child.on("error", () => { process.exitCode = 1; });
  child.on("exit", (code, signal) => { process.exitCode = signal ? 1 : (code ?? 1); });
}
