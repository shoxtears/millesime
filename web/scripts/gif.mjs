// Turn the video of the `gif` test into docs/media/demo.gif: at most 60 s and 8 MB.
import { execFileSync } from "node:child_process";
import { globSync, mkdirSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";

const web = resolve(import.meta.dirname, "..");
const [video] = globSync("test-results/**/*.webm", { cwd: web });
if (!video) throw new Error("no video in web/test-results");
const target = resolve(web, "../docs/media/demo.gif");
mkdirSync(dirname(target), { recursive: true });
const filter =
  "fps=8,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none";
execFileSync(
  "ffmpeg",
  ["-y", "-loglevel", "error", "-i", resolve(web, video), "-t", "60", "-vf", filter, target],
  { stdio: "inherit" },
);
const megabytes = statSync(target).size / 1e6;
console.log(`${target}: ${megabytes.toFixed(1)} MB`);
if (megabytes >= 8) throw new Error("the GIF must stay under 8 MB");
