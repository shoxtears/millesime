import type { NextConfig } from "next";

// The static copy, for a host with no server: `make static-demo`.
const isStatic = process.env.NEXT_PUBLIC_STATIC === "1";
const basePath = isStatic ? (process.env.BASE_PATH ?? "") : "";

const config: NextConfig = {
  output: isStatic ? "export" : "standalone",
  // Leaves out app/api/[...path]/route.ts, which cannot be exported.
  ...(isStatic && { pageExtensions: ["tsx"], basePath, env: { NEXT_PUBLIC_BASE_PATH: basePath } }),
  // Compression buffers the event stream of /api/ask.
  compress: false,
  poweredByHeader: false,
  agentRules: false,
  // No upgrade reminders: they look online and write an AGENTS.md.
  experimental: { agentUpgrade: false },
  devIndicators: false,
  turbopack: { root: process.cwd() },
};

export default config;
