import type { NextConfig } from "next";

const config: NextConfig = {
  output: "standalone",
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
