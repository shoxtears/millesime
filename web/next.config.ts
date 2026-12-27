import type { NextConfig } from "next";

const config: NextConfig = {
  output: "standalone",
  // Compression buffers the event stream of /api/ask.
  compress: false,
  poweredByHeader: false,
  agentRules: false,
  devIndicators: false,
  turbopack: { root: process.cwd() },
};

export default config;
