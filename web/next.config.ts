import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Local-only tool: never ship server source maps.
  productionBrowserSourceMaps: false,
  // Pin the file-tracing root to web/ (avoids the "additional lockfiles" warning).
  outputFileTracingRoot: process.cwd(),
};

export default nextConfig;

