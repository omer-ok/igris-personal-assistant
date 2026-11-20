import type { NextConfig } from "next";

// Public Maps configuration is injected into the Next.js process by
// scripts/with-public-maps-env.mjs. Keeping file access out of this config
// prevents Next's build tracer from capturing the root .env (and any server
// credentials it contains) in build artifacts.
const config: NextConfig = {};
export default config;
