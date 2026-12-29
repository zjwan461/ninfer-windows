import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

// The launcher serves the built bundle from /static/, so every asset URL carries that prefix.
// In development (`npm run dev`) /api is proxied to a running launcher (start-launcher.bat).
const api = process.env.NINFER_LAUNCHER_URL || "http://127.0.0.1:8100";

export default defineConfig({
  base: "/static/",
  plugins: [vue()],
  build: {
    outDir: "../static",
    emptyOutDir: true,
    target: "es2022",
  },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: api, changeOrigin: true },
    },
  },
});
