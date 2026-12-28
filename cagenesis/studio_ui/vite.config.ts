import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies /api (REST + WebSocket) to the FastAPI backend so the
// frontend can be served from :5173 with no CORS/origin juggling in dev.
const BACKEND = process.env.CAGEN_BACKEND_URL || "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: BACKEND, changeOrigin: true, ws: true },
    },
  },
});
