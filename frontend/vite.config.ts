import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, "..", "");
  const proxyTarget = process.env.API_PROXY_TARGET || env.API_PROXY_TARGET || "http://127.0.0.1:8000";
  return {
    envDir: "..",
    plugins: [react()],
    server: {
      host: "0.0.0.0",
      proxy: {
        "/api": proxyTarget,
        "/docs": proxyTarget,
        "/openapi.json": proxyTarget,
      },
    },
  };
});
