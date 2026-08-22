import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");
  const host = env.VITE_DEV_HOST;
  const port = env.VITE_DEV_PORT ? Number(env.VITE_DEV_PORT) : undefined;

  return {
    plugins: [react()],
    server: {
      ...(host ? { host } : {}),
      ...(port ? { port } : {})
    }
  };
});
