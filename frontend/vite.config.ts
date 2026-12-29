import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { viteSingleFile } from 'vite-plugin-singlefile';

export default defineConfig(({ mode }) => {
  const demo = mode === 'demo';
  return {
    plugins: [react(), tailwindcss(), demo && viteSingleFile()],
    build: demo
      ? {
          // Keep the live dashboard when both targets are built into dist.
          emptyOutDir: false,
          rollupOptions: { input: 'demo.html' },
        }
      : {},
    server: {
      fs: { allow: ['.', '../reports'] },
      proxy: {
        '/api': {
          target: 'http://127.0.0.1:8000',
          rewrite: (path) => path.replace(/^\/api/, ''),
        },
      },
    },
  };
});
