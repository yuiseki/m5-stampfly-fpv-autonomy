import { defineConfig } from 'vite';

export default defineConfig({
  server: { host: '127.0.0.1', port: 5173 },
  // three.js だけで約 500 kB になる。ローカルで開く道具なので分割はしない
  build: { target: 'es2022', chunkSizeWarningLimit: 800 },
});
