import { createReadStream, statSync } from 'node:fs';
import { join, normalize, sep } from 'node:path';
import { defineConfig } from 'vite';

// Multi-threaded WASM needs cross-origin isolation. dev/preview send the headers directly;
// on GitHub Pages public/coi-serviceworker.js adds them.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

/** Serve ./models at /models in dev and preview. The files are too big for public/, which is copied into every build. */
function localModels() {
  const root = join(import.meta.dirname, 'models');
  const use = (server) => {
    server.middlewares.use('/models', (req, res) => {
      const file = normalize(join(root, decodeURIComponent(req.url.split('?')[0])));
      try {
        const info = statSync(file);
        if (!file.startsWith(root + sep) || !info.isFile()) throw new Error('not a model file');
        res.setHeader('Content-Length', info.size);
        res.setHeader('Content-Type', file.endsWith('.json') ? 'application/json' : 'application/octet-stream');
        createReadStream(file).pipe(res);
      } catch {
        res.statusCode = 404;
        res.end('not found');
      }
    });
  };
  return { name: 'local-models', configureServer: use, configurePreviewServer: use };
}

export default defineConfig({
  base: './',
  plugins: [localModels()],
  server: { headers: isolation },
  preview: { headers: isolation },
  worker: { format: 'es' },
  build: { target: 'esnext' },
});
