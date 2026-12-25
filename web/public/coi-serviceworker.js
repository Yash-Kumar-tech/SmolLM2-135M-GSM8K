/* Cross-origin isolation shim for hosts that cannot set response headers (e.g. GitHub Pages).
 * Multi-threaded WASM needs SharedArrayBuffer, which needs COOP + COEP. This file is both the
 * page-side registrar and the service worker that adds those headers to every response. */
if (typeof window === 'undefined') {
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
  self.addEventListener('fetch', (e) => {
    const r = e.request;
    if (r.cache === 'only-if-cached' && r.mode !== 'same-origin') return;
    e.respondWith(
      fetch(r)
        .then((res) => {
          if (res.status === 0) return res; // opaque: cannot be rewritten
          const h = new Headers(res.headers);
          h.set('Cross-Origin-Embedder-Policy', 'require-corp');
          h.set('Cross-Origin-Opener-Policy', 'same-origin');
          h.set('Cross-Origin-Resource-Policy', 'cross-origin');
          return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
        })
        .catch(() => Response.error())
    );
  });
} else if (!window.crossOriginIsolated && window.isSecureContext && 'serviceWorker' in navigator) {
  navigator.serviceWorker
    .register(document.currentScript.src)
    .then((reg) => {
      // First visit: the worker is not controlling this page yet, so reload once to get the headers.
      if (!navigator.serviceWorker.controller) {
        const reload = () => window.location.reload();
        if (reg.active) reload();
        else
          (reg.installing || reg.waiting)?.addEventListener('statechange', (ev) => {
            if (ev.target.state === 'activated') reload();
          });
      }
    })
    .catch((e) => console.warn('coi-serviceworker failed; running single-threaded', e));
}
