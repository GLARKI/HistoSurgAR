// Offline fallback: try the network first, fall back to the last copy that was fetched.
const CACHE = 'histosurg-ar-v1';
const FILES = ['./', 'index.html', 'css/style.css', 'js/app.js', 'js/brain-shader.js', 'js/pcle-meta.js',
  'vendor/three.module.min.js', 'vendor/three-mesh-bvh.module.js', 'assets/brain.bin',
  'assets/pcle_healthy.jpg', 'assets/pcle_tumour.jpg', 'assets/pcle_necrosis.jpg',
  'assets/qr.png', 'assets/icon-180.png', 'assets/icon-192.png', 'manifest.webmanifest'];
self.addEventListener('install', (e) => { e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)).then(() => self.skipWaiting())); });
self.addEventListener('activate', (e) => { e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const cached = await cache.match(e.request, { ignoreSearch: true });
    try {
      // only give up on a slow network when there is a stored copy to fall back on
      const ctl = new AbortController(), timer = cached ? setTimeout(() => ctl.abort(), 3500) : 0;
      const res = await fetch(e.request, { signal: ctl.signal }); clearTimeout(timer);
      if (res.ok) cache.put(e.request, res.clone());
      return res;
    } catch (err) {
      return cached || Response.error();
    }
  })());
});
