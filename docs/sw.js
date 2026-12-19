const cacheName='ir-nikon-3'
const files=['./','index.html','app.js','plan.js','light.js','meter.js','style.css','vendor/tesseract.min.js','vendor/worker.min.js','vendor/lite.umd.js','vendor/tesseract-core-lstm.wasm.js','vendor/eng.traineddata.gz']
self.addEventListener('install',e=>e.waitUntil(caches.open(cacheName).then(c=>c.addAll(files)).then(()=>self.skipWaiting())))
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith('ir-nikon-')&&k!==cacheName).map(k=>caches.delete(k)))).then(()=>self.clients.claim())))
self.addEventListener('fetch',e=>{
 if(e.request.url.startsWith(self.registration.scope)&&e.request.method==='GET')e.respondWith(caches.match(e.request).then(r=>r||fetch(e.request)))
})
