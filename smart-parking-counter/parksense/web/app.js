/* ParkSense dashboard bootstrap — module scripts (core, live, editor, calibrate, trends) load first. */
(() => {
  'use strict';
  const start = () => {
    if (!window.PS || typeof window.PS.init !== 'function') {
      const title = document.getElementById('ph-title');
      const text = document.getElementById('ph-text');
      if (title) title.textContent = 'Dashboard script failed to load';
      if (text) text.textContent = 'One of the static JavaScript modules is missing from parksense/web/. Reinstall the package or check the server log.';
      return;
    }
    window.PS.init().catch((err) => {
      console.error('ParkSense init failed', err);
      if (window.PS && window.PS.toast) window.PS.toast(`Startup error: ${err && err.message ? err.message : err}`, 'error', 9000);
    });
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
})();
