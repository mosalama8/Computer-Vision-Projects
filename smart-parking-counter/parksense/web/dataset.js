/* Public PKLot dataset browser. Only one selected image is cached by the backend. */
(() => {
  'use strict';
  const PAGE_SIZE = 12;
  let offset = 0;
  let total = 12417;
  let busy = false;

  function status(message, error = false) {
    const el = document.getElementById('dataset-status');
    if (!el) return;
    el.textContent = message;
    el.classList.toggle('dataset-error', error);
    el.classList.remove('hidden');
  }

  function render(images) {
    const gallery = document.getElementById('dataset-gallery');
    if (!gallery) return;
    if (!images.length) {
      gallery.innerHTML = '';
      status('No images were returned for this page. Try another page.', true);
      return;
    }
    document.getElementById('dataset-status')?.classList.add('hidden');
    gallery.innerHTML = images.map((item) => `
      <article class="dataset-card">
        <img src="${PS.esc(item.image_url)}" alt="PKLot parking-lot image ${Number(item.row_index) + 1}" loading="lazy">
        <div class="dataset-card-body">
          <div class="dataset-card-meta">Image ${Number(item.row_index) + 1} · ${Number(item.width) || '—'} × ${Number(item.height) || '—'}</div>
          <button class="btn btn-primary btn-sm" type="button" data-select-row="${Number(item.row_index)}">Use this image</button>
        </div>
      </article>`).join('');
  }

  async function load() {
    if (busy) return;
    busy = true;
    status('Loading real parking-lot images from Hugging Face…');
    const prev = document.getElementById('dataset-prev');
    const next = document.getElementById('dataset-next');
    if (prev) prev.disabled = true;
    if (next) next.disabled = true;
    try {
      const data = await PS.api(`/api/dataset/images?offset=${offset}&limit=${PAGE_SIZE}`);
      total = Number(data.total) || total;
      render(data.images || []);
      const page = Math.floor(offset / PAGE_SIZE) + 1;
      const label = document.getElementById('dataset-page-label');
      if (label) label.textContent = `Page ${page} · ${total.toLocaleString()} images`;
      if (prev) prev.disabled = offset <= 0;
      if (next) next.disabled = offset + PAGE_SIZE >= total;
    } catch (err) {
      status(`Could not load the public dataset: ${err.message}`, true);
      const gallery = document.getElementById('dataset-gallery');
      if (gallery) gallery.innerHTML = '';
    } finally {
      busy = false;
    }
  }

  async function choose(rowIndex, button) {
    if (busy) return;
    if (!window.confirm('Load this public PKLot image? Selecting a different image clears the current parking-space polygons and empty-lot baseline because they belong to the previous image.')) return;
    busy = true;
    const oldLabel = button.textContent;
    button.disabled = true;
    button.textContent = 'Loading…';
    try {
      await PS.api('/api/dataset/select', { method: 'POST', body: { row_index: Number(rowIndex) } });
      await PS.refreshCameras();
      await PS.refreshConfig(true);
      await PS.pollState();
      PS.toast('Public image loaded. Open Calibrate to draw the parking spaces.', 'success', 5000);
      PS.setTab('calibrate');
    } catch (err) {
      PS.toast(`Could not load this image: ${err.message}`, 'error', 7000);
      button.disabled = false;
      button.textContent = oldLabel;
    } finally {
      busy = false;
    }
  }

  function init() {
    document.getElementById('dataset-prev')?.addEventListener('click', () => {
      offset = Math.max(0, offset - PAGE_SIZE);
      load();
    });
    document.getElementById('dataset-next')?.addEventListener('click', () => {
      offset += PAGE_SIZE;
      load();
    });
    document.getElementById('dataset-gallery')?.addEventListener('click', (event) => {
      const button = event.target.closest('[data-select-row]');
      if (button) choose(button.dataset.selectRow, button);
    });
  }

  PS.initDataset = init;
  PS.onEnterDataset = () => { if (!document.getElementById('dataset-gallery')?.children.length) load(); };
})();
