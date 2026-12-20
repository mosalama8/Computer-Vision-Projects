/* ParkSense dashboard core — utilities, shared state, polling, tabs, live events.
   Vanilla JS, no build step, no CDN. Other modules attach to window.PS. */
(() => {
  'use strict';

  // ------------------------------------------------------------------ helpers
  const $ = (id) => document.getElementById(id);
  const ESC_MAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ESC_MAP[c]);
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const round2 = (v) => Math.round(Number(v) * 100) / 100;
  const deepCopy = (value) => JSON.parse(JSON.stringify(value));
  const icon = (name, cls = '') => `<svg class="icon ${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`;
  const enc = encodeURIComponent;
  const pad = (n) => String(n).padStart(2, '0');
  const signed = (v, digits = 2) => Number(v).toFixed(digits);

  const STATE_LABEL = { occupied: 'Occupied', free: 'Free', uncertain: 'Uncertain' };
  const STATUS_TEXT = {
    running: 'Running', paused: 'Paused', starting: 'Starting…', ready: 'Still image ready',
    ended: 'Ended', error: 'Error', unconfigured: 'Not configured',
  };
  const TOOL_HINTS = {
    select: 'Select a bay to edit it. Drag vertices, drag a body to move it, double-click an edge to add a vertex, Del removes the selected vertex.',
    polygon: 'Click each corner of the bay. Click the first point again or press Enter to close (3+ points). Esc cancels the draft.',
    grid: 'Click the 4 corners around the whole parking block, set rows / columns / gap, then Generate bays.',
  };

  async function api(path, options = {}) {
    const opts = { cache: 'no-store', ...options, headers: { ...(options.headers || {}) } };
    if (opts.body && !(opts.body instanceof FormData)) {
      opts.headers['Content-Type'] = 'application/json';
      if (typeof opts.body !== 'string') opts.body = JSON.stringify(opts.body);
    }
    let res;
    try {
      res = await fetch(path, opts);
    } catch (err) {
      throw new Error('Cannot reach the ParkSense server. Is the process still running?');
    }
    const type = res.headers.get('content-type') || '';
    let data = null;
    if (type.includes('application/json')) {
      try { data = await res.json(); } catch (err) { data = null; }
    }
    if (!res.ok) {
      let message = data && data.detail ? data.detail : `${res.status} ${res.statusText}`;
      if (Array.isArray(message)) message = message.map((m) => m.msg || JSON.stringify(m)).join('; ');
      if (typeof message !== 'string') message = JSON.stringify(message);
      throw new Error(message);
    }
    return data;
  }

  function toast(message, kind = 'info', ttl = 4200) {
    const box = $('toasts');
    if (!box) return;
    const el = document.createElement('div');
    el.className = `toast ${kind}`;
    const ic = kind === 'success' ? 'check' : kind === 'error' ? 'alert' : 'info';
    el.innerHTML = `${icon(ic)}<div>${esc(message)}</div>`;
    el.querySelector('div').style.cssText = 'white-space:pre-line;overflow-wrap:anywhere;min-width:0';
    box.appendChild(el);
    setTimeout(() => { el.classList.add('leaving'); setTimeout(() => el.remove(), 240); }, ttl);
  }

  // --------------------------------------------------------------- time format
  function toDate(value) {
    if (!value) return null;
    const d = value instanceof Date ? value : new Date(value);
    return Number.isNaN(d.getTime()) ? null : d;
  }
  function fmtClock(value) {
    const d = toDate(value);
    return d ? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }) : '—';
  }
  function fmtDateTime(value) {
    const d = toDate(value);
    return d ? d.toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }) : '—';
  }
  function fmtTick(d, hours) {
    if (hours <= 24) return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
    if (hours <= 168) return d.toLocaleString([], { weekday: 'short', hour: '2-digit', hour12: false });
    return d.toLocaleDateString([], { month: 'short', day: 'numeric' });
  }
  function fmtAgo(value) {
    const d = toDate(value);
    if (!d) return '—';
    const s = Math.max(0, (Date.now() - d.getTime()) / 1000);
    if (s < 5) return 'just now';
    if (s < 60) return `${Math.floor(s)}s ago`;
    if (s < 3600) return `${Math.floor(s / 60)}m ago`;
    if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
    return `${Math.floor(s / 86400)}d ago`;
  }
  function fmtSec(value) {
    const s = Number(value) || 0;
    return `${s.toFixed(1)} s`;
  }

  // --------------------------------------------------------------------- state
  const state = {
    tab: 'live',
    connected: true,
    cameras: [],
    activeCamera: null,
    runtime: null,
    config: null,
    configCameraId: null,
    events: [],
    eventsTotal: 0,
    eventsSig: '',
    eventsAt: 0,
    presets: [],
    frame: { url: null, cam: null, lastOk: 0 },
    polls: { stateBusy: false, frameBusy: false, configBusy: false, configPromise: null, frameSkip: 0 },
    trends: { hours: 24, data: null, events: [], eventTotal: 0, loaded: false, busy: false, chartPoints: [] },
    lastBaysSig: '',
    seeking: false,
    switching: false,
    placeholderKind: null,
  };

  // Editor state shared with calibrate.js
  const ed = {
    bays: [], selected: null, vertex: null, tool: 'select', draft: [], gridQuad: [],
    drag: null, dirty: false, image: null, imageUrl: null, imageCam: null,
    cssW: 0, cssH: 0, dpr: 1, frameLoading: false, configSeq: 0,
  };

  // ------------------------------------------------------------- placeholders
  function setPlaceholder(spec) {
    const ph = $('stage-placeholder');
    if (!ph) return;
    ph.classList.remove('hidden');
    ph.classList.toggle('error', spec.kind === 'error');
    const iconBox = ph.querySelector('.ph-icon');
    if (iconBox) iconBox.innerHTML = icon(spec.icon || 'camera');
    $('ph-title').textContent = spec.title || '';
    $('ph-text').textContent = spec.text || '';
    $('ph-hint').textContent = spec.hint || '';
    $('ph-actions').innerHTML = (spec.actions || [])
      .map((a) => `<button type="button" class="btn btn-sm ${a.primary ? 'btn-primary' : 'btn-ghost'}" data-ph-action="${esc(a.action)}">${esc(a.label)}</button>`)
      .join('');
    state.placeholderKind = spec.kind || 'info';
  }
  function hidePlaceholder() {
    const ph = $('stage-placeholder');
    if (ph && !ph.classList.contains('hidden')) ph.classList.add('hidden');
    state.placeholderKind = null;
  }
  function clearFrame() {
    const img = $('live-frame');
    if (state.frame.url) URL.revokeObjectURL(state.frame.url);
    state.frame = { url: null, cam: null, lastOk: 0 };
    if (img) { img.classList.add('hidden'); img.removeAttribute('src'); }
    state.lastBaysSig = '';
  }

  // ------------------------------------------------------------------ live feed
  async function loadFrame() {
    if (state.polls.frameBusy || state.switching) return;
    const rtStatus = state.runtime && state.runtime.status;
    if (rtStatus === 'starting' || rtStatus === 'error' || rtStatus === 'unconfigured') return;
    state.polls.frameBusy = true;
    const cam = state.activeCamera;
    try {
      const res = await fetch(`/api/frame?annotated=1&t=${Date.now()}`, { cache: 'no-store' });
      if (res.ok) {
        const blob = await res.blob();
        if (state.activeCamera !== cam) return;
        const url = URL.createObjectURL(blob);
        const img = $('live-frame');
        const old = state.frame.url;
        img.src = url;
        img.classList.remove('hidden');
        state.frame.url = url;
        state.frame.cam = cam;
        state.frame.lastOk = Date.now();
        if (old) URL.revokeObjectURL(old);
        if (state.placeholderKind === 'waiting-frame') hidePlaceholder();
      } else if (state.frame.cam === cam && Date.now() - state.frame.lastOk > 9000) {
        clearFrame();
      }
    } catch (err) {
      /* Connectivity is reflected by pollState; keep the last frame visible. */
    } finally {
      state.polls.frameBusy = false;
    }
  }
  async function frameLoop() {
    await loadFrame();
    const status = state.runtime && state.runtime.status;
    const delay = status === 'running' ? 125 : (status === 'paused' || status === 'ended' || status === 'ready') ? 650 : 1100;
    setTimeout(frameLoop, delay);
  }

  // ------------------------------------------------------------------- cameras
  function renderCameraSelect() {
    const select = $('camera-select');
    if (!select) return;
    if (!state.cameras.length) {
      select.innerHTML = '<option value="">No cameras configured</option>';
      select.disabled = true;
      return;
    }
    select.disabled = false;
    select.innerHTML = state.cameras.map((cam) => {
      const label = cam.name;
      return `<option value="${esc(cam.id)}"${cam.id === state.activeCamera ? ' selected' : ''}>${esc(label)}</option>`;
    }).join('');
  }

  async function refreshCameras() {
    try {
      const data = await api('/api/cameras');
      state.cameras = data.cameras || [];
      state.activeCamera = data.active_camera || null;
      renderCameraSelect();
      return data;
    } catch (err) {
      return null;
    }
  }

  async function refreshConfig(force = false) {
    if (!state.activeCamera) {
      state.config = null;
      state.configCameraId = null;
      PS.onConfigLoaded?.();
      return;
    }
    if (!force && state.config && state.configCameraId === state.activeCamera) return;
    if (state.polls.configBusy && state.polls.configPromise) {
      await state.polls.configPromise.catch(() => {});
      return;
    }
    state.polls.configBusy = true;
    const seq = ++ed.configSeq;
    const requested = state.activeCamera;
    const job = (async () => {
      try {
        const data = await api('/api/config');
        if (seq !== ed.configSeq || requested !== state.activeCamera) return;
        state.config = data;
        state.configCameraId = data.camera.id;
        PS.onConfigLoaded?.();
      } catch (err) {
        toast(`Could not load camera configuration: ${err.message}`, 'error', 6500);
      } finally {
        if (seq === ed.configSeq) { state.polls.configBusy = false; state.polls.configPromise = null; }
      }
    })();
    state.polls.configPromise = job;
    await job;
  }

  async function refreshEvents() {
    const cam = state.activeCamera;
    state.eventsAt = Date.now();
    if (!cam) {
      state.events = [];
      state.eventsTotal = 0;
      renderEvents();
      return;
    }
    try {
      const data = await api(`/api/events?camera_id=${enc(cam)}&limit=12`);
      if (state.activeCamera !== cam) return;
      state.events = data.events || [];
      state.eventsTotal = data.total || 0;
      renderEvents();
    } catch (err) { /* transient */ }
  }

  function renderEvents() {
    const box = $('live-events');
    if (!box) return;
    const events = state.events || [];
    const sig = `${state.activeCamera || ''}|${state.eventsTotal}|` + events.map((e) => `${e.id}:${e.to_state}`).join(',');
    if (sig === state.eventsSig) return;
    state.eventsSig = sig;
    if (!events.length) {
      box.innerHTML = '<div class="empty-note">No state transitions recorded yet for this camera.</div>';
      return;
    }
    box.innerHTML = events.map((ev) => {
      const from = STATE_LABEL[ev.from_state] || ev.from_state;
      const to = STATE_LABEL[ev.to_state] || ev.to_state;
      return `<div class="event-row">
        <span class="when" title="${esc(fmtDateTime(ev.ts))}">${esc(fmtAgo(ev.ts))}</span>
        <span class="bay" title="${esc(ev.bay_id)}">${esc(ev.bay_id)}</span>
        <span class="transition"><span class="st ${esc(ev.from_state)}">${esc(from)}</span><span class="faint">→</span><span class="st ${esc(ev.to_state)}">${esc(to)}</span></span>
        <span class="conf" title="confidence">${Math.round(Number(ev.confidence) * 100)}%</span>
      </div>`;
    }).join('');
  }

  async function switchCamera(cameraId) {
    if (!cameraId || cameraId === state.activeCamera) return;
    const select = $('camera-select');
    if (select) select.disabled = true;
    state.switching = true;
    try {
      await api('/api/cameras/switch', { method: 'POST', body: { camera_id: cameraId } });
      const chosen = state.cameras.find((c) => c.id === cameraId);
      state.activeCamera = cameraId;
      state.runtime = null;
      state.events = [];
      state.eventsTotal = 0;
      state.eventsSig = '';
      state.config = null;
      state.configCameraId = null;
      state.lastBaysSig = '';
      state.trends.data = null;
      state.trends.events = [];
      state.trends.loaded = false;
      clearFrame();
      PS.onCameraSwitched?.();
      toast(`Switched to ${chosen ? chosen.name : cameraId}`, 'info', 2600);
      await refreshCameras();
      await refreshConfig(true);
      await pollState();
      await refreshEvents();
      if (state.tab === 'calibrate') PS.onEnterCalibrate?.();
      if (state.tab === 'trends') PS.onEnterTrends?.();
    } catch (err) {
      toast(`Could not switch camera: ${err.message}`, 'error', 6500);
      renderCameraSelect();
    } finally {
      state.switching = false;
    }
  }

  async function reloadConfigFromDisk() {
    const btn = $('btn-reload-config');
    if (btn) btn.classList.add('spinning');
    state.switching = true;
    try {
      await api('/api/config/reload', { method: 'POST' });
      state.config = null;
      state.configCameraId = null;
      state.lastBaysSig = '';
      state.events = [];
      state.eventsSig = '';
      state.trends.loaded = false;
      clearFrame();
      PS.onCameraSwitched?.();
      await refreshCameras();
      await refreshConfig(true);
      await pollState();
      await refreshPresets();
      if (state.tab === 'calibrate') PS.onEnterCalibrate?.();
      if (state.tab === 'trends') PS.onEnterTrends?.();
      toast('Configuration reloaded from disk.', 'success');
    } catch (err) {
      toast(`Could not reload configuration: ${err.message}`, 'error', 7500);
    } finally {
      state.switching = false;
      if (btn) btn.classList.remove('spinning');
    }
  }

  // --------------------------------------------------------------- state polling
  async function pollState() {
    if (state.polls.stateBusy) return;
    state.polls.stateBusy = true;
    try {
      const rt = await api('/api/state');
      state.connected = true;
      state.runtime = rt;
      const active = rt && rt.camera && rt.camera.id ? rt.camera.id : null;
      if (active && active !== state.activeCamera) {
        state.activeCamera = active;
        renderCameraSelect();
        await refreshConfig(true);
      }
      PS.renderLive?.(rt);
      if (state.tab === 'calibrate') PS.updateCalibrateLive?.();
      if (Date.now() - state.eventsAt > 2500) refreshEvents();
    } catch (err) {
      state.connected = false;
      state.runtime = null;
      PS.renderOffline?.(err.message);
    } finally {
      state.polls.stateBusy = false;
    }
  }

  // ---------------------------------------------------------------------- tabs
  function setTab(tab) {
    if (!['live', 'calibrate', 'dataset', 'trends', 'help'].includes(tab)) tab = 'live';
    state.tab = tab;
    document.querySelectorAll('.tab').forEach((btn) => {
      const on = btn.dataset.tab === tab;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    document.querySelectorAll('.tab-panel').forEach((panel) => {
      panel.classList.toggle('active', panel.id === `tab-${tab}`);
    });
    try { history.replaceState(null, '', `#${tab}`); } catch (err) { /* ignore */ }
    if (tab === 'calibrate') PS.onEnterCalibrate?.();
    else if (tab === 'trends') PS.onEnterTrends?.();
    else if (tab === 'dataset') PS.onEnterDataset?.();
  }

  // ----------------------------------------------------------- presets (shared)
  async function refreshPresets() {
    try {
      const data = await api('/api/presets');
      state.presets = data.presets || [];
      PS.renderPresets?.();
    } catch (err) {
      state.presets = [];
      PS.renderPresets?.();
    }
  }

  // ---------------------------------------------------------------------- init
  async function init() {
    document.querySelectorAll('.tab').forEach((btn) => btn.addEventListener('click', () => setTab(btn.dataset.tab)));
    const select = $('camera-select');
    if (select) select.addEventListener('change', () => switchCamera(select.value));
    const reload = $('btn-reload-config');
    if (reload) reload.addEventListener('click', reloadConfigFromDisk);
    const phActions = $('ph-actions');
    if (phActions) {
      phActions.addEventListener('click', (event) => {
        const btn = event.target.closest('[data-ph-action]');
        if (!btn) return;
        const action = btn.dataset.phAction;
        if (action === 'goto-calibrate') setTab('calibrate');
        else if (action === 'goto-help') setTab('help');
        else if (action === 'goto-dataset') setTab('dataset');
        else if (action === 'reload') reloadConfigFromDisk();
        else if (action === 'reload-page') location.reload();
      });
    }
    PS.initLive?.();
    PS.initCalibrate?.();
    PS.initTrends?.();
    PS.initDataset?.();

    const initial = (location.hash || '').replace('#', '');
    if (['calibrate', 'dataset', 'trends', 'help'].includes(initial)) state.tab = initial;
    setTab(state.tab);

    await refreshCameras();
    if (!state.activeCamera) setTab('dataset');
    await refreshConfig(true);
    await pollState();
    refreshPresets();
    setInterval(pollState, 900);
    frameLoop();
  }

  window.PS = {
    $, esc, clamp, round2, deepCopy, icon, enc, pad, signed,
    STATE_LABEL, STATUS_TEXT, TOOL_HINTS,
    api, toast, toDate, fmtClock, fmtDateTime, fmtTick, fmtAgo, fmtSec,
    state, ed, init, setTab, setPlaceholder, hidePlaceholder, clearFrame, loadFrame,
    switchCamera, reloadConfigFromDisk, refreshCameras, refreshConfig, refreshEvents, renderEvents,
    pollState, refreshPresets,
  };
})();
