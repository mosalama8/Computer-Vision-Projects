/* ParkSense dashboard — Calibrate side panels: baseline, presets, settings, camera. */
(() => {
  'use strict';
  const PS = window.PS;
  const { $, esc, icon, api, toast, state, ed, fmtDateTime, enc, clamp } = PS;

  const PLACEHOLDER_BASELINE = 'data:image/svg+xml;utf8,' + encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="144"><rect width="100%" height="100%" fill="#0a1119"/><text x="50%" y="50%" fill="#63758c" font-family="sans-serif" font-size="13" text-anchor="middle" dominant-baseline="middle">No baseline</text></svg>'
  );

  // ------------------------------------------------------------------ settings
  const num = (key, label, step, min, max, hint) => ({ key, label, type: 'number', step, min, max, hint });
  const chk = (key, label, hint = '') => ({ key, label, type: 'checkbox', hint });
  const SETTINGS_GROUPS = [
    {
      title: 'Thresholds', note: 'score boundaries', open: true,
      fields: [
        num('detection.occupied_threshold', 'Occupied threshold', 0.01, 0.5, 0.95, 'Fused score ≥ this → occupied.'),
        num('detection.free_threshold', 'Free threshold', 0.01, 0.05, 0.5, 'Fused score ≤ this → free. Keep a gap of at least 0.04.'),
        num('detection.disagreement_penalty', 'Disagreement penalty', 0.05, 0, 1, 'How strongly conflicting evidence pulls the score toward 0.5 (uncertain).'),
      ],
    },
    {
      title: 'Evidence weights & ranges', note: 'fusion', open: false,
      fields: [
        num('detection.weight_edge', 'Edge weight', 0.05, 0, 1, 'Static edge-density evidence.'),
        num('detection.weight_reference', 'Reference weight', 0.05, 0, 1, 'Empty-lot reference difference evidence (needs a baseline).'),
        num('detection.weight_foreground', 'MOG2 boost weight', 0.05, 0, 1, 'Relative foreground boost; low motion never proves a bay is free.'),
        num('detection.edge_low', 'Edge score low', 0.005, 0, 1, 'Edge density mapped to score 0.'),
        num('detection.edge_high', 'Edge score high', 0.005, 0, 1, 'Edge density mapped to score 1.'),
        num('detection.reference_low', 'Reference score low', 0.005, 0, 1, 'Changed-pixel ratio mapped to score 0.'),
        num('detection.reference_high', 'Reference score high', 0.005, 0, 1, 'Changed-pixel ratio mapped to score 1.'),
        num('detection.foreground_low', 'MOG2 score low', 0.01, 0, 1, 'Foreground ratio mapped to score 0.'),
        num('detection.foreground_high', 'MOG2 score high', 0.01, 0, 1, 'Foreground ratio mapped to score 1.'),
      ],
    },
    {
      title: 'Image processing', note: 'edges, masks, MOG2', open: false,
      fields: [
        num('detection.canny_low', 'Canny low', 1, 0, 255, 'Lower hysteresis threshold; must be < Canny high.'),
        num('detection.canny_high', 'Canny high', 1, 0, 255, 'Upper hysteresis threshold.'),
        num('detection.blur_kernel', 'Blur kernel (odd)', 2, 1, 21, 'Gaussian blur size before edges / difference.'),
        num('detection.mask_erode_px', 'Mask erode (px)', 1, 0, 30, 'Shrinks each bay polygon before scoring, ignoring paint and adjacent cars.'),
        num('detection.reference_pixel_threshold', 'Reference pixel threshold', 1, 1, 100, 'Per-pixel grey-level difference counted as “changed” vs the baseline.'),
        num('detection.edge_baseline_sigma', 'Edge baseline σ', 0.25, 0, 6, 'How many baseline σ above the empty bay counts as extra edges.'),
        num('detection.edge_scale_floor', 'Edge scale floor', 0.005, 0.001, 0.2, 'Minimum score normalisation width (fraction of bay area).'),
        num('detection.min_bay_area_px', 'Min bay area (px²)', 25, 25, 500000, 'Bays smaller than this are always uncertain.'),
        num('detection.warmup_frames', 'Warm-up frames', 1, 0, 180, 'Video frames skipped while learning when no baseline exists.'),
        num('detection.background_history', 'MOG2 history', 10, 30, 5000, 'Number of frames the background model remembers.'),
        num('detection.background_var_threshold', 'MOG2 variance threshold', 1, 1, 200, 'Higher values make the background model less sensitive to noise.'),
        num('detection.background_learning_rate', 'MOG2 learning rate', 0.0001, 0.0001, 0.2, 'Low values keep parked cars in the foreground for longer.'),
        chk('detection.illumination_normalize', 'Normalise global illumination', 'Matches frame brightness/variance to the baseline before differencing.'),
      ],
    },
    {
      title: 'Temporal smoothing', note: 'video only', open: false,
      fields: [
        num('smoothing.alpha', 'EMA alpha', 0.05, 0.05, 1, 'Score smoothing per frame (higher = faster reaction, less stable).'),
        num('smoothing.enter_frames', 'Enter occupied frames', 1, 1, 120, 'Frames the score must stay high before a bay is shown occupied.'),
        num('smoothing.exit_frames', 'Exit to free frames', 1, 1, 120, 'Frames the score must stay low before a bay is shown free.'),
        num('smoothing.uncertain_after', 'Uncertain after N frames', 1, 1, 120, 'Frames without a decisive state before reporting uncertain.'),
      ],
    },
    {
      title: 'Stability checks', note: 'shake / blur guards', open: false,
      fields: [
        chk('stability.enabled', 'Enable stability guards', 'Forces bays uncertain on camera movement or defocus.'),
        num('stability.analysis_width', 'Analysis width (px)', 16, 80, 960, 'Downscaled width used for shake/blur analysis.'),
        num('stability.max_shift_px', 'Max shift (px)', 0.1, 0, 30, 'Global shift (at analysis scale) tolerated before motion is flagged.'),
        num('stability.max_frame_diff', 'Max frame difference', 0.01, 0, 1, 'Normalised adjacent-frame difference that counts as a jump.'),
        num('stability.unstable_frames', 'Frames to confirm unstable', 1, 1, 30, 'Consecutive bad frames before the instability warning engages.'),
        num('stability.blur_min_variance', 'Blur min variance', 1, 0, 2000, 'Laplacian variance below this looks blurred/out of focus.'),
      ],
    },
    {
      title: 'Logging', note: 'SQLite samples & CSV', open: false,
      fields: [
        chk('logging.enabled', 'Record occupancy samples', 'Writes trend samples to the local SQLite database.'),
        num('logging.sample_interval_seconds', 'Sample interval (s)', 1, 1, 3600, 'Minimum time between stored samples per camera.'),
      ],
    },
  ];
  const SETTINGS_FIELDS = SETTINGS_GROUPS.flatMap((g) => g.fields);

  function getPath(target, path) {
    return path.split('.').reduce((acc, key) => (acc == null ? undefined : acc[key]), target);
  }
  function setPath(target, path, value) {
    const parts = path.split('.');
    let node = target;
    for (let i = 0; i < parts.length - 1; i++) node = node[parts[i]];
    node[parts[parts.length - 1]] = value;
  }

  function fieldHtml(field, value) {
    const id = `set-${field.key.replace(/\./g, '-')}`;
    if (field.type === 'checkbox') {
      return `<label class="check-field" for="${id}"><input type="checkbox" id="${id}" data-setting="${esc(field.key)}"${value ? ' checked' : ''}><span>${esc(field.label)}${field.hint ? `<br><span class="hint">${esc(field.hint)}</span>` : ''}</span></label>`;
    }
    const val = value === null || value === undefined ? '' : value;
    return `<div class="field"><label for="${id}">${esc(field.label)}</label><input type="number" id="${id}" data-setting="${esc(field.key)}" min="${field.min}" max="${field.max}" step="${field.step}" value="${esc(val)}" inputmode="decimal" autocomplete="off"><div class="hint">${esc(field.hint || '')}</div></div>`;
  }

  function renderSettingsForm() {
    const form = $('settings-form');
    if (!form) return;
    const cam = state.config && state.config.camera;
    if (!cam) {
      form.innerHTML = '<div class="empty-note">No camera selected.</div>';
      return;
    }
    form.innerHTML = SETTINGS_GROUPS.map((group) => {
      const body = group.fields.map((f) => fieldHtml(f, getPath(cam, f.key))).join('');
      return `<details class="settings-group"${group.open ? ' open' : ''}><summary><span>${esc(group.title)}</span><span class="sum-note">${esc(group.note)}</span></summary><div class="settings-body">${body}</div></details>`;
    }).join('');
  }

  function buildSettingsPayload() {
    const cam = state.config.camera;
    const payload = {
      detection: PS.deepCopy(cam.detection),
      smoothing: PS.deepCopy(cam.smoothing),
      stability: PS.deepCopy(cam.stability),
      logging: PS.deepCopy(cam.logging),
    };
    delete payload.detection.baseline;
    document.querySelectorAll('#settings-form [data-setting]').forEach((el) => {
      const path = el.dataset.setting;
      if (el.type === 'checkbox') { setPath(payload, path, el.checked); return; }
      if (String(el.value).trim() === '') throw new Error(`“${path}” needs a numeric value.`);
      const value = Number(el.value);
      if (!Number.isFinite(value)) throw new Error(`“${path}” must be a number.`);
      setPath(payload, path, value);
    });
    return payload;
  }

  async function saveSettings() {
    if (!state.config) return;
    const btn = $('btn-save-settings');
    let payload;
    try { payload = buildSettingsPayload(); }
    catch (err) { toast(err.message, 'error', 5000); return; }
    btn.disabled = true;
    try {
      await api('/api/config/settings', { method: 'PUT', body: payload });
      toast('Detection settings saved. Camera restarted with the new parameters.', 'success', 4200);
      await PS.refreshConfig(true);
      await PS.pollState();
    } catch (err) {
      toast(`Settings were not saved:\n${err.message}`, 'error', 8000);
    } finally {
      btn.disabled = false;
    }
  }

  // --------------------------------------------------------------- camera form
  function renderCameraForm() {
    const box = $('camera-form');
    if (!box) return;
    const cam = state.config && state.config.camera;
    if (!cam) {
      box.innerHTML = '<div class="empty-note" style="grid-column:span 2">No camera selected.</div>';
      return;
    }
    const isImage = cam.source.type === 'image';
    box.innerHTML = `
      <div class="field"><label for="cam-name">Display name</label><input id="cam-name" type="text" maxlength="100" value="${esc(cam.name)}" autocomplete="off"></div>
      <div class="field"><label for="cam-location">Location</label><input id="cam-location" type="text" maxlength="120" value="${esc(cam.location || '')}" autocomplete="off" placeholder="e.g. North lot, level 2"></div>
      <div class="field wide"><label for="cam-source-path">Source path <span class="faint">· relative to configs/cameras.yaml</span></label><input id="cam-source-path" type="text" value="${esc(cam.source.path)}" spellcheck="false" autocomplete="off"></div>
      <div class="field"><label for="cam-max-fps">Max FPS (video)</label><input id="cam-max-fps" type="number" min="1" max="60" step="0.5" value="${esc(cam.source.max_fps)}"${isImage ? ' disabled' : ''}></div>
      <label class="check-field"><input id="cam-loop" type="checkbox"${cam.source.loop ? ' checked' : ''}${isImage ? ' disabled' : ''}><span>Loop video${isImage ? ' <span class="faint">(stills ignore this)</span>' : ''}</span></label>
      <div class="field wide"><label for="cam-notes">Notes</label><textarea id="cam-notes" maxlength="500" rows="2" placeholder="Anything future-you should know about this view">${esc(cam.notes || '')}</textarea></div>`;
  }

  async function saveCamera() {
    if (!state.config) return;
    const cam = state.config.camera;
    const name = $('cam-name').value.trim();
    const path = $('cam-source-path').value.trim();
    if (!name) { toast('Display name cannot be empty.', 'error'); return; }
    if (!path) { toast('Source path cannot be empty.', 'error'); return; }
    const isImage = cam.source.type === 'image';
    const maxFps = isImage ? Number(cam.source.max_fps) : Number($('cam-max-fps').value);
    const loop = isImage ? Boolean(cam.source.loop) : $('cam-loop').checked;
    const payload = {
      name,
      location: $('cam-location').value.trim(),
      notes: $('cam-notes').value,
      source: { type: cam.source.type, path, loop, max_fps: Number.isFinite(maxFps) ? maxFps : 12.0 },
    };
    const btn = $('btn-save-camera');
    btn.disabled = true;
    try {
      await api('/api/config/settings', { method: 'PUT', body: payload });
      toast('Camera settings saved. Runtime restarted.', 'success', 3800);
      await PS.refreshCameras();
      await PS.refreshConfig(true);
      await PS.pollState();
    } catch (err) {
      toast(`Camera settings were not saved:\n${err.message}`, 'error', 8000);
    } finally {
      btn.disabled = false;
    }
  }

  // ------------------------------------------------------------------ baseline
  function baselineState() {
    const cam = state.config && state.config.camera;
    const b = (cam && cam.detection && cam.detection.baseline) || {};
    const configured = Boolean(b.path);
    const rt = state.runtime;
    const sameCam = Boolean(rt && rt.camera && state.config && rt.camera.id === state.config.camera.id);
    const available = configured && sameCam ? Boolean(rt.processing && rt.processing.baseline_used) : false;
    return { cam, b, configured, available, error: sameCam && rt.baseline ? rt.baseline.error : null };
  }

  function renderBaselinePanel() {
    const badge = $('baseline-badge');
    const thumb = $('baseline-thumb');
    const meta = $('baseline-meta');
    if (!badge || !thumb || !meta) return;
    const { cam, b, configured, available } = baselineState();
    if (!cam) {
      badge.className = 'badge';
      badge.textContent = 'No camera';
      thumb.onerror = null;
      thumb.src = PLACEHOLDER_BASELINE;
      meta.innerHTML = '<div class="empty-note">Select a camera to manage its baseline.</div>';
      updateBaselineControls();
      return;
    }
    const rt = state.runtime;
    const sameCam = Boolean(rt && rt.camera && rt.camera.id === cam.id);
    const starting = sameCam && ['starting', 'unconfigured'].includes(rt.status);
    if (configured && available) {
      badge.className = 'badge badge-good';
      badge.textContent = 'Active';
      thumb.onerror = () => { thumb.onerror = null; thumb.src = PLACEHOLDER_BASELINE; };
      thumb.src = `/api/baseline/preview?t=${enc(b.sha256 || b.captured_at || String(Date.now()))}`;
    } else if (configured && starting) {
      badge.className = 'badge';
      badge.textContent = 'Starting…';
      thumb.onerror = null;
      thumb.src = PLACEHOLDER_BASELINE;
    } else {
      badge.className = `badge${configured ? ' badge-warn' : ''}`;
      badge.textContent = configured ? 'Unavailable' : 'None';
      thumb.onerror = null;
      thumb.src = PLACEHOLDER_BASELINE;
    }
    const rows = [];
    rows.push(['Status', configured ? (available ? 'Loaded' : starting ? 'Waiting for first frame' : 'Not loaded') : 'Not captured']);
    rows.push(['Captured', b.captured_at ? fmtDateTime(b.captured_at) : '—']);
    rows.push(['Image size', b.image_size && b.image_size.length === 2 ? `${b.image_size[0]}×${b.image_size[1]} px` : '—']);
    rows.push(['Calibrated bays', String(Object.keys(b.bays || {}).length)]);
    if (b.path) rows.push(['File', String(b.path).split(/[\\/]/).pop()]);
    if (b.sha256) rows.push(['SHA-256', `${String(b.sha256).slice(0, 12)}…`]);
    meta.innerHTML = rows.map(([k, v]) => `<div class="kv-row"><span class="k">${esc(k)}</span><span class="v" title="${esc(v)}">${esc(v)}</span></div>`).join('');
    updateBaselineControls();
  }

  function updateBaselineControls() {
    const { cam, configured } = baselineState();
    const rt = state.runtime;
    const capture = $('btn-capture-baseline');
    const del = $('btn-delete-baseline');
    if (!capture || !del) return;
    const hasBays = Boolean(cam && cam.bays && cam.bays.length);
    const hasResolution = Boolean(rt && rt.processing && Array.isArray(rt.processing.resolution) && rt.processing.resolution.length === 2 && rt.processing.resolution[0] > 0);
    const runtimeReady = Boolean(rt && rt.camera && rt.runtime_alive !== false && !['starting', 'error', 'unconfigured'].includes(rt.status) && hasResolution);
    capture.disabled = !hasBays || !runtimeReady;
    capture.title = !hasBays ? 'Draw and save at least one bay first.'
      : !runtimeReady ? 'Wait until the camera runtime has produced a frame.'
      : 'Use the current raw frame as the empty-lot baseline';
    del.disabled = !configured;
  }

  async function captureBaseline() {
    const rt = state.runtime;
    if (!rt || !state.config) return;
    const occupied = Number(rt.occupancy && rt.occupancy.occupied) || 0;
    let force = false;
    if (occupied > 0) {
      const ok = window.confirm(`The current frame shows ${occupied} occupied bay(s).\n\nA baseline must show an EMPTY lot — otherwise parked cars get baked into the reference image. Use this frame as the baseline anyway?`);
      if (!ok) return;
      force = true;
    } else {
      const ok = window.confirm('Capture the CURRENT frame as the empty-lot baseline?\n\nMake sure every bay is empty: no vehicle, person or temporary object.');
      if (!ok) return;
    }
    const btn = $('btn-capture-baseline');
    btn.disabled = true;
    try {
      const res = await api(`/api/baseline/capture${force ? '?force=true' : ''}`, { method: 'POST' });
      const size = res.baseline && res.baseline.image_size ? `${res.baseline.image_size[0]}×${res.baseline.image_size[1]}` : 'image';
      toast(`Empty-lot baseline captured (${size}). Statistics computed; runtime restarted.`, 'success', 4600);
      await PS.refreshConfig(true);
      await PS.pollState();
    } catch (err) {
      toast(`Baseline was not captured:\n${err.message}`, 'error', 7500);
    } finally {
      updateBaselineControls();
    }
  }

  async function uploadBaseline(event) {
    const input = event.target;
    const file = input.files && input.files[0];
    if (!file) return;
    if (!state.config || !state.config.camera.bays.length) {
      toast('Save at least one bay before uploading a baseline.', 'error', 4500);
      input.value = '';
      return;
    }
    const form = new FormData();
    form.append('file', file);
    toast('Uploading baseline and computing bay statistics…', 'info', 2200);
    try {
      const res = await api('/api/baseline/upload', { method: 'POST', body: form });
      const size = res.baseline && res.baseline.image_size ? `${res.baseline.image_size[0]}×${res.baseline.image_size[1]}` : 'image';
      toast(`Baseline saved from ${file.name} (${size}). Runtime restarted.`, 'success', 4600);
      await PS.refreshConfig(true);
      await PS.pollState();
    } catch (err) {
      toast(`Baseline upload failed:\n${err.message}`, 'error', 8000);
    } finally {
      input.value = '';
    }
  }

  async function removeBaseline() {
    const { configured } = baselineState();
    if (!configured) return;
    if (!window.confirm('Remove the empty-lot baseline from this camera? Detection will fall back to edge/MOG2 evidence with capped confidence until you add another one.')) return;
    try {
      await api('/api/baseline', { method: 'DELETE' });
      toast('Baseline removed. Runtime restarted without a reference image.', 'success', 3800);
      await PS.refreshConfig(true);
      await PS.pollState();
    } catch (err) {
      toast(`Could not remove baseline: ${err.message}`, 'error', 6000);
    }
  }

  // ------------------------------------------------------------------- presets
  function currentBaysPayload() {
    return ed.bays.map((b) => ({
      id: String(b.id).trim(),
      name: String(b.name || b.id).trim() || String(b.id).trim(),
      polygon: b.polygon.map((p) => [PS.round2(p[0]), PS.round2(p[1])]),
      enabled: b.enabled !== false,
      notes: String(b.notes || ''),
    }));
  }

  function renderPresets() {
    const box = $('preset-list');
    if (!box) return;
    const presets = state.presets || [];
    if (!presets.length) {
      box.innerHTML = '<div class="empty-note">No presets saved yet.</div>';
      return;
    }
    box.innerHTML = presets.map((p) => {
      const size = p.image_size && p.image_size.length === 2 ? ` · ${p.image_size[0]}×${p.image_size[1]}` : '';
      return `<div class="preset-item">
        <div class="pi-body"><div class="pi-name" title="${esc(p.name)}">${esc(p.name)}</div><div class="pi-meta">${Number(p.bay_count) || 0} bay${Number(p.bay_count) === 1 ? '' : 's'} · ${esc(p.camera_id || '—')}${size} · ${esc(fmtDateTime(p.created_at))}</div></div>
        <button type="button" class="btn btn-sm" data-preset-action="apply" data-preset-name="${esc(p.name)}">Apply</button>
        <button type="button" class="btn btn-danger-ghost btn-sm btn-icon" data-preset-action="delete" data-preset-file="${esc(p.filename)}" title="Delete preset" aria-label="Delete preset ${esc(p.name)}">${icon('trash', 'icon-sm')}</button>
      </div>`;
    }).join('');
  }

  async function savePreset() {
    const input = $('preset-name');
    const name = input.value.trim();
    if (!/^[A-Za-z0-9][A-Za-z0-9 _-]{0,39}$/.test(name)) {
      toast('Preset name must be 1–40 characters: letters, digits, spaces, “-” or “_”, starting with a letter or digit.', 'error', 5500);
      return;
    }
    if (!ed.bays.length) { toast('Draw at least one bay before saving a preset.', 'info'); return; }
    const btn = $('btn-save-preset');
    btn.disabled = true;
    try {
      const res = await api('/api/presets', { method: 'POST', body: { name, bays: currentBaysPayload() } });
      toast(`Preset “${res.name}” saved (${res.bay_count} bays).`, 'success', 3600);
      input.value = '';
      await PS.refreshPresets();
    } catch (err) {
      toast(`Preset was not saved:\n${err.message}`, 'error', 7500);
    } finally {
      btn.disabled = false;
    }
  }

  async function onPresetListClick(event) {
    const btn = event.target.closest('[data-preset-action]');
    if (!btn) return;
    const action = btn.dataset.presetAction;
    if (action === 'apply') {
      const name = btn.dataset.presetName;
      const ok = window.confirm(`Apply preset “${name}”?\n\nIt replaces the ${ed.bays.length} ROI(s) currently on this camera. The runtime will restart.`);
      if (!ok) return;
      try {
        const res = await api('/api/presets/apply', { method: 'POST', body: { name } });
        toast(`Preset “${name}” applied (${res.bay_count} bays).`, 'success', 3600);
        await PS.refreshConfig(true);
        await PS.pollState();
      } catch (err) {
        toast(`Preset was not applied:\n${err.message}`, 'error', 8000);
      }
    } else if (action === 'delete') {
      const file = btn.dataset.presetFile;
      if (!window.confirm(`Delete preset file “${file}”? This cannot be undone.`)) return;
      try {
        await api(`/api/presets/${enc(file)}`, { method: 'DELETE' });
        toast('Preset deleted.', 'success', 2600);
        await PS.refreshPresets();
      } catch (err) {
        toast(`Preset was not deleted: ${err.message}`, 'error', 6500);
      }
    }
  }

  // --------------------------------------------------------------------- hooks
  function onConfigLoaded() {
    PS.loadEditorFromConfig(true);
    renderBaselinePanel();
    renderSettingsForm();
    renderCameraForm();
    renderPresets();
    if (state.tab === 'calibrate') PS.loadEditorFrame();
  }

  function onCameraSwitched() {
    ed.selected = null; ed.vertex = null; ed.draft = []; ed.gridQuad = []; ed.drag = null;
    PS.resetEditorFrame();
    PS.loadEditorFromConfig(false);
    renderBaselinePanel();
    renderSettingsForm();
    renderCameraForm();
  }

  function onEnterCalibrate() {
    const needsConfig = state.activeCamera && (!state.config || state.configCameraId !== state.activeCamera);
    const load = () => { PS.layoutEditor(); PS.loadEditorFrame(); };
    if (needsConfig) PS.refreshConfig(true).then(load); else load();
    PS.refreshPresets();
    renderBaselinePanel();
  }

  function updateCalibrateLive() {
    const { configured } = baselineState();
    const badge = $('baseline-badge');
    const rt = state.runtime;
    if (badge && state.config && rt && rt.camera && rt.camera.id === state.config.camera.id && configured) {
      const available = Boolean(rt.processing && rt.processing.baseline_used);
      badge.className = `badge ${available ? 'badge-good' : 'badge-warn'}`;
      badge.textContent = available ? 'Active' : (rt.baseline && rt.baseline.error ? 'Load error' : 'File missing');
    }
    updateBaselineControls();
  }

  function initCalibrate() {
    PS.initEditor();
    $('btn-capture-baseline').addEventListener('click', captureBaseline);
    $('baseline-file').addEventListener('change', uploadBaseline);
    $('btn-delete-baseline').addEventListener('click', removeBaseline);
    $('btn-save-preset').addEventListener('click', savePreset);
    $('preset-name').addEventListener('keydown', (event) => { if (event.key === 'Enter') { event.preventDefault(); savePreset(); } });
    $('preset-list').addEventListener('click', onPresetListClick);
    $('btn-save-settings').addEventListener('click', saveSettings);
    $('btn-save-camera').addEventListener('click', saveCamera);
  }

  PS.onConfigLoaded = onConfigLoaded;
  PS.onCameraSwitched = onCameraSwitched;
  PS.onEnterCalibrate = onEnterCalibrate;
  PS.updateCalibrateLive = updateCalibrateLive;
  PS.renderPresets = renderPresets;
  PS.initCalibrate = initCalibrate;
})();
