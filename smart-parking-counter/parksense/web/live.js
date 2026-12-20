/* ParkSense dashboard — Live tab rendering, transport controls, snapshots. */
(() => {
  'use strict';
  const PS = window.PS;
  const { $, esc, icon, api, toast, state, STATE_LABEL, STATUS_TEXT, clamp, fmtSec } = PS;

  const isStaticRuntime = (rt) => Boolean(rt && (rt.source?.static === true || rt.camera?.source_type === 'image'));
  const setPlayIcon = (showPlay) => {
    const use = $('play-icon-use');
    if (use) use.setAttribute('href', showPlay ? '#i-play' : '#i-pause');
  };

  function updateSeekFill() {
    const el = $('seek');
    if (!el) return;
    const min = Number(el.min) || 0;
    const max = Number(el.max) || 1;
    const value = Number(el.value) || 0;
    el.style.setProperty('--fill', `${clamp(((value - min) / (max - min)) * 100, 0, 100)}%`);
  }

  // ------------------------------------------------------------------- header
  function renderHeader(rt) {
    const pill = $('status-pill');
    const text = $('status-text');
    if (!rt) {
      pill.className = 'status-pill error';
      text.textContent = 'Offline';
      return;
    }
    pill.className = `status-pill ${rt.status}`;
    text.textContent = STATUS_TEXT[rt.status] || rt.status;
  }

  // ------------------------------------------------------------------ summary
  function resetSummary() {
    const C = 2 * Math.PI * 50;
    const occEl = $('donut-occ');
    const uncEl = $('donut-unc');
    occEl.setAttribute('stroke-dasharray', `0 ${C.toFixed(2)}`);
    occEl.style.opacity = '0';
    uncEl.style.opacity = '0';
    $('occ-pct').textContent = '—';
    $('occ-big').textContent = '0 of 0';
    $('occ-sub').textContent = 'Waiting for results…';
    $('count-occupied').textContent = '0';
    $('count-free').textContent = '0';
    $('count-uncertain').textContent = '0';
    $('decisive-label').textContent = '0%';
    $('decisive-bar').style.width = '0%';
    const chip = $('live-baseline-chip');
    chip.className = 'badge';
    chip.textContent = '—';
  }

  function renderSummary(rt) {
    const occ = rt.occupancy || {};
    const total = Number(occ.total) || 0;
    const occupied = Number(occ.occupied) || 0;
    const free = Number(occ.free) || 0;
    const uncertain = Number(occ.uncertain) || 0;
    const C = 2 * Math.PI * 50;
    const occLen = total ? (occupied / total) * C : 0;
    const uncLen = total ? (uncertain / total) * C : 0;
    const occEl = $('donut-occ');
    const uncEl = $('donut-unc');
    occEl.setAttribute('stroke-dasharray', `${occLen.toFixed(2)} ${Math.max(0, C - occLen).toFixed(2)}`);
    occEl.setAttribute('stroke-dashoffset', '0');
    occEl.style.opacity = occLen > 0.2 ? '1' : '0';
    uncEl.setAttribute('stroke-dasharray', `${uncLen.toFixed(2)} ${Math.max(0, C - uncLen).toFixed(2)}`);
    uncEl.setAttribute('stroke-dashoffset', `${(-occLen).toFixed(2)}`);
    uncEl.style.opacity = uncLen > 0.2 ? '1' : '0';

    $('occ-pct').textContent = total ? `${Math.round(Number(occ.occupancy_pct) || 0)}%` : '—';
    $('occ-big').textContent = `${occupied} of ${total}`;
    $('occ-sub').textContent = total
      ? `${free} free · ${uncertain} uncertain`
      : 'No enabled bays configured for this camera';
    $('count-occupied').textContent = String(occupied);
    $('count-free').textContent = String(free);
    $('count-uncertain').textContent = String(uncertain);
    const decisive = total ? Number(occ.decisive_pct) || 0 : 0;
    $('decisive-label').textContent = `${decisive.toFixed(1)}%`;
    $('decisive-bar').style.width = `${clamp(decisive, 0, 100)}%`;

    const chip = $('live-baseline-chip');
    const b = rt.baseline || {};
    const used = Boolean(rt.processing && rt.processing.baseline_used);
    if (used) {
      chip.className = 'badge badge-good';
      chip.textContent = 'Baseline active';
      chip.title = `Empty-lot baseline loaded: ${b.path}`;
    } else if (b.configured) {
      chip.className = 'badge badge-warn';
      chip.textContent = 'Baseline unavailable';
      chip.title = b.error ? `Baseline error: ${b.error}` : 'The baseline image could not be loaded; falling back to edge/MOG2 evidence.';
    } else {
      chip.className = 'badge';
      chip.textContent = 'No baseline';
      chip.title = 'Capture an empty-lot photo in Calibrate for best results; confidence is capped without one.';
    }
  }

  // ------------------------------------------------------------------- alerts
  function renderAlerts(alerts) {
    const box = $('alert-list');
    if (!box) return;
    if (!alerts || !alerts.length) {
      box.innerHTML = `<div class="alert-ok">${icon('check')}No active alerts — inputs look stable.</div>`;
      return;
    }
    box.innerHTML = alerts.map((a) => {
      const level = a.level === 'error' ? 'error' : a.level === 'warning' ? 'warning' : 'info';
      const ic = level === 'info' ? 'info' : 'alert';
      return `<div class="alert ${level}">${icon(ic)}<div class="a-body"><div class="a-msg">${esc(a.message)}</div>${a.hint ? `<div class="a-hint">${esc(a.hint)}</div>` : ''}</div></div>`;
    }).join('');
  }

  // --------------------------------------------------------------------- bays
  function evidenceCell(label, value, score, active, title) {
    const width = clamp((Number(score) || 0) * 100, 0, 100);
    return `<div class="ev${active ? '' : ' off'}"${title ? ` title="${esc(title)}"` : ''}>
      <div class="k"><span>${esc(label)}</span><b>${esc(value)}</b></div>
      <div class="bar"><span style="width:${width.toFixed(0)}%"></span></div>
    </div>`;
  }

  function bayCardHtml(bay) {
    const ev = bay.evidence || {};
    const st = ['occupied', 'free', 'uncertain'].includes(bay.state) ? bay.state : 'uncertain';
    const confPct = Math.round((Number(bay.confidence) || 0) * 100);
    const hasRef = ev.reference_score !== null && ev.reference_score !== undefined;
    const hasFg = ev.foreground_score !== null && ev.foreground_score !== undefined;
    const edge = evidenceCell('Edge', Number(ev.edge_density || 0).toFixed(3), ev.edge_score, true, 'Canny edge density inside the bay (baseline-normalised when a baseline exists)');
    const ref = hasRef
      ? evidenceCell('Ref', `${Math.round(Number(ev.reference_ratio || 0) * 100)}%`, ev.reference_score, true, 'Share of pixels differing from the empty-lot baseline (illumination-normalised)')
      : evidenceCell('Ref', '—', 0, false, 'No empty-lot baseline: reference difference unavailable');
    const fg = hasFg
      ? evidenceCell('MOG2', `${Math.round(Number(ev.foreground_ratio || 0) * 100)}%`, ev.foreground_score, true, 'MOG2 foreground ratio (shadow pixels ignored) — applied as a boost only')
      : evidenceCell('MOG2', '—', 0, false, 'MOG2 is only available in video mode');
    const noteText = bay.reason || (bay.notes && bay.notes[0]) || '';
    let foot;
    if (bay.reason) foot = `<div class="bay-foot reason">${esc(bay.reason)}</div>`;
    else if (noteText) foot = `<div class="bay-foot">${esc(noteText)}</div>`;
    else {
      const fallback = st === 'occupied' ? 'Evidence is above the occupied threshold'
        : st === 'free' ? 'Evidence is below the free threshold'
        : 'Evidence is between thresholds or conflicting';
      foot = `<div class="bay-foot">${fallback}</div>`;
    }
    const rawLabel = bay.raw_state && bay.raw_state !== st ? ` · raw ${bay.raw_state}` : '';
    const sinceTitle = bay.since ? `Held in this state for ${bay.frames_in_state} frame(s), since ${PS.fmtClock(bay.since)}` : '';
    const nameHtml = bay.name && bay.name !== bay.id ? `<span class="bay-name">${esc(bay.name)}</span>` : '';
    return `<div class="bay-card state-${st}" title="${esc((bay.notes || []).join(' · '))}">
      <div class="bay-top"><span class="bay-id">${esc(bay.id)}${nameHtml}</span><span class="state-chip"><i></i>${esc(STATE_LABEL[st] || st)}</span></div>
      <div class="bay-conf"><div class="bar" style="--tone: var(--${st === 'occupied' ? 'occupied' : st === 'free' ? 'free' : 'uncertain'})"><span style="width:${confPct}%"></span></div><span class="pct" title="Confidence">${confPct}%</span></div>
      <div class="evidence">${edge}${ref}${fg}</div>
      ${foot}
      <div class="bay-meta"><span>score ${Number(bay.score || 0).toFixed(2)}${rawLabel}</span><span title="${esc(sinceTitle)}">held ${Number(bay.frames_in_state) || 1}f</span></div>
    </div>`;
  }

  function resetBays() {
    state.lastBaysSig = '';
    $('bay-grid').innerHTML = '<div class="empty-note">No bay results yet.</div>';
    $('bay-summary').textContent = '';
  }

  function renderBays(rt) {
    const bays = rt.bays || [];
    const sig = `${rt.frame_index}|${JSON.stringify(bays.map((b) => [b.id, b.name, b.state, b.confidence, b.score, b.frames_in_state, b.reason, (b.notes || []).join('|')]))}`;
    if (sig === state.lastBaysSig) return;
    state.lastBaysSig = sig;
    const grid = $('bay-grid');
    $('bay-summary').textContent = bays.length ? `${bays.length} enabled bay${bays.length === 1 ? '' : 's'}` : '';
    if (!bays.length) {
      grid.innerHTML = '<div class="empty-note">No enabled bays for this camera. Open Calibrate to draw bay polygons, then save.</div>';
      return;
    }
    grid.innerHTML = bays.map(bayCardHtml).join('');
  }

  // -------------------------------------------------------------------- stats
  function resetStats() {
    ['stat-frame', 'stat-src-time', 'stat-processing', 'stat-fps', 'stat-mode', 'stat-baseline'].forEach((id) => {
      const el = $(id);
      if (el) { el.textContent = '—'; el.className = 'v'; el.removeAttribute('title'); }
    });
  }

  function renderStats(rt) {
    const p = rt.processing || {};
    const s = rt.source || {};
    const staticMode = isStaticRuntime(rt);
    $('stat-frame').textContent = `#${rt.frame_index ?? 0}`;
    const dur = Number(s.duration_seconds) || 0;
    $('stat-src-time').textContent = staticMode ? 'still frame' : `${fmtSec(rt.source_time_seconds)} / ${fmtSec(dur)}`;
    const procEl = $('stat-processing');
    procEl.textContent = p.processing_ms ? `${Number(p.processing_ms).toFixed(1)} ms` : '—';
    const fpsEl = $('stat-fps');
    fpsEl.textContent = p.fps ? `${Number(p.fps).toFixed(1)} fps` : '—';
    fpsEl.title = p.fps ? 'Measured processing throughput' : '';
    const modeEl = $('stat-mode');
    const warm = Number(p.warmup_remaining) || 0;
    modeEl.textContent = (p.mode === 'image' ? 'Still · single frame' : (p.smoothing_active ? 'Video · smoothed' : 'Video · raw')) + (warm > 0 ? ` · warmup ${warm}` : '');
    modeEl.className = `v${warm > 0 ? ' warn' : ''}`;
    const baseEl = $('stat-baseline');
    const b = rt.baseline || {};
    if (p.baseline_used) {
      baseEl.textContent = 'Loaded';
      baseEl.className = 'v good';
      baseEl.title = `Empty-lot baseline: ${b.path || ''}`;
    } else if (b.configured) {
      baseEl.textContent = 'Unavailable';
      baseEl.className = 'v warn';
      baseEl.title = 'The baseline file could not be loaded; falling back to edge/MOG2 evidence.';
    } else {
      baseEl.textContent = 'None';
      baseEl.className = 'v warn';
      baseEl.title = 'No empty-lot baseline: evidence is weaker and confidence is capped.';
    }
  }

  // ----------------------------------------------------------------- transport
  function renderTransport(rt) {
    const play = $('btn-play');
    const restart = $('btn-restart');
    const step = $('btn-step');
    const seek = $('seek');
    const label = $('seek-label');
    const note = $('transport-note');
    const wrap = $('transport');
    if (!rt || !rt.camera) {
      play.disabled = true; restart.disabled = true; step.disabled = true; seek.disabled = true;
      label.textContent = '0.0 / 0.0 s';
      note.textContent = '';
      wrap.classList.remove('disabled');
      return;
    }
    const staticMode = isStaticRuntime(rt);
    const busy = ['starting', 'error', 'unconfigured'].includes(rt.status);
    const alive = rt.runtime_alive !== false && !busy;
    const paused = rt.paused === true;
    const duration = Number(rt.source?.duration_seconds) || 0;
    const running = rt.status === 'running';

    play.disabled = staticMode || !alive || rt.ended === true;
    restart.disabled = !alive;
    step.disabled = staticMode || !alive || !paused;
    seek.disabled = staticMode || !alive || duration <= 0;
    setPlayIcon(paused || rt.ended === true);
    play.title = rt.ended ? 'Video ended — press Restart' : paused ? 'Resume playback' : 'Pause playback';
    play.setAttribute('aria-label', play.title);
    wrap.classList.toggle('disabled', staticMode || busy);

    if (staticMode) {
      label.textContent = 'single frame';
      note.textContent = 'Still-image mode: no temporal smoothing';
      return;
    }
    const max = Math.max(0.01, duration);
    seek.max = String(max);
    if (!state.seeking) {
      const t = clamp(Number(rt.source_time_seconds) || 0, 0, max);
      seek.value = String(t);
      label.textContent = `${t.toFixed(1)} / ${duration.toFixed(1)} s`;
    }
    updateSeekFill();
    if (rt.ended) note.textContent = 'Video ended — press Restart';
    else if (paused) note.textContent = 'Paused — Step advances one frame';
    else if (running) note.textContent = '';
    else note.textContent = '';
  }

  // --------------------------------------------------------------------- stage
  function formatSourceName(path) {
    const text = String(path || '');
    const parts = text.split(/[\\/]/);
    return parts[parts.length - 1] || text;
  }

  function renderLive(rt) {
    if (!rt) return;
    renderHeader(rt);
    const cam = rt.camera;
    const snapshotBtn = $('btn-snapshot');

    if (!cam || rt.status === 'unconfigured') {
      $('live-camera-name').textContent = 'No camera configured';
      $('live-camera-meta').innerHTML = '';
      clearFrameSafe();
      $('frame-chip').classList.add('hidden');
      PS.setPlaceholder({
        kind: 'unconfigured',
        icon: 'camera',
        title: 'No cameras are configured yet',
        text: 'Choose a real parking-lot image from the public PKLot dataset to create your first camera and start calibration.',
        hint: 'Open the Dataset tab to browse public images. Only your selected image is cached locally.',
        actions: [
          { label: 'Browse public images', action: 'goto-dataset', primary: true },
          { label: 'Open Help', action: 'goto-help' },
        ],
      });
      resetSummary();
      resetBays();
      resetStats();
      renderAlerts(rt.alerts || []);
      renderTransport(null);
      snapshotBtn.disabled = true;
      return;
    }

    $('live-camera-name').textContent = cam.name;
    const metaBits = [];
    if (cam.location) metaBits.push(esc(cam.location));
    metaBits.push(cam.source_type === 'image' ? 'Still image' : 'Video source');
    metaBits.push(`<span class="mono" title="${esc(cam.source_path)}">${esc(formatSourceName(cam.source_path))}</span>`);
    metaBits.push(`${Number(cam.enabled_bays) || 0} of ${Number(cam.total_bays) || 0} bays enabled`);
    $('live-camera-meta').innerHTML = metaBits.map((m) => `<span>${m}</span>`).join('');

    const hasFrame = Boolean(state.frame.url && state.frame.cam === state.activeCamera);
    const chip = $('frame-chip');
    const chipText = $('frame-chip-text');
    const staticMode = isStaticRuntime(rt);
    const alive = rt.runtime_alive !== false && !['starting', 'error', 'unconfigured'].includes(rt.status);

    if (rt.status === 'error') {
      chip.classList.add('hidden');
      PS.setPlaceholder({
        kind: 'error',
        icon: 'alert',
        title: 'This camera could not be opened',
        text: rt.error || 'The camera runtime reported an error.',
        hint: rt.error_hint || 'Check source.path and the file format, then press Retry.',
        actions: [
          { label: 'Retry (reload config)', action: 'reload', primary: true },
          { label: 'Calibrate', action: 'goto-calibrate' },
          { label: 'Open Help', action: 'goto-help' },
        ],
      });
    } else if (!hasFrame) {
      chip.classList.add('hidden');
      if (rt.status === 'starting') {
        state.placeholderKind = 'waiting-frame';
        PS.setPlaceholder({
          kind: 'waiting-frame',
          icon: 'camera',
          title: 'Starting camera…',
          text: `Opening ${cam.source_path} and processing the first frames.`,
          hint: staticMode ? 'Public still images are evaluated once on load.' : '',
        });
      } else {
        state.placeholderKind = 'waiting-frame';
        PS.setPlaceholder({
          kind: 'waiting-frame',
          icon: 'camera',
          title: 'Loading annotated frame…',
          text: 'The camera is running and the next frame is on its way.',
          hint: '',
        });
      }
    } else {
      PS.hidePlaceholder();
      chip.classList.remove('hidden');
      if (rt.ended) {
        chip.className = 'stage-chip paused';
        chipText.textContent = 'ENDED';
      } else if (staticMode || rt.status === 'ready') {
        chip.className = 'stage-chip static';
        chipText.textContent = 'STILL IMAGE · single-frame estimate';
      } else if (rt.paused) {
        chip.className = 'stage-chip paused';
        chipText.textContent = `PAUSED · frame ${rt.frame_index ?? 0}`;
      } else {
        const fps = Number(rt.processing?.fps) || 0;
        chip.className = 'stage-chip';
        chipText.textContent = `LIVE${fps ? ` · ${fps.toFixed(1)} fps` : ''}`;
      }
    }

    snapshotBtn.disabled = !(alive && hasFrame);
    renderTransport(rt);
    renderSummary(rt);
    renderAlerts(rt.alerts || []);
    renderStats(rt);
    renderBays(rt);
  }

  function clearFrameSafe() {
    if (state.frame.url) { PS.clearFrame(); }
  }

  function renderOffline(message) {
    renderHeader(null);
    $('frame-chip').classList.add('hidden');
    PS.setPlaceholder({
      kind: 'error',
      icon: 'alert',
      title: 'Cannot reach the ParkSense server',
      text: message || 'The dashboard lost its connection to the local API.',
      hint: 'Make sure `python -m parksense serve` is still running in your terminal, then reload this page.',
      actions: [{ label: 'Reload page', action: 'reload-page', primary: true }],
    });
    renderTransport(null);
    const snapshotBtn = $('btn-snapshot');
    if (snapshotBtn) snapshotBtn.disabled = true;
  }

  // ------------------------------------------------------------------ actions
  async function control(action, extra = {}) {
    try {
      await api('/api/control', { method: 'POST', body: { action, ...extra } });
      return true;
    } catch (err) {
      toast(err.message, 'error', 5500);
      return false;
    }
  }

  async function togglePlay() {
    const rt = state.runtime;
    if (!rt || !rt.camera || isStaticRuntime(rt)) return;
    if (rt.ended) await control('restart');
    else if (rt.paused) await control('resume');
    else await control('pause');
    PS.pollState();
  }

  async function stepFrame() {
    const rt = state.runtime;
    if (!rt || !rt.camera || isStaticRuntime(rt)) return;
    if (rt.ended) { toast('The video has ended — press Restart first.', 'info'); return; }
    if (!rt.paused) await control('pause');
    await control('step');
    PS.pollState();
  }

  async function seekBy(delta) {
    const rt = state.runtime;
    if (!rt || !rt.camera || isStaticRuntime(rt)) return;
    const duration = Number(rt.source?.duration_seconds) || 0;
    if (duration <= 0) return;
    const target = clamp((Number(rt.source_time_seconds) || 0) + delta, 0, Math.max(0, duration - 0.05));
    await control('seek', { seconds: Math.round(target * 100) / 100 });
    PS.pollState();
  }

  async function takeSnapshot() {
    const btn = $('btn-snapshot');
    if (btn) btn.disabled = true;
    try {
      const res = await api('/api/snapshot', { method: 'POST' });
      toast(`Snapshot saved: data/snapshots/${res.filename} (${Math.round(res.bytes / 1024)} KB)`, 'success', 5200);
    } catch (err) {
      toast(`Snapshot failed: ${err.message}`, 'error', 6000);
    } finally {
      if (btn && state.runtime) btn.disabled = false;
    }
  }

  function initLive() {
    $('btn-snapshot').addEventListener('click', takeSnapshot);
    $('btn-play').addEventListener('click', togglePlay);
    $('btn-step').addEventListener('click', stepFrame);
    $('btn-restart').addEventListener('click', async () => {
      const rt = state.runtime;
      if (!rt || !rt.camera) return;
      const ok = await control('restart');
      if (ok) PS.pollState();
    });
    const seek = $('seek');
    seek.addEventListener('input', () => {
      state.seeking = true;
      const max = Number(seek.max) || 0;
      $('seek-label').textContent = `${Number(seek.value).toFixed(1)} / ${max.toFixed(1)} s`;
      updateSeekFill();
    });
    seek.addEventListener('change', async () => {
      const seconds = Number(seek.value) || 0;
      await control('seek', { seconds: Math.round(seconds * 100) / 100 });
      setTimeout(() => { state.seeking = false; PS.pollState(); }, 450);
    });
    $('btn-refresh-events').addEventListener('click', () => { state.eventsSig = ''; PS.refreshEvents(); });

    window.addEventListener('keydown', (event) => {
      if (state.tab !== 'live') return;
      const target = event.target;
      const tag = target && target.tagName ? target.tagName.toLowerCase() : '';
      if (['input', 'textarea', 'select', 'button'].includes(tag) || (target && target.isContentEditable)) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const key = event.key;
      if (key === ' ' || key === 'Spacebar') { event.preventDefault(); togglePlay(); }
      else if (key === 'r' || key === 'R') { event.preventDefault(); $('btn-restart').click(); }
      else if (key === 'ArrowRight' && event.shiftKey) { event.preventDefault(); seekBy(1); }
      else if (key === 'ArrowRight' || key === '.') { event.preventDefault(); stepFrame(); }
      else if (key === 'ArrowLeft' || key === ',') { event.preventDefault(); seekBy(-1); }
    });
  }

  PS.renderLive = renderLive;
  PS.renderOffline = renderOffline;
  PS.initLive = initLive;
})();
