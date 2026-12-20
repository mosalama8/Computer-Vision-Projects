/* ParkSense dashboard — Trends tab: SQLite history chart, stats, transition log, CSV links. */
(() => {
  'use strict';
  const PS = window.PS;
  const { $, esc, api, toast, state, clamp, enc, fmtDateTime, fmtTick } = PS;

  const NS = 'http://www.w3.org/2000/svg';
  const CH = { W: 800, H: 260, L: 46, R: 18, T: 18, B: 32 };
  const RANGE_LABEL = { 1: 'last hour', 6: 'last 6 hours', 24: 'last 24 hours', 168: 'last 7 days', 720: 'last 30 days' };

  let tooltipIndex = -1;

  function cameraLabel() {
    const cam = state.cameras.find((c) => c.id === state.activeCamera);
    if (cam) return cam.name;
    return state.activeCamera || 'no camera';
  }

  function fmtHours(hours) {
    return RANGE_LABEL[hours] || `last ${hours} h`;
  }

  function updateExportLinks() {
    const cam = state.activeCamera;
    const q = cam ? `?camera_id=${enc(cam)}` : '';
    const samples = $('btn-export-samples');
    const events = $('btn-export-events');
    if (samples) {
      samples.href = `/api/export/samples.csv${q}`;
      samples.classList.toggle('disabled', !cam);
      samples.title = cam ? `Download ${state.trends.sampleCount || 'all'} stored occupancy samples as CSV` : 'No camera selected';
    }
    if (events) {
      events.href = `/api/export/events.csv${q}`;
      events.classList.toggle('disabled', !cam);
      events.title = cam ? 'Download state-transition events as CSV' : 'No camera selected';
    }
  }

  function updateIntervalNote() {
    const el = $('trend-interval-note');
    if (!el) return;
    const cam = state.config && state.config.camera;
    const interval = cam && cam.logging ? Number(cam.logging.sample_interval_seconds) : null;
    const enabled = cam && cam.logging ? cam.logging.enabled !== false : true;
    el.textContent = !enabled ? 'logging is disabled for this camera' : interval ? `${interval} s` : 'few seconds';
  }

  // ------------------------------------------------------------------- stats
  function clearStats() {
    $('trend-latest').textContent = '—';
    $('trend-latest-at').textContent = 'no samples yet';
    $('trend-average').textContent = '—';
    $('trend-bucket-note').textContent = 'across buckets';
    $('trend-peak').textContent = '—';
    $('trend-peak-at').textContent = '—';
    $('trend-samples').textContent = '0';
    $('trend-points').textContent = '0 buckets in range';
    $('trend-events-count').textContent = '0';
    $('trend-event-count').textContent = '';
    $('trend-chart-note').textContent = '';
  }

  function renderStats() {
    const data = state.trends.data;
    const points = (data && data.points) || [];
    const bucket = (data && data.bucket_minutes) || 60;
    const totalSamples = data ? Number(data.sample_count) || 0 : 0;
    if (!points.length) {
      $('trend-latest').textContent = '—';
      $('trend-latest-at').textContent = totalSamples
        ? `${totalSamples} sample(s) stored, none in this range`
        : 'no samples recorded yet for this camera';
      $('trend-average').textContent = '—';
      $('trend-bucket-note').textContent = `bucket = ${bucket} min`;
      $('trend-peak').textContent = '—';
      $('trend-peak-at').textContent = '—';
      $('trend-samples').textContent = String(totalSamples);
      $('trend-points').textContent = `0 buckets in ${fmtHours(state.trends.hours)}`;
      return;
    }
    const last = points[points.length - 1];
    $('trend-latest').textContent = `${Number(last.occupancy_pct).toFixed(1)}%`;
    $('trend-latest-at').textContent = `${fmtDateTime(last.timestamp)} · ${last.samples} sample${last.samples === 1 ? '' : 's'}`;

    let weighted = 0;
    let weight = 0;
    let peak = points[0];
    points.forEach((p) => {
      const s = Number(p.samples) || 1;
      weighted += Number(p.occupancy_pct) * s;
      weight += s;
      if (Number(p.occupancy_pct) > Number(peak.occupancy_pct)) peak = p;
    });
    $('trend-average').textContent = `${(weighted / weight).toFixed(1)}%`;
    $('trend-bucket-note').textContent = `sample-weighted · bucket = ${bucket} min`;
    $('trend-peak').textContent = `${Number(peak.occupancy_pct).toFixed(1)}%`;
    $('trend-peak-at').textContent = fmtDateTime(peak.timestamp);
    $('trend-samples').textContent = String(totalSamples);
    $('trend-points').textContent = `${points.length} bucket${points.length === 1 ? '' : 's'} in ${fmtHours(state.trends.hours)}`;
    $('trend-chart-note').textContent = `${bucket} min buckets · ${points.length} plotted · times in local timezone`;
  }

  // ------------------------------------------------------------------- chart
  function svgEl(name, attrs = {}) {
    const el = document.createElementNS(NS, name);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
    return el;
  }

  function niceXDomain(points, hours) {
    const now = Date.now();
    const span = hours * 3600 * 1000;
    let start = now - span;
    let end = now;
    if (points.length) {
      const first = new Date(points[0].timestamp).getTime();
      const last = new Date(points[points.length - 1].timestamp).getTime();
      if (Number.isFinite(first) && first < start) start = first;
      if (Number.isFinite(last) && last > end) end = last + 1000;
    }
    if (end - start < 1000) end = start + 1000;
    return { start, end };
  }

  function renderChart() {
    const box = $('trend-chart');
    const tooltip = $('trend-tooltip');
    if (!box) return;
    box.innerHTML = '';
    if (tooltip) tooltip.classList.add('hidden');
    tooltipIndex = -1;
    const data = state.trends.data;
    const points = ((data && data.points) || []).map((p) => ({
      t: new Date(p.timestamp).getTime(),
      pct: clamp(Number(p.occupancy_pct) || 0, 0, 100),
      samples: Number(p.samples) || 0,
      raw: p,
    })).filter((p) => Number.isFinite(p.t));
    state.trends.chartPoints = [];

    if (!points.length) {
      box.innerHTML = `<div class="chart-empty">${state.activeCamera
        ? `No occupancy samples in the ${esc(fmtHours(state.trends.hours))}.<br>Leave the camera running on Live — one sample is stored every logging interval.`
        : 'No camera is active — switch to one on the Live tab to record samples.'}</div>`;
      return;
    }

    const { W, H, L, R, T, B } = CH;
    const plotW = W - L - R;
    const plotH = H - T - B;
    const { start, end } = niceXDomain(points, state.trends.hours);
    const x = (t) => L + ((t - start) / (end - start)) * plotW;
    const y = (pct) => T + (1 - pct / 100) * plotH;
    const clampedX = (t) => clamp(x(t), L, L + plotW);

    const svg = svgEl('svg', {
      viewBox: `0 0 ${W} ${H}`,
      role: 'img',
      'aria-label': `Occupancy percentage over the ${fmtHours(state.trends.hours)}: ${points.length} buckets`,
      preserveAspectRatio: 'none',
    });
    svg.style.height = 'auto';
    svg.style.maxHeight = '330px';

    const defs = svgEl('defs');
    const grad = svgEl('linearGradient', { id: 'trend-area-grad', x1: 0, y1: 0, x2: 0, y2: 1 });
    grad.append(svgEl('stop', { offset: '0%', 'stop-color': '#38bdf8', 'stop-opacity': 0.34 }));
    grad.append(svgEl('stop', { offset: '100%', 'stop-color': '#38bdf8', 'stop-opacity': 0 }));
    defs.append(grad);
    svg.append(defs);

    // Horizontal grid + Y labels
    [0, 25, 50, 75, 100].forEach((tick) => {
      const yy = y(tick);
      const line = svgEl('line', {
        x1: L, x2: W - R, y1: yy, y2: yy,
        stroke: tick === 0 ? 'rgba(148,163,184,0.35)' : 'rgba(42,61,84,0.6)',
        'stroke-width': 1,
        'stroke-dasharray': tick === 0 ? '' : '3 4',
      });
      svg.append(line);
      const label = svgEl('text', {
        x: L - 8, y: yy + 3.5, 'text-anchor': 'end',
        fill: '#63758c', 'font-size': 10.5, 'font-family': 'Inter, "Segoe UI", system-ui, sans-serif',
      });
      label.textContent = `${tick}%`;
      svg.append(label);
    });

    // X ticks
    const tickCount = 6;
    const tickFormat = state.trends.hours <= 24 ? 'time' : state.trends.hours <= 168 ? 'daytime' : 'date';
    for (let i = 0; i < tickCount; i++) {
      const t = start + ((end - start) * i) / (tickCount - 1);
      const d = new Date(t);
      let text;
      if (tickFormat === 'time') text = fmtTick(d, 24);
      else if (tickFormat === 'daytime') text = d.toLocaleString([], { weekday: 'short', hour: '2-digit', hour12: false });
      else text = d.toLocaleDateString([], { month: 'short', day: 'numeric' });
      const anchor = i === 0 ? 'start' : i === tickCount - 1 ? 'end' : 'middle';
      const label = svgEl('text', {
        x: clamp(x(t), L, W - R), y: H - 9, 'text-anchor': anchor,
        fill: '#63758c', 'font-size': 10.5, 'font-family': 'Inter, "Segoe UI", system-ui, sans-serif',
      });
      label.textContent = text;
      svg.append(label);
    }

    const px = points.map((p) => clampedX(p.t));
    const py = points.map((p) => y(p.pct));

    // Area fill
    if (points.length > 1) {
      const areaD = [`M ${px[0].toFixed(2)} ${y(0).toFixed(2)}`]
        .concat(px.map((cx, i) => `L ${cx.toFixed(2)} ${py[i].toFixed(2)}`))
        .concat([`L ${px[px.length - 1].toFixed(2)} ${y(0).toFixed(2)}`, 'Z'])
        .join(' ');
      svg.append(svgEl('path', { d: areaD, fill: 'url(#trend-area-grad)', stroke: 'none' }));

      const lineD = px.map((cx, i) => `${i ? 'L' : 'M'} ${cx.toFixed(2)} ${py[i].toFixed(2)}`).join(' ');
      svg.append(svgEl('path', {
        d: lineD, fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.2,
        'stroke-linejoin': 'round', 'stroke-linecap': 'round',
        'vector-effect': 'non-scaling-stroke',
      }));
    }

    // Dots (only when not too dense)
    if (points.length <= 60) {
      points.forEach((p, i) => {
        svg.append(svgEl('circle', {
          cx: px[i].toFixed(2), cy: py[i].toFixed(2), r: 3.1,
          fill: '#0b1119', stroke: '#7dd3fc', 'stroke-width': 1.8,
          'vector-effect': 'non-scaling-stroke',
        }));
      });
    } else {
      // Show the final point so the latest value stays visible.
      svg.append(svgEl('circle', {
        cx: px[px.length - 1].toFixed(2), cy: py[py.length - 1].toFixed(2), r: 3.4,
        fill: '#0b1119', stroke: '#7dd3fc', 'stroke-width': 1.8,
        'vector-effect': 'non-scaling-stroke',
      }));
    }

    // Hover layer
    const cross = svgEl('line', {
      x1: 0, x2: 0, y1: T, y2: T + plotH,
      stroke: 'rgba(125,211,252,0.55)', 'stroke-width': 1, 'stroke-dasharray': '3 3',
      visibility: 'hidden', 'vector-effect': 'non-scaling-stroke',
    });
    const focus = svgEl('circle', {
      cx: 0, cy: 0, r: 5.2, fill: '#7dd3fc', stroke: '#0b1119', 'stroke-width': 2,
      visibility: 'hidden', 'vector-effect': 'non-scaling-stroke',
    });
    svg.append(cross, focus);

    const overlay = svgEl('rect', {
      x: L, y: T, width: plotW, height: plotH, fill: 'transparent', style: 'cursor: crosshair',
    });
    svg.append(overlay);

    state.trends.chartPoints = points.map((p, i) => ({ xCss: px[i], yCss: py[i], p }));

    function hideHover() {
      tooltipIndex = -1;
      cross.setAttribute('visibility', 'hidden');
      focus.setAttribute('visibility', 'hidden');
      if (tooltip) tooltip.classList.add('hidden');
    }

    function showAt(index) {
      if (index < 0 || index >= points.length) { hideHover(); return; }
      tooltipIndex = index;
      const p = points[index];
      const cx = px[index];
      const cy = py[index];
      cross.setAttribute('x1', cx.toFixed(2));
      cross.setAttribute('x2', cx.toFixed(2));
      cross.setAttribute('visibility', 'visible');
      focus.setAttribute('cx', cx.toFixed(2));
      focus.setAttribute('cy', cy.toFixed(2));
      focus.setAttribute('visibility', 'visible');
      if (!tooltip) return;
      tooltip.innerHTML = `<div class="tt-time">${esc(fmtDateTime(p.raw.timestamp))}</div>
        <div class="tt-val">${p.pct.toFixed(1)}% occupied</div>
        <div class="tt-s">${p.samples} sample${p.samples === 1 ? '' : 's'} in this bucket</div>`;
      tooltip.classList.remove('hidden');
      const wrapRect = $('trend-chart-wrap').getBoundingClientRect();
      const svgRect = svg.getBoundingClientRect();
      const leftPx = svgRect.left - wrapRect.left + (cx / W) * svgRect.width;
      const topPx = svgRect.top - wrapRect.top + (cy / H) * svgRect.height;
      const ttW = tooltip.offsetWidth || 170;
      const ttH = tooltip.offsetHeight || 56;
      let left = leftPx + 14;
      if (left + ttW > wrapRect.width - 4) left = leftPx - ttW - 14;
      left = clamp(left, 4, Math.max(4, wrapRect.width - ttW - 4));
      let top = topPx - ttH - 12;
      if (top < -4) top = topPx + 14;
      top = clamp(top, -10, Math.max(-10, svgRect.height - ttH + 8));
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    }

    function nearestIndex(clientX) {
      const svgRect = svg.getBoundingClientRect();
      const localX = ((clientX - svgRect.left) / (svgRect.width || 1)) * W;
      let best = 0;
      let bestDist = Infinity;
      for (let i = 0; i < px.length; i++) {
        const d = Math.abs(px[i] - localX);
        if (d < bestDist) { bestDist = d; best = i; }
      }
      return best;
    }

    overlay.addEventListener('pointermove', (event) => {
      const svgRect = svg.getBoundingClientRect();
      const localX = ((event.clientX - svgRect.left) / (svgRect.width || 1)) * W;
      if (localX < L - 8 || localX > W - R + 8) { hideHover(); return; }
      showAt(nearestIndex(event.clientX));
    });
    overlay.addEventListener('pointerdown', (event) => showAt(nearestIndex(event.clientX)));
    overlay.addEventListener('pointerleave', hideHover);

    box.append(svg);
    // Recompute pixel positions once the SVG is laid out (CSS scales it responsively).
    requestAnimationFrame(() => {
      if (tooltipIndex >= 0 && state.tab === 'trends') showAt(tooltipIndex);
    });
  }

  // ------------------------------------------------------------------ events
  function renderEventsTable() {
    const body = $('trend-events-body');
    if (!body) return;
    const events = state.trends.events || [];
    const total = Number(state.trends.eventTotal) || events.length;
    $('trend-events-count').textContent = String(total);
    $('trend-event-count').textContent = events.length
      ? `latest ${events.length} of ${total}`
      : `${total} total`;
    if (!events.length) {
      body.innerHTML = '<tr><td colspan="5" class="empty-note">No transitions recorded yet. A bay logs an event whenever its reported state changes (for example free → occupied).</td></tr>';
      return;
    }
    const labels = PS.STATE_LABEL;
    body.innerHTML = events.map((ev) => `<tr>
      <td class="mono" title="${esc(ev.ts)}">${esc(fmtDateTime(ev.ts))}</td>
      <td><strong>${esc(ev.bay_id)}</strong></td>
      <td><span class="st ${esc(ev.from_state)}">${esc(labels[ev.from_state] || ev.from_state)}</span> <span class="faint">→</span> <span class="st ${esc(ev.to_state)}">${esc(labels[ev.to_state] || ev.to_state)}</span></td>
      <td class="mono">${esc(labels[ev.to_state] || ev.to_state)}</td>
      <td class="mono">${Math.round((Number(ev.confidence) || 0) * 100)}%</td>
    </tr>`).join('');
  }

  // ------------------------------------------------------------------- load
  async function refreshTrends(options = {}) {
    const cam = state.activeCamera;
    const hours = state.trends.hours;
    updateExportLinks();
    updateIntervalNote();
    const meta = $('trend-meta');
    if (meta) {
      meta.textContent = cam
        ? `${cameraLabel()} · ${fmtHours(hours)} · local SQLite history (times shown in your timezone)`
        : 'No camera active — choose a camera on the Live tab';
    }
    if (!cam) {
      state.trends.data = null;
      state.trends.events = [];
      state.trends.eventTotal = 0;
      clearStats();
      renderChart();
      renderEventsTable();
      return;
    }
    if (state.trends.busy) { state.trends.pending = true; return; }
    state.trends.busy = true;
    const btn = $('btn-refresh-trends');
    if (btn && options.user) btn.classList.add('spinning');
    try {
      const [trends, events] = await Promise.all([
        api(`/api/trends?camera_id=${enc(cam)}&hours=${enc(hours)}`),
        api(`/api/events?camera_id=${enc(cam)}&limit=40`),
      ]);
      if (cam !== state.activeCamera || hours !== state.trends.hours) return;
      state.trends.data = trends;
      state.trends.sampleCount = Number(trends.sample_count) || 0;
      state.trends.events = events.events || [];
      state.trends.eventTotal = Number(events.total) || 0;
      state.trends.loaded = true;
      renderStats();
      renderChart();
      renderEventsTable();
      updateExportLinks();
    } catch (err) {
      if (options.user) toast(`Could not load trends: ${err.message}`, 'error', 6500);
      if (!state.trends.data) {
        clearStats();
        const box = $('trend-chart');
        if (box) box.innerHTML = `<div class="chart-empty">Could not load trends: ${esc(err.message)}</div>`;
      }
    } finally {
      state.trends.busy = false;
      if (btn) btn.classList.remove('spinning');
      if (state.trends.pending) {
        state.trends.pending = false;
        if (state.tab === 'trends') refreshTrends();
      }
    }
  }

  function onEnterTrends() {
    updateExportLinks();
    updateIntervalNote();
    // Render whatever was loaded previously right away, then refresh in the background.
    if (state.trends.data && state.trends.data.camera_id === state.activeCamera) {
      renderStats();
      renderChart();
    }
    renderEventsTable();
    refreshTrends();
  }

  function initTrends() {
    document.querySelectorAll('.range-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const hours = Number(btn.dataset.hours) || 24;
        state.trends.hours = hours;
        state.trends.data = null;
        document.querySelectorAll('.range-btn').forEach((b) => b.classList.toggle('active', b === btn));
        refreshTrends({ user: true });
      });
    });
    $('btn-refresh-trends').addEventListener('click', () => refreshTrends({ user: true }));
    window.addEventListener('resize', () => {
      if (state.tab !== 'trends') return;
      const tip = $('trend-tooltip');
      if (tip) tip.classList.add('hidden');
      tooltipIndex = -1;
    });
  }

  PS.onEnterTrends = onEnterTrends;
  PS.refreshTrends = refreshTrends;
  PS.initTrends = initTrends;
})();
