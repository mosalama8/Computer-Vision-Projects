/* ParkSense dashboard — Calibrate canvas editor: bay polygons, grid helper, save. */
(() => {
  'use strict';
  const PS = window.PS;
  const { $, esc, toast, api, state, ed, clamp, round2, deepCopy, TOOL_HINTS } = PS;

  let resizeRaf = 0;

  // ------------------------------------------------------------------ geometry
  function polygonArea(poly) {
    if (!poly || poly.length < 3) return 0;
    let total = 0;
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i];
      const b = poly[(i + 1) % poly.length];
      total += a[0] * b[1] - b[0] * a[1];
    }
    return Math.abs(total) / 2;
  }
  function pointInPolygon(x, y, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }
  function centroid(poly) {
    let x = 0, y = 0;
    poly.forEach((p) => { x += p[0]; y += p[1]; });
    return [x / poly.length, y / poly.length];
  }
  function imageDims() {
    if (ed.image) return { w: ed.image.naturalWidth, h: ed.image.naturalHeight };
    const size = state.config && state.config.image_size;
    if (size && size.length === 2 && size[0] > 0 && size[1] > 0) return { w: Number(size[0]), h: Number(size[1]) };
    return { w: 960, h: 540 };
  }
  function rowLetter(index) {
    let n = index;
    let out = '';
    do { out = String.fromCharCode(65 + (n % 26)) + out; n = Math.floor(n / 26) - 1; } while (n >= 0);
    return out;
  }
  function nextBayId(rowIndex, colIndex) {
    const used = new Set(ed.bays.map((b) => String(b.id).toLowerCase()));
    for (let r = rowIndex; r < rowIndex + 40; r++) {
      const base = `${rowLetter(r)}${colIndex + 1}`;
      if (!used.has(base.toLowerCase())) return base;
      for (let k = 2; k < 100; k++) {
        const cand = `${base}_${k}`;
        if (!used.has(cand.toLowerCase())) return cand;
      }
    }
    return `BAY${ed.bays.length + 1}`;
  }
  function firstFreeBayId() {
    const used = new Set(ed.bays.map((b) => String(b.id).toLowerCase()));
    for (let r = 0; r < 12; r++) {
      for (let c = 0; c < 30; c++) {
        const id = `${rowLetter(r)}${c + 1}`;
        if (!used.has(id.toLowerCase())) return id;
      }
    }
    return `BAY${ed.bays.length + 1}`;
  }
  function selectedBay() {
    return ed.bays.find((b) => b.id === ed.selected) || null;
  }
  function bilinear(quad, u, v) {
    const top = [quad[0][0] + (quad[1][0] - quad[0][0]) * u, quad[0][1] + (quad[1][1] - quad[0][1]) * u];
    const bottom = [quad[3][0] + (quad[2][0] - quad[3][0]) * u, quad[3][1] + (quad[2][1] - quad[3][1]) * u];
    return [top[0] + (bottom[0] - top[0]) * v, top[1] + (bottom[1] - top[1]) * v];
  }
  function gridPolygons(quad, rows, cols, gapFraction) {
    const half = gapFraction / 2;
    const polys = [];
    for (let row = 0; row < rows; row++) {
      for (let col = 0; col < cols; col++) {
        const u0 = (col + half) / cols, u1 = (col + 1 - half) / cols;
        const v0 = (row + half) / rows, v1 = (row + 1 - half) / rows;
        polys.push([bilinear(quad, u0, v0), bilinear(quad, u1, v0), bilinear(quad, u1, v1), bilinear(quad, u0, v1)]);
      }
    }
    return polys;
  }
  function gridParams() {
    const rows = clamp(Math.round(Number($('grid-rows').value) || 2), 1, 20);
    const cols = clamp(Math.round(Number($('grid-cols').value) || 6), 1, 20);
    const gap = clamp(Number($('grid-gap').value) || 0, 0, 60) / 100;
    return { rows, cols, gap };
  }

  // --------------------------------------------------------------------- state
  function markDirty() {
    if (ed.dirty) return;
    ed.dirty = true;
    $('roi-dirty').classList.remove('hidden');
    $('tab-btn-calibrate').classList.add('dirty');
  }
  function clearDirtyUi() {
    ed.dirty = false;
    $('roi-dirty').classList.add('hidden');
    $('tab-btn-calibrate').classList.remove('dirty');
  }
  function updateSelectionButtons() {
    const has = Boolean(ed.selected);
    $('btn-delete-bay').disabled = !has;
    $('btn-duplicate-bay').disabled = !has;
  }

  function loadEditorFromConfig(preserveSelection = true) {
    const cam = state.config && state.config.camera;
    const keep = ed.selected;
    ed.bays = cam ? deepCopy(cam.bays) : [];
    ed.selected = preserveSelection && ed.bays.some((b) => b.id === keep) ? keep : null;
    ed.vertex = null; ed.draft = []; ed.gridQuad = []; ed.drag = null;
    clearDirtyUi();
    refreshEditorUi();
  }

  function resetEditorFrame() {
    if (ed.imageUrl) URL.revokeObjectURL(ed.imageUrl);
    ed.image = null; ed.imageUrl = null; ed.imageCam = null; ed.frameError = null;
    ed.draft = []; ed.gridQuad = []; ed.drag = null; ed.vertex = null; ed.frameLoading = false;
    drawEditor();
  }

  function refreshEditorUi() {
    const count = ed.bays.length;
    $('bay-count-badge').textContent = `${count} bay${count === 1 ? '' : 's'}`;
    if (ed.dirty) { $('roi-dirty').classList.remove('hidden'); $('tab-btn-calibrate').classList.add('dirty'); }
    else clearDirtyUi();
    renderBayForm();
    renderBayList();
    updateSelectionButtons();
    updateGridControls();
    updateToolUi();
    drawEditor();
  }

  function renderBayList() {
    const box = $('cal-bay-list');
    if (!box) return;
    if (!ed.bays.length) {
      box.innerHTML = '<div class="empty-note">No bays yet. Use “Draw bay” or the “Grid helper” on the frame.</div>';
      return;
    }
    box.innerHTML = ed.bays.map((bay, index) => {
      const sel = bay.id === ed.selected ? ' selected' : '';
      const off = bay.enabled === false ? '<span class="ci-off">OFF</span>' : '';
      const extraName = bay.name && bay.name !== bay.id ? esc(bay.name) : '';
      return `<button type="button" class="cal-bay-item${sel}" data-bay-index="${index}" title="${esc(bay.id)} · ${Math.round(polygonArea(bay.polygon))} px²">
        <span class="ci-id">${esc(bay.id)}</span><span class="ci-name">${extraName}</span>${off}<span class="ci-area">${Math.round(polygonArea(bay.polygon))} px²</span>
      </button>`;
    }).join('');
  }

  function renderBayForm() {
    const bay = selectedBay();
    $('bay-form').classList.toggle('hidden', !bay);
    $('bay-form-empty').classList.toggle('hidden', Boolean(bay));
    if (!bay) return;
    $('bay-edit-id').value = bay.id;
    $('bay-edit-name').value = bay.name || '';
    $('bay-edit-notes').value = bay.notes || '';
    $('bay-edit-enabled').checked = bay.enabled !== false;
  }

  function selectBay(id, vertex = null) {
    if (id !== null && !ed.bays.some((b) => b.id === id)) id = null;
    if (id !== null && ed.tool !== 'select') applyTool('select');
    ed.selected = id;
    ed.vertex = id !== null ? vertex : null;
    renderBayForm();
    renderBayList();
    updateSelectionButtons();
    drawEditor();
  }

  // ------------------------------------------------------------------- toolbar
  function applyTool(tool) {
    if (!['select', 'polygon', 'grid'].includes(tool)) tool = 'select';
    if (ed.tool !== tool) { ed.draft = []; ed.gridQuad = []; }
    ed.tool = tool;
    ed.drag = null;
    ed.vertex = null;
    document.querySelectorAll('.tool').forEach((btn) => btn.classList.toggle('active', btn.dataset.tool === tool));
    const canvas = $('roi-canvas');
    canvas.classList.remove('tool-select', 'tool-polygon', 'tool-grid');
    canvas.classList.add(`tool-${tool}`);
    $('grid-builder').classList.toggle('hidden', tool !== 'grid');
    updateToolUi();
    updateGridControls();
    drawEditor();
  }
  function updateToolUi() {
    const hint = $('tool-hint');
    if (!hint) return;
    if (ed.tool === 'select') {
      hint.innerHTML = 'Select a bay to edit it. Drag vertices, drag a bay body to move it, double-click an edge to add a vertex, <kbd>Del</kbd> removes the selected vertex.';
    } else {
      hint.textContent = TOOL_HINTS[ed.tool];
    }
  }
  function updateGridControls() {
    const n = ed.gridQuad.length;
    const complete = n >= 4;
    $('btn-apply-grid').disabled = !complete;
    $('btn-clear-grid-quad').disabled = n === 0;
    $('grid-hint').textContent = complete
      ? 'Corners set — adjust rows / columns / gap, then press Generate bays.'
      : `Click 4 corners around the whole parking area: top-left → top-right → bottom-right → bottom-left (${n}/4).`;
  }

  // -------------------------------------------------------------------- canvas
  function layoutCanvas() {
    const canvas = $('roi-canvas');
    const wrap = $('canvas-wrap');
    const dims = imageDims();
    const maxW = Math.max(280, wrap.clientWidth || 960);
    const aspect = dims.w / dims.h;
    const cssW = maxW;
    const cssH = Math.round(cssW / aspect);
    const dpr = Math.min(window.devicePixelRatio || 1.5, 2);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = Math.max(1, Math.round(cssW * dpr));
    canvas.height = Math.max(1, Math.round(cssH * dpr));
    ed.cssW = cssW; ed.cssH = cssH; ed.dpr = dpr;
  }
  function layoutEditor() { layoutCanvas(); drawEditor(); }

  function roundRectPath(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }
  function tracePolygon(ctx, pts) {
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
    ctx.closePath();
  }

  function updateEditorInfo() {
    const el = $('editor-image-info');
    if (!el) return;
    const dims = imageDims();
    let text = `${dims.w}×${dims.h}px · ${ed.bays.length} bay${ed.bays.length === 1 ? '' : 's'}`;
    if (!ed.image) text += ed.frameError ? ` · frame unavailable (${ed.frameError})` : ' · frame not loaded';
    el.textContent = text;
  }
  function updateEmptyOverlay() {
    const empty = $('editor-empty');
    if (state.config) { empty.classList.add('hidden'); return; }
    empty.classList.remove('hidden');
    $('editor-empty-text').textContent = state.activeCamera
      ? 'Waiting for a camera frame…'
      : 'No camera is active. Configure a camera first.';
  }

  function drawEditor() {
    const canvas = $('roi-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    if (!ed.cssW || !ed.cssH) layoutCanvas();
    const W = ed.cssW, H = ed.cssH, dpr = ed.dpr || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#05090e';
    ctx.fillRect(0, 0, W, H);
    const dims = imageDims();
    const sx = W / dims.w, sy = H / dims.h;
    const toCss = (p) => [p[0] * sx, p[1] * sy];
    if (ed.image) {
      try { ctx.drawImage(ed.image, 0, 0, W, H); } catch (err) { /* ignore draw race */ }
    }

    // Grid preview while using the grid helper
    if (ed.tool === 'grid' && ed.gridQuad.length === 4) {
      const { rows, cols, gap } = gridParams();
      const polys = gridPolygons(ed.gridQuad, rows, cols, gap);
      ctx.save();
      ctx.lineWidth = 1.3;
      ctx.setLineDash([5, 4]);
      polys.forEach((poly) => {
        tracePolygon(ctx, poly.map(toCss));
        ctx.fillStyle = 'rgba(45, 212, 191, 0.14)'; ctx.fill();
        ctx.strokeStyle = 'rgba(94, 234, 212, 0.85)'; ctx.stroke();
      });
      ctx.restore();
    }

    // Saved bays
    ed.bays.forEach((bay) => {
      const pts = bay.polygon.map(toCss);
      const selected = bay.id === ed.selected;
      const enabled = bay.enabled !== false;
      ctx.save();
      tracePolygon(ctx, pts);
      ctx.fillStyle = enabled ? (selected ? 'rgba(56, 189, 248, 0.24)' : 'rgba(45, 212, 191, 0.14)') : 'rgba(148, 163, 184, 0.10)';
      ctx.fill();
      ctx.lineWidth = selected ? 2.6 : 1.8;
      ctx.setLineDash(enabled ? [] : [7, 5]);
      ctx.strokeStyle = selected ? '#7dd3fc' : enabled ? '#2dd4bf' : '#94a3b8';
      ctx.stroke();
      ctx.setLineDash([]);

      const c = centroid(pts);
      const label = String(bay.id);
      ctx.font = '700 12px Inter, "Segoe UI", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const textW = ctx.measureText(label).width;
      const boxW = textW + 14, boxH = 21;
      const lx = clamp(c[0] - boxW / 2, 2, W - boxW - 2);
      const ly = clamp(c[1] - boxH / 2, 2, H - boxH - 2);
      roundRectPath(ctx, lx, ly, boxW, boxH, 6);
      ctx.fillStyle = selected ? 'rgba(8, 47, 73, 0.94)' : 'rgba(7, 13, 21, 0.84)';
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = selected ? 'rgba(125, 211, 252, 0.9)' : 'rgba(148, 163, 184, 0.38)';
      ctx.stroke();
      ctx.fillStyle = selected ? '#e0f2fe' : '#d3deec';
      ctx.fillText(label, lx + boxW / 2, ly + boxH / 2 + 0.5);

      if (selected) {
        pts.forEach((p, i) => {
          const active = i === ed.vertex;
          ctx.beginPath();
          ctx.arc(p[0], p[1], active ? 6.5 : 5, 0, Math.PI * 2);
          ctx.fillStyle = active ? '#fbbf24' : '#e0f2fe';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = '#0b1119';
          ctx.stroke();
        });
      }
      ctx.restore();
    });

    // Draft polygon (Draw bay tool)
    if (ed.tool === 'polygon' && ed.draft.length) {
      const pts = ed.draft.map(toCss);
      ctx.save();
      if (pts.length >= 2) {
        ctx.beginPath();
        pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
        ctx.lineWidth = 2; ctx.strokeStyle = '#fbbf24'; ctx.setLineDash([]); ctx.stroke();
        if (pts.length >= 3) {
          ctx.beginPath(); ctx.moveTo(pts[pts.length - 1][0], pts[pts.length - 1][1]); ctx.lineTo(pts[0][0], pts[0][1]);
          ctx.setLineDash([5, 5]); ctx.strokeStyle = 'rgba(251, 191, 36, 0.65)'; ctx.lineWidth = 1.4; ctx.stroke(); ctx.setLineDash([]);
          ctx.beginPath(); ctx.arc(pts[0][0], pts[0][1], 9, 0, Math.PI * 2); ctx.strokeStyle = '#fde68a'; ctx.lineWidth = 1.5; ctx.stroke();
        }
      }
      pts.forEach((p, i) => {
        ctx.beginPath(); ctx.arc(p[0], p[1], 4.5, 0, Math.PI * 2);
        ctx.fillStyle = i === 0 && pts.length >= 3 ? '#fde68a' : '#fbbf24';
        ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = '#0b1119'; ctx.stroke();
      });
      ctx.restore();
    }

    // Grid quad corners
    if (ed.tool === 'grid' && ed.gridQuad.length) {
      const pts = ed.gridQuad.map(toCss);
      ctx.save();
      if (pts.length >= 2) {
        ctx.beginPath();
        pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
        if (pts.length === 4) ctx.closePath();
        ctx.lineWidth = 2; ctx.strokeStyle = '#fbbf24'; ctx.setLineDash(pts.length === 4 ? [6, 4] : []); ctx.stroke(); ctx.setLineDash([]);
      }
      pts.forEach((p, i) => {
        ctx.beginPath(); ctx.arc(p[0], p[1], 10, 0, Math.PI * 2);
        ctx.fillStyle = '#fbbf24'; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = '#0b1119'; ctx.stroke();
        ctx.fillStyle = '#1b1300'; ctx.font = '800 11px Inter, "Segoe UI", system-ui, sans-serif';
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(String(i + 1), p[0], p[1] + 0.5);
      });
      ctx.restore();
    }

    updateEmptyOverlay();
    updateEditorInfo();
  }

  // -------------------------------------------------------------- pointer logic
  function eventPoint(event) {
    const rect = $('roi-canvas').getBoundingClientRect();
    const dims = imageDims();
    const rw = rect.width || 1, rh = rect.height || 1;
    return {
      x: clamp(((event.clientX - rect.left) * dims.w) / rw, 0, dims.w),
      y: clamp(((event.clientY - rect.top) * dims.h) / rh, 0, dims.h),
      sx: rw / dims.w, sy: rh / dims.h,
    };
  }
  function hitVertex(bay, pt, tolCss) {
    for (let i = 0; i < bay.polygon.length; i++) {
      const dx = (bay.polygon[i][0] - pt.x) * pt.sx;
      const dy = (bay.polygon[i][1] - pt.y) * pt.sy;
      if (Math.hypot(dx, dy) <= tolCss) return i;
    }
    return null;
  }
  function hitBay(pt) {
    for (let i = ed.bays.length - 1; i >= 0; i--) {
      if (pointInPolygon(pt.x, pt.y, ed.bays[i].polygon)) return ed.bays[i];
    }
    return null;
  }
  function nearestEdge(poly, pt, tolCss) {
    let best = null;
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length];
      const vx = b[0] - a[0], vy = b[1] - a[1];
      const len2 = vx * vx + vy * vy;
      if (len2 <= 1e-9) continue;
      const t = clamp(((pt.x - a[0]) * vx + (pt.y - a[1]) * vy) / len2, 0, 1);
      const px = a[0] + vx * t, py = a[1] + vy * t;
      const dist = Math.hypot((px - pt.x) * pt.sx, (py - pt.y) * pt.sy);
      if (!best || dist < best.dist) best = { index: i, point: [px, py], dist };
    }
    return best && best.dist <= tolCss ? best : null;
  }

  function onPointerDown(event) {
    if (event.button !== 0 || !state.config) return;
    const pt = eventPoint(event);
    $('roi-canvas').focus({ preventScroll: true });

    if (ed.tool === 'polygon') {
      if (ed.draft.length >= 3) {
        const first = ed.draft[0];
        if (Math.hypot((first[0] - pt.x) * pt.sx, (first[1] - pt.y) * pt.sy) <= 12) { finishPolygon(); return; }
      }
      if (ed.draft.length >= 40) { toast('That polygon already has 40 points — close it or press Esc.', 'info'); return; }
      ed.draft.push([round2(pt.x), round2(pt.y)]);
      drawEditor();
      event.preventDefault();
      return;
    }
    if (ed.tool === 'grid') {
      if (ed.gridQuad.length >= 4) return;
      ed.gridQuad.push([round2(pt.x), round2(pt.y)]);
      updateGridControls();
      drawEditor();
      event.preventDefault();
      return;
    }

    // Select / move
    const sel = selectedBay();
    if (sel) {
      const vi = hitVertex(sel, pt, 11);
      if (vi !== null) {
        ed.vertex = vi;
        ed.drag = { type: 'vertex', bayId: sel.id, index: vi, start: pt, orig: deepCopy(sel.polygon), moved: false };
        drawEditor();
        event.preventDefault();
        return;
      }
    }
    const target = hitBay(pt);
    if (target) {
      if (target.id !== ed.selected) selectBay(target.id);
      ed.drag = { type: 'bay', bayId: target.id, start: pt, orig: deepCopy(target.polygon), moved: false };
      event.preventDefault();
      return;
    }
    if (ed.selected !== null) selectBay(null);
  }

  function onPointerMove(event) {
    if (state.tab !== 'calibrate') return;
    const canvas = $('roi-canvas');
    if (!ed.drag) {
      if (event.target === canvas) {
        const pt = eventPoint(event);
        $('cursor-readout').textContent = `x ${Math.round(pt.x)} · y ${Math.round(pt.y)}`;
      }
      return;
    }
    const pt = eventPoint(event);
    const drag = ed.drag;
    const bay = ed.bays.find((b) => b.id === drag.bayId);
    if (!bay) { ed.drag = null; return; }
    const dims = imageDims();
    const dx = pt.x - drag.start.x, dy = pt.y - drag.start.y;
    if (!drag.moved && Math.hypot(dx * pt.sx, dy * pt.sy) < 2.5) return;
    drag.moved = true;
    if (drag.type === 'vertex') {
      const orig = drag.orig[drag.index];
      bay.polygon[drag.index] = [round2(clamp(orig[0] + dx, 0, dims.w)), round2(clamp(orig[1] + dy, 0, dims.h))];
    } else {
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      drag.orig.forEach((p) => { minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]); minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]); });
      const cdx = clamp(dx, -minX, dims.w - maxX), cdy = clamp(dy, -minY, dims.h - maxY);
      bay.polygon = drag.orig.map((p) => [round2(p[0] + cdx), round2(p[1] + cdy)]);
    }
    $('cursor-readout').textContent = `x ${Math.round(pt.x)} · y ${Math.round(pt.y)}`;
    markDirty();
    drawEditor();
  }

  function onPointerUp() {
    if (!ed.drag) return;
    const moved = ed.drag.moved;
    ed.drag = null;
    if (moved) renderBayList();
  }

  function onDoubleClick(event) {
    if (ed.tool !== 'select' || !state.config) return;
    const pt = eventPoint(event);
    if (!selectedBay()) {
      const under = hitBay(pt);
      if (under) selectBay(under.id);
    }
    const bay = selectedBay();
    if (!bay) return;
    const edge = nearestEdge(bay.polygon, pt, 10);
    if (!edge) return;
    if (bay.polygon.length >= 40) { toast('A bay polygon can have at most 40 vertices.', 'info'); return; }
    bay.polygon.splice(edge.index + 1, 0, [round2(edge.point[0]), round2(edge.point[1])]);
    ed.vertex = edge.index + 1;
    markDirty();
    drawEditor();
    renderBayList();
  }

  // ------------------------------------------------------------ bay operations
  function finishPolygon() {
    if (ed.draft.length < 3) { toast('A bay needs at least 3 corners.', 'info'); return; }
    const poly = ed.draft.map((p) => [round2(p[0]), round2(p[1])]);
    if (polygonArea(poly) < 16) { toast('That polygon is too small to be a parking bay.', 'info'); return; }
    const id = firstFreeBayId();
    ed.bays.push({ id, name: id, polygon: poly, enabled: true, notes: '' });
    ed.draft = [];
    applyTool('select');
    selectBay(id);
    markDirty();
    renderBayList();
  }

  function generateGrid() {
    if (ed.gridQuad.length !== 4) return;
    const quad = ed.gridQuad.slice();
    const dims = imageDims();
    const { rows, cols, gap } = gridParams();
    const polys = gridPolygons(quad, rows, cols, gap);
    let added = 0;
    let lastId = null;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const poly = polys[r * cols + c].map((p) => [round2(clamp(p[0], 0, dims.w)), round2(clamp(p[1], 0, dims.h))]);
        if (polygonArea(poly) < 16) continue;
        const id = nextBayId(r, c);
        ed.bays.push({ id, name: id, polygon: poly, enabled: true, notes: '' });
        added += 1;
        lastId = id;
      }
    }
    if (!added) {
      toast('The generated bays would be too small — draw a larger quad or use fewer rows/columns.', 'error', 5500);
      return;
    }
    ed.gridQuad = [];
    applyTool('select');
    if (lastId) selectBay(lastId);
    markDirty();
    toast(`${added} bay(s) added from the grid (${rows}×${cols}). Fit and review them, then press Save ROIs.`, 'success', 5200);
  }

  function deleteVertex() {
    const bay = selectedBay();
    if (!bay || ed.vertex === null) return;
    if (bay.polygon.length <= 3) {
      toast('A bay needs at least 3 vertices — delete the whole bay instead.', 'info');
      return;
    }
    bay.polygon.splice(ed.vertex, 1);
    ed.vertex = null;
    markDirty();
    drawEditor();
    renderBayList();
    updateSelectionButtons();
  }

  function deleteBay() {
    const bay = selectedBay();
    if (!bay) return;
    if (!window.confirm(`Delete bay “${bay.id}”? It is removed from this camera when you press Save ROIs.`)) return;
    ed.bays = ed.bays.filter((b) => b.id !== bay.id);
    ed.selected = null;
    ed.vertex = null;
    markDirty();
    refreshEditorUi();
  }

  function duplicateSelected() {
    const bay = selectedBay();
    if (!bay) return;
    const dims = imageDims();
    const xs = bay.polygon.map((p) => p[0]), ys = bay.polygon.map((p) => p[1]);
    const maxX = Math.max(...xs), maxY = Math.max(...ys);
    const shiftX = Math.min(14, dims.w - maxX), shiftY = Math.min(14, dims.h - maxY);
    const poly = bay.polygon.map((p) => [round2(clamp(p[0] + shiftX, 0, dims.w)), round2(clamp(p[1] + shiftY, 0, dims.h))]);
    const id = firstFreeBayId();
    ed.bays.push({ id, name: id, polygon: poly, enabled: bay.enabled !== false, notes: '' });
    markDirty();
    refreshEditorUi();
    selectBay(id);
    toast(`Duplicated as ${id} — drag it into position.`, 'info', 2800);
  }

  // ------------------------------------------------------------------ save ROIs
  async function saveRoIs() {
    if (!state.config) { toast('No camera configuration is loaded.', 'error'); return; }
    const bays = ed.bays.map((b) => ({
      id: String(b.id).trim(),
      name: String(b.name || b.id).trim() || String(b.id).trim(),
      polygon: b.polygon.map((p) => [round2(p[0]), round2(p[1])]),
      enabled: b.enabled !== false,
      notes: String(b.notes || ''),
    }));
    if (!bays.length && !window.confirm('Save this camera with ZERO bays? It will run without occupancy regions.')) return;
    const btn = $('btn-save-rois');
    btn.disabled = true;
    btn.innerHTML = `${PS.icon('refresh', 'spin')}Saving…`;
    try {
      const res = await api('/api/config/bays', { method: 'PUT', body: { bays } });
      clearDirtyUi();
      toast(`Saved ${res.bay_count} bay${res.bay_count === 1 ? '' : 's'}. Camera restarted; baseline statistics refreshed.`, 'success', 4200);
      const warns = (res.warnings || []).filter((w) => w.level !== 'info');
      if (warns.length) toast(`${warns.length} warning(s): ${warns[0].message}`, 'info', 6500);
      ed.vertex = null;
      await PS.refreshConfig(true);
      await PS.refreshCameras();
      await PS.pollState();
      PS.loadEditorFrame();
      PS.refreshPresets();
    } catch (err) {
      toast(`Could not save ROIs:\n${err.message}`, 'error', 8000);
    } finally {
      btn.disabled = false;
      btn.innerHTML = `${PS.icon('save')}Save ROIs`;
    }
  }

  // --------------------------------------------------------------- editor frame
  async function loadEditorFrame() {
    if (!state.activeCamera || !state.config) { drawEditor(); return; }
    if (ed.frameLoading) return;
    ed.frameLoading = true;
    const cam = state.activeCamera;
    try {
      const res = await fetch(`/api/frame?annotated=0&t=${Date.now()}`, { cache: 'no-store' });
      if (!res.ok) {
        let msg = `HTTP ${res.status}`;
        try { const data = await res.json(); if (data && data.detail) msg = String(data.detail); } catch (err) { /* ignore */ }
        throw new Error(msg);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const img = new Image();
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = () => reject(new Error('Frame image could not be decoded'));
        img.src = url;
      });
      if (state.activeCamera !== cam) { URL.revokeObjectURL(url); return; }
      if (ed.imageUrl) URL.revokeObjectURL(ed.imageUrl);
      ed.image = img; ed.imageUrl = url; ed.imageCam = cam; ed.frameError = null;
      layoutEditor();
    } catch (err) {
      ed.frameError = err.message;
      drawEditor();
    } finally {
      ed.frameLoading = false;
    }
  }

  // ----------------------------------------------------------------------- init
  function bindNumberInput(id) {
    const el = $(id);
    el.addEventListener('input', () => {
      const raw = Number(el.value);
      if (!Number.isFinite(raw) || raw < 1) return;
      drawEditor();
    });
    el.addEventListener('change', () => {
      el.value = String(clamp(Math.round(Number(el.value) || 1), Number(el.min) || 1, Number(el.max) || 20));
      drawEditor();
    });
  }

  function initEditor() {
    document.querySelectorAll('.tool').forEach((btn) => btn.addEventListener('click', () => applyTool(btn.dataset.tool)));
    $('btn-delete-bay').addEventListener('click', deleteBay);
    $('btn-duplicate-bay').addEventListener('click', duplicateSelected);
    $('btn-save-rois').addEventListener('click', saveRoIs);
    $('btn-refresh-frame').addEventListener('click', async () => {
      await loadEditorFrame();
      if (ed.image) toast('Calibration frame refreshed.', 'info', 1800);
      else if (ed.frameError) toast(`Frame unavailable: ${ed.frameError}`, 'error', 5000);
    });
    $('btn-apply-grid').addEventListener('click', generateGrid);
    $('btn-clear-grid-quad').addEventListener('click', () => { ed.gridQuad = []; updateGridControls(); drawEditor(); });
    bindNumberInput('grid-rows');
    bindNumberInput('grid-cols');
    bindNumberInput('grid-gap');

    // Bay property form
    $('bay-edit-id').addEventListener('change', () => {
      const bay = selectedBay();
      if (!bay) return;
      const input = $('bay-edit-id');
      const next = input.value.trim();
      const valid = /^[A-Za-z0-9][A-Za-z0-9_-]{0,23}$/.test(next);
      const clash = ed.bays.some((b) => b !== bay && b.id === next);
      if (!valid || clash) {
        toast(clash ? `Bay ID “${next}” is already used.` : 'Bay ID must be 1–24 characters: letters, digits, “-” or “_”, starting with a letter or digit.', 'error', 5200);
        input.value = bay.id;
        return;
      }
      if (next === bay.id) return;
      bay.id = next;
      ed.selected = next;
      markDirty();
      renderBayList();
      drawEditor();
    });
    $('bay-edit-name').addEventListener('input', () => {
      const bay = selectedBay(); if (!bay) return;
      bay.name = $('bay-edit-name').value;
      markDirty();
      renderBayList();
    });
    $('bay-edit-notes').addEventListener('input', () => {
      const bay = selectedBay(); if (!bay) return;
      bay.notes = $('bay-edit-notes').value;
      markDirty();
    });
    $('bay-edit-enabled').addEventListener('change', () => {
      const bay = selectedBay(); if (!bay) return;
      bay.enabled = $('bay-edit-enabled').checked;
      markDirty();
      renderBayList();
      drawEditor();
    });

    $('cal-bay-list').addEventListener('click', (event) => {
      const btn = event.target.closest('[data-bay-index]');
      if (!btn) return;
      const bay = ed.bays[Number(btn.dataset.bayIndex)];
      if (bay) selectBay(bay.id);
    });

    // Canvas pointer handling
    const canvas = $('roi-canvas');
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('dblclick', onDoubleClick);
    canvas.addEventListener('pointerleave', () => { $('cursor-readout').textContent = 'x — · y —'; });
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    window.addEventListener('pointercancel', onPointerUp);

    window.addEventListener('keydown', (event) => {
      if (state.tab !== 'calibrate') return;
      const target = event.target;
      const tag = target && target.tagName ? target.tagName.toLowerCase() : '';
      if (['input', 'textarea', 'select'].includes(tag) || (target && target.isContentEditable)) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.key === 'Escape') {
        if (ed.tool === 'polygon' && ed.draft.length) { ed.draft = []; drawEditor(); }
        else if (ed.tool === 'grid' && ed.gridQuad.length) { ed.gridQuad = []; updateGridControls(); drawEditor(); }
        else if (ed.drag) { ed.drag = null; }
        else if (ed.selected !== null) selectBay(null);
      } else if (event.key === 'Enter') {
        if (ed.tool === 'polygon' && ed.draft.length >= 3) { event.preventDefault(); finishPolygon(); }
        else if (ed.tool === 'grid' && ed.gridQuad.length === 4) { event.preventDefault(); generateGrid(); }
      } else if (event.key === 'Delete' || event.key === 'Backspace') {
        if (ed.vertex !== null) { event.preventDefault(); deleteVertex(); }
      }
    });

    if (typeof ResizeObserver !== 'undefined') {
      const observer = new ResizeObserver(() => {
        if (state.tab !== 'calibrate') return;
        if (resizeRaf) cancelAnimationFrame(resizeRaf);
        resizeRaf = requestAnimationFrame(() => { resizeRaf = 0; layoutEditor(); });
      });
      observer.observe($('canvas-wrap'));
    } else {
      window.addEventListener('resize', () => { if (state.tab === 'calibrate') layoutEditor(); });
    }

    updateToolUi();
    updateGridControls();
  }

  PS.loadEditorFromConfig = loadEditorFromConfig;
  PS.resetEditorFrame = resetEditorFrame;
  PS.refreshEditorUi = refreshEditorUi;
  PS.layoutEditor = layoutEditor;
  PS.loadEditorFrame = loadEditorFrame;
  PS.initEditor = initEditor;
  PS._debugEditor = { polygonArea, pointInPolygon, gridPolygons, selectedBay };
})();
