"""Interactive local web tool to collect E6 sketches (28 canvas + 18 paper).

Zero external dependencies beyond Python stdlib (uses http.server + HTML5 Canvas).
Automatically tracks progress across the 21 unseen Sketchy test classes, saves
512x512 PNGs for canvas sketches and uploaded photos for paper sketches, and
keeps `data/e6/manifest.csv` in sync.

Usage:
    python3 scripts/collect_e6.py
    python3 scripts/collect_e6.py --port 7860 --out_dir data/e6
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import os
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import parse_qs, urlparse


# Exact 21 unseen Sketchy test classes with Vietnamese gloss and target counts:
# (class_name, vi_gloss, canvas_target, paper_target)
E6_PLAN: List[Tuple[str, str, int, int]] = [
    ("pear", "quả lê", 2, 1),
    ("tree", "cây", 1, 1),
    ("scissors", "cái kéo", 2, 1),
    ("wheelchair", "xe lăn", 1, 1),
    ("dolphin", "cá heo", 2, 1),
    ("helicopter", "trực thăng", 2, 1),
    ("windmill", "cối xay gió", 1, 1),
    ("giraffe", "hươu cao cổ", 1, 1),
    ("cow", "bò", 1, 1),
    ("seagull", "mòng biển", 1, 0),
    ("cabin", "nhà gỗ", 1, 1),
    ("rhinoceros", "tê giác", 1, 1),
    ("songbird", "chim hót", 1, 1),
    ("mouse", "chuột", 1, 0),
    ("skyscraper", "nhà chọc trời", 1, 1),
    ("sword", "kiếm", 1, 1),
    ("window", "cửa sổ", 1, 1),
    ("raccoon", "gấu mèo", 2, 1),
    ("bat", "con dơi", 1, 0),
    ("door", "cửa ra vào", 2, 1),
    ("saw", "cái cưa", 2, 1),
]

VALID_NAME_RE = re.compile(r"^[a-z0-9_]+_\d{2}\.(png|jpg|jpeg)$")


def build_target_slots() -> List[Dict]:
    """Generate the ordered list of 46 target slots (28 canvas + 18 paper)."""
    slots: List[Dict] = []
    for cls_name, vi_gloss, n_canvas, n_paper in E6_PLAN:
        for i in range(1, n_canvas + 1):
            fname = f"{cls_name}_{i:02d}.png"
            slots.append({
                "slot_id": f"canvas/{fname}",
                "source": "canvas",
                "category": cls_name,
                "vi_gloss": vi_gloss,
                "filename": fname,
                "relpath": f"canvas/{fname}",
            })
        for i in range(1, n_paper + 1):
            fname = f"{cls_name}_{i:02d}.jpg"
            slots.append({
                "slot_id": f"paper/{fname}",
                "source": "paper",
                "category": cls_name,
                "vi_gloss": vi_gloss,
                "filename": fname,
                "relpath": f"paper/{fname}",
            })
    return slots


def ensure_dirs(out_dir: Path) -> None:
    (out_dir / "canvas").mkdir(parents=True, exist_ok=True)
    (out_dir / "paper").mkdir(parents=True, exist_ok=True)


def scan_status(out_dir: Path) -> Dict:
    """Scan existing files and sync manifest.csv."""
    ensure_dirs(out_dir)
    slots = build_target_slots()
    manifest_rows = []

    for s in slots:
        p = out_dir / s["relpath"]
        # For paper, also accept .png or .jpeg if user uploaded those
        exists = p.exists()
        actual_rel = s["relpath"]
        if not exists and s["source"] == "paper":
            stem = Path(s["filename"]).stem
            for ext in (".jpg", ".jpeg", ".png"):
                cand = out_dir / "paper" / f"{stem}{ext}"
                if cand.exists():
                    exists = True
                    actual_rel = f"paper/{stem}{ext}"
                    break
        s["done"] = exists
        s["actual_relpath"] = actual_rel if exists else s["relpath"]
        if exists:
            manifest_rows.append({
                "item_id": f"{s['source']}_{Path(actual_rel).stem}",
                "filepath": actual_rel,
                "category": s["category"],
                "source": s["source"],
            })

    manifest_path = out_dir / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "filepath", "category", "source"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    canvas_done = sum(1 for s in slots if s["source"] == "canvas" and s["done"])
    canvas_total = sum(1 for s in slots if s["source"] == "canvas")
    paper_done = sum(1 for s in slots if s["source"] == "paper" and s["done"])
    paper_total = sum(1 for s in slots if s["source"] == "paper")

    return {
        "out_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "canvas_done": canvas_done,
        "canvas_total": canvas_total,
        "paper_done": paper_done,
        "paper_total": paper_total,
        "slots": slots,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>E6 Sketch Collector — CS406 SBIR</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text);
  }
  header {
    padding: 14px 20px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    background: #111827;
  }
  header h1 { margin: 0; font-size: 18px; }
  .stats { display: flex; gap: 14px; font-size: 13px; color: var(--muted); }
  .badge {
    padding: 4px 10px; border-radius: 999px; background: var(--panel);
    border: 1px solid var(--border); color: var(--text); font-weight: 600;
  }
  .tabs {
    display: flex; gap: 8px; padding: 12px 20px 0; border-bottom: 1px solid var(--border);
    background: #111827;
  }
  .tab {
    padding: 10px 16px; cursor: pointer; border-radius: 8px 8px 0 0;
    color: var(--muted); font-weight: 600; border: 1px solid transparent;
    border-bottom: none;
  }
  .tab.active {
    background: var(--bg); color: var(--accent);
    border-color: var(--border);
  }
  main {
    display: grid; grid-template-columns: 1fr 360px; gap: 18px;
    padding: 18px 20px; max-width: 1280px; margin: 0 auto;
  }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px;
  }
  .target-banner {
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 10px; margin-bottom: 12px;
  }
  .target-title { font-size: 22px; font-weight: 700; color: var(--accent); }
  .target-sub { font-size: 13px; color: var(--muted); margin-top: 2px; }
  .canvas-wrap {
    display: flex; justify-content: center; background: #0b1120;
    padding: 12px; border-radius: 10px; border: 1px solid var(--border);
  }
  canvas {
    background: #ffffff; border-radius: 6px; cursor: crosshair;
    touch-action: none; max-width: 100%; height: auto;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
  }
  .toolbar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    margin-top: 12px;
  }
  button {
    padding: 8px 14px; border-radius: 8px; border: 1px solid var(--border);
    background: #0f172a; color: var(--text); cursor: pointer; font-weight: 600;
    font-size: 13px;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: #0284c7; border-color: #0284c7; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.active-tool { background: var(--accent); color: #0f172a; border-color: var(--accent); }
  button.danger { border-color: var(--danger); color: #fca5a5; }
  .slot-list {
    max-height: 620px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px;
  }
  .slot-item {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: #0f172a; cursor: pointer; font-size: 13px;
  }
  .slot-item.current { border-color: var(--accent); background: #0c233a; }
  .slot-item.done .dot { background: var(--ok); }
  .dot {
    width: 10px; height: 10px; border-radius: 50%; background: #475569;
    display: inline-block; margin-right: 8px;
  }
  .thumb {
    width: 36px; height: 36px; object-fit: cover; border-radius: 4px;
    border: 1px solid var(--border); background: #fff;
  }
  .paper-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
    gap: 12px;
  }
  .paper-card {
    background: #0f172a; border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .paper-card.done { border-color: #166534; }
  .paper-preview {
    width: 100%; height: 150px; object-fit: contain; background: #020617;
    border-radius: 6px; border: 1px dashed var(--border);
  }
  .hint { font-size: 12px; color: var(--muted); line-height: 1.5; }
  .hidden { display: none !important; }
  .toast {
    position: fixed; bottom: 18px; right: 18px; padding: 10px 16px;
    background: #166534; color: #fff; border-radius: 8px; font-weight: 600;
    font-size: 13px; box-shadow: 0 4px 16px rgba(0,0,0,0.4);
    opacity: 0; transition: opacity 0.2s; pointer-events: none;
  }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
<header>
  <div>
    <h1>E6 Sketch Collector (CS406 – SBIR)</h1>
    <div class="hint">Tự động lưu vào <code>data/e6/</code> và đồng bộ <code>data/e6/manifest.csv</code></div>
  </div>
  <div class="stats">
    <span class="badge" id="stat-canvas">Canvas: 0 / 28</span>
    <span class="badge" id="stat-paper">Giấy: 0 / 18</span>
  </div>
</header>

<div class="tabs">
  <div class="tab active" id="tab-canvas" onclick="switchTab('canvas')">🎨 Vẽ Canvas (28 ảnh)</div>
  <div class="tab" id="tab-paper" onclick="switchTab('paper')">📷 Tải ảnh Giấy chụp (18 ảnh)</div>
</div>

<!-- CANVAS VIEW -->
<main id="view-canvas">
  <section class="card">
    <div class="target-banner">
      <div>
        <div class="target-title" id="target-label">Đang tải...</div>
        <div class="target-sub" id="target-sub"></div>
      </div>
      <div class="hint">⚠️ Chỉ nhìn tên lớp để vẽ, không xem trước ảnh test</div>
    </div>

    <div class="canvas-wrap">
      <canvas id="pad" width="512" height="512"></canvas>
    </div>

    <div class="toolbar">
      <button id="btn-pen" class="active-tool" onclick="setTool('pen')">✏️ Bút</button>
      <button id="btn-eraser" onclick="setTool('eraser')">🧽 Tẩy</button>
      <label class="hint" style="display:flex;align-items:center;gap:6px;">
        Cỡ nét: <input type="range" id="brush-size" min="2" max="20" value="5" />
        <span id="brush-val">5px</span>
      </label>
      <button onclick="undo()">↩️ Undo (Ctrl+Z)</button>
      <button onclick="clearPad()">🗑️ Xóa bảng</button>
      <button class="danger" id="btn-delete-slot" onclick="deleteCurrentSlot()" style="display:none;">Xóa file đã lưu</button>
      <div style="flex:1"></div>
      <button class="primary" onclick="saveAndNext()">💾 Lưu &amp; Sang hình tiếp theo (Ctrl+S)</button>
    </div>
  </section>

  <aside class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <strong>Danh sách 28 slot Canvas</strong>
      <button onclick="jumpNextPending()">Tới hình chưa vẽ →</button>
    </div>
    <div class="slot-list" id="canvas-slot-list"></div>
  </aside>
</main>

<!-- PAPER VIEW -->
<div id="view-paper" class="hidden" style="padding:18px 20px;max-width:1280px;margin:0 auto;">
  <div class="card" style="margin-bottom:14px;">
    <strong>Hướng dẫn chụp 18 ảnh giấy:</strong>
    <span class="hint">
      Vẽ bằng bút tối màu trên giấy trắng, chụp tự nhiên bằng điện thoại (không dùng app scan trắng nền) để kiểm chứng thuật toán tiền xử lý hình thái học. Chọn ảnh cho từng lớp bên dưới, hệ thống sẽ tự đổi tên thành <code>data/e6/paper/&lt;class&gt;_01.jpg</code>.
    </span>
  </div>
  <div class="paper-grid" id="paper-grid"></div>
</div>

<div class="toast" id="toast"></div>

<script>
let state = { slots: [], canvas_done: 0, canvas_total: 28, paper_done: 0, paper_total: 18 };
let currentSlotId = null;
let tool = 'pen';
let drawing = false;
let history = [];

const canvas = document.getElementById('pad');
const ctx = canvas.getContext('2d');
const brushInput = document.getElementById('brush-size');
brushInput.oninput = () => document.getElementById('brush-val').textContent = brushInput.value + 'px';

function initWhiteCanvas() {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  history = [canvas.toDataURL('image/png')];
}
initWhiteCanvas();

function showToast(msg, isErr=false) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.style.background = isErr ? '#b91c1c' : '#166534';
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2200);
}

function switchTab(name) {
  document.getElementById('tab-canvas').classList.toggle('active', name === 'canvas');
  document.getElementById('tab-paper').classList.toggle('active', name === 'paper');
  document.getElementById('view-canvas').classList.toggle('hidden', name !== 'canvas');
  document.getElementById('view-paper').classList.toggle('hidden', name !== 'paper');
}

function setTool(t) {
  tool = t;
  document.getElementById('btn-pen').classList.toggle('active-tool', t === 'pen');
  document.getElementById('btn-eraser').classList.toggle('active-tool', t === 'eraser');
}

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  const clientY = e.touches ? e.touches[0].clientY : e.clientY;
  return { x: (clientX - rect.left) * scaleX, y: (clientY - rect.top) * scaleY };
}

function startDraw(e) {
  e.preventDefault();
  drawing = true;
  const p = getPos(e);
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = tool === 'pen' ? '#000000' : '#ffffff';
  ctx.lineWidth = tool === 'pen' ? Number(brushInput.value) : Number(brushInput.value) * 3;
  // draw dot for single click
  ctx.lineTo(p.x + 0.01, p.y + 0.01);
  ctx.stroke();
}

function moveDraw(e) {
  if (!drawing) return;
  e.preventDefault();
  const p = getPos(e);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
}

function endDraw() {
  if (!drawing) return;
  drawing = false;
  ctx.closePath();
  history.push(canvas.toDataURL('image/png'));
  if (history.length > 30) history.shift();
}

canvas.addEventListener('mousedown', startDraw);
canvas.addEventListener('mousemove', moveDraw);
window.addEventListener('mouseup', endDraw);
canvas.addEventListener('touchstart', startDraw, { passive: false });
canvas.addEventListener('touchmove', moveDraw, { passive: false });
window.addEventListener('touchend', endDraw);

function undo() {
  if (history.length <= 1) return;
  history.pop();
  const img = new Image();
  img.onload = () => {
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0);
  };
  img.src = history[history.length - 1];
}

function clearPad() {
  initWhiteCanvas();
}

document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault(); undo();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
    e.preventDefault(); saveAndNext();
  }
});

async function fetchStatus(keepCurrent=true) {
  const res = await fetch('/api/status');
  state = await res.json();
  document.getElementById('stat-canvas').textContent = `Canvas: ${state.canvas_done} / ${state.canvas_total}`;
  document.getElementById('stat-paper').textContent = `Giấy: ${state.paper_done} / ${state.paper_total}`;

  const canvasSlots = state.slots.filter(s => s.source === 'canvas');
  if (!keepCurrent || !currentSlotId) {
    const nextPending = canvasSlots.find(s => !s.done) || canvasSlots[0];
    if (nextPending) selectCanvasSlot(nextPending.slot_id, false);
  } else {
    renderTargetBanner();
  }
  renderCanvasList();
  renderPaperGrid();
}

function selectCanvasSlot(slotId, loadExisting=true) {
  currentSlotId = slotId;
  renderTargetBanner();
  renderCanvasList();
  const slot = state.slots.find(s => s.slot_id === slotId);
  if (loadExisting && slot && slot.done) {
    const img = new Image();
    img.onload = () => {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      history = [canvas.toDataURL('image/png')];
    };
    img.src = `/files/${slot.actual_relpath}?t=${Date.now()}`;
  } else {
    initWhiteCanvas();
  }
}

function jumpNextPending() {
  const canvasSlots = state.slots.filter(s => s.source === 'canvas');
  const next = canvasSlots.find(s => !s.done);
  if (next) selectCanvasSlot(next.slot_id, false);
  else showToast('Đã vẽ đủ 28/28 ảnh Canvas!');
}

function renderTargetBanner() {
  const slot = state.slots.find(s => s.slot_id === currentSlotId);
  if (!slot) return;
  document.getElementById('target-label').textContent = `${slot.category} (${slot.vi_gloss})`;
  document.getElementById('target-sub').textContent =
    `File đích: data/e6/${slot.relpath} · Trạng thái: ${slot.done ? '✅ Đã có (lưu sẽ ghi đè)' : '⏳ Chưa vẽ'}`;
  document.getElementById('btn-delete-slot').style.display = slot.done ? 'inline-block' : 'none';
}

function renderCanvasList() {
  const wrap = document.getElementById('canvas-slot-list');
  wrap.innerHTML = '';
  const canvasSlots = state.slots.filter(s => s.source === 'canvas');
  for (const s of canvasSlots) {
    const div = document.createElement('div');
    div.className = 'slot-item' + (s.done ? ' done' : '') + (s.slot_id === currentSlotId ? ' current' : '');
    div.onclick = () => selectCanvasSlot(s.slot_id, true);
    const left = document.createElement('div');
    left.innerHTML = `<span class="dot"></span><strong>${s.category}</strong> <span class="hint">(${s.vi_gloss}) · ${s.filename}</span>`;
    div.appendChild(left);
    if (s.done) {
      const img = document.createElement('img');
      img.className = 'thumb';
      img.src = `/files/${s.actual_relpath}?t=${Date.now()}`;
      div.appendChild(img);
    }
    wrap.appendChild(div);
  }
}

async function saveAndNext() {
  if (!currentSlotId) return;
  const dataUrl = canvas.toDataURL('image/png');
  const res = await fetch('/api/save_canvas', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ slot_id: currentSlotId, image_data: dataUrl })
  });
  const out = await res.json();
  if (!res.ok) {
    showToast(out.error || 'Lỗi khi lưu', true);
    return;
  }
  showToast(`Đã lưu ${currentSlotId}`);
  await fetchStatus(false);
}

async function deleteCurrentSlot() {
  if (!currentSlotId) return;
  const res = await fetch('/api/delete', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ slot_id: currentSlotId })
  });
  if (res.ok) {
    showToast(`Đã xóa ${currentSlotId}`);
    initWhiteCanvas();
    await fetchStatus(true);
  }
}

function renderPaperGrid() {
  const grid = document.getElementById('paper-grid');
  grid.innerHTML = '';
  const paperSlots = state.slots.filter(s => s.source === 'paper');
  for (const s of paperSlots) {
    const card = document.createElement('div');
    card.className = 'paper-card' + (s.done ? ' done' : '');
    const imgSrc = s.done ? `/files/${s.actual_relpath}?t=${Date.now()}` : '';
    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>${s.category} <span class="hint">(${s.vi_gloss})</span></strong>
        <span>${s.done ? '✅' : '⏳'}</span>
      </div>
      <div class="hint">${s.actual_relpath}</div>
      ${s.done ? `<img class="paper-preview" src="${imgSrc}" />` : `<div class="paper-preview" style="display:flex;align-items:center;justify-content:center;color:#475569;font-size:12px;">Chưa có ảnh</div>`}
      <div style="display:flex;gap:6px;">
        <label style="flex:1;">
          <input type="file" accept="image/*" style="display:none;" onchange="uploadPaper('${s.slot_id}', this.files[0])" />
          <span style="display:block;text-align:center;padding:7px 10px;background:#0284c7;color:#fff;border-radius:6px;cursor:pointer;font-size:12px;font-weight:600;">
            ${s.done ? 'Đổi ảnh' : 'Chọn ảnh chụp'}
          </span>
        </label>
        ${s.done ? `<button class="danger" onclick="deletePaper('${s.slot_id}')">Xóa</button>` : ''}
      </div>
    `;
    grid.appendChild(card);
  }
}

async function uploadPaper(slotId, file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async () => {
    const res = await fetch('/api/save_paper', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ slot_id: slotId, filename: file.name, image_data: reader.result })
    });
    const out = await res.json();
    if (!res.ok) {
      showToast(out.error || 'Lỗi upload', true);
      return;
    }
    showToast(`Đã lưu ${slotId}`);
    await fetchStatus(true);
  };
  reader.readAsDataURL(file);
}

async function deletePaper(slotId) {
  const res = await fetch('/api/delete', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ slot_id: slotId })
  });
  if (res.ok) {
    showToast(`Đã xóa ${slotId}`);
    await fetchStatus(true);
  }
}

fetchStatus(false);
</script>
</body>
</html>
"""


def make_handler(out_dir: Path):
    slots_by_id = {s["slot_id"]: s for s in build_target_slots()}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Keep terminal output quiet unless error
            pass

        def _send_json(self, code: int, payload: Dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/status":
                self._send_json(HTTPStatus.OK, scan_status(out_dir))
                return

            if parsed.path.startswith("/files/"):
                rel = parsed.path[len("/files/"):]
                target = (out_dir / rel).resolve()
                if not str(target).startswith(str(out_dir.resolve())) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                data = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            slot_id = body.get("slot_id", "")
            slot = slots_by_id.get(slot_id)
            if not slot:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unknown slot: {slot_id}"})
                return

            if parsed.path == "/api/save_canvas":
                data_url = body.get("image_data", "")
                if "," not in data_url:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid image data URL"})
                    return
                b64 = data_url.split(",", 1)[1]
                img_bytes = base64.b64decode(b64)
                dest = out_dir / slot["relpath"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(img_bytes)
                self._send_json(HTTPStatus.OK, {"saved": slot["relpath"]})
                return

            if parsed.path == "/api/save_paper":
                data_url = body.get("image_data", "")
                orig_name = body.get("filename", "upload.jpg")
                if "," not in data_url:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid image data URL"})
                    return
                b64 = data_url.split(",", 1)[1]
                img_bytes = base64.b64decode(b64)
                stem = Path(slot["filename"]).stem
                # Remove any prior extension variant
                for old_ext in (".jpg", ".jpeg", ".png"):
                    old = out_dir / "paper" / f"{stem}{old_ext}"
                    if old.exists():
                        old.unlink()
                ext = Path(orig_name).suffix.lower()
                if ext not in (".jpg", ".jpeg", ".png"):
                    ext = ".jpg"
                dest = out_dir / "paper" / f"{stem}{ext}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(img_bytes)
                self._send_json(HTTPStatus.OK, {"saved": f"paper/{stem}{ext}"})
                return

            if parsed.path == "/api/delete":
                if slot["source"] == "canvas":
                    p = out_dir / slot["relpath"]
                    if p.exists():
                        p.unlink()
                else:
                    stem = Path(slot["filename"]).stem
                    for ext in (".jpg", ".jpeg", ".png"):
                        p = out_dir / "paper" / f"{stem}{ext}"
                        if p.exists():
                            p.unlink()
                self._send_json(HTTPStatus.OK, {"deleted": slot_id})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="E6 Sketch Collection Web Tool")
    parser.add_argument("--out_dir", default="data/e6", help="Output directory (default: data/e6)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Port (default: 7860)")
    parser.add_argument("--no_browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    status = scan_status(out_dir)
    print(f"[E6 Collector] Output dir : {out_dir.resolve()}")
    print(f"[E6 Collector] Canvas     : {status['canvas_done']} / {status['canvas_total']}")
    print(f"[E6 Collector] Paper      : {status['paper_done']} / {status['paper_total']}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(out_dir))
    url = f"http://{args.host}:{args.port}/"
    print(f"[E6 Collector] Listening on {url} (Ctrl+C to stop)")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[E6 Collector] Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
