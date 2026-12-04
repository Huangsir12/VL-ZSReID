"use strict";

const state = {
  cameras: [],
  selected: [],
  selectionInitialized: false,
  cameraRows: new Map(),
  videoEls: new Map(),
  videoKey: "",
  overlays: new Map(),
  displayFps: 20,
  lastSeq: 0,
  eventCount: 0,
  ws: null,
  wsConnected: false,
  reconnectTimer: null,
  toastTimer: null,
};

// RGB equivalents of the server-side BGR palette (draw.py).
const TRACK_COLORS = [
  [120, 200, 80],
  [245, 135, 66],
  [66, 130, 245],
  [160, 90, 220],
  [220, 200, 60],
  [200, 190, 70],
  [245, 120, 150],
  [160, 220, 90],
];

function colorFor(trackId) {
  const rgb = TRACK_COLORS[Math.abs(Number(trackId) || 0) % TRACK_COLORS.length];
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function clamp(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
}

function lerpBBox(a, b, alpha) {
  return [
    a[0] + (b[0] - a[0]) * alpha,
    a[1] + (b[1] - a[1]) * alpha,
    a[2] + (b[2] - a[2]) * alpha,
    a[3] + (b[3] - a[3]) * alpha,
  ];
}

const $ = (id) => document.getElementById(id);

function setText(id, value) {
  const el = $(id);
  if (el) el.textContent = value;
}

function fmtClock(tsSeconds) {
  if (!tsSeconds) return "--:--:--";
  const d = new Date(Number(tsSeconds) * 1000);
  if (Number.isNaN(d.getTime())) return "--:--:--";
  return d.toLocaleTimeString("zh-CN", { hour12: false });
}

function fmtDuration(seconds) {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${r}s`;
  return `${r}s`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function setStatus(text, cls) {
  setText("status-text", text);
  const dot = $("status-dot");
  if (dot) dot.className = `dot ${cls || ""}`.trim();
}

function getCamera(cameraId) {
  return state.cameras.find((camera) => camera.camera_id === cameraId) || null;
}

function showToast(message) {
  const toast = $("toast");
  if (!toast) return;
  toast.textContent = message;
  toast.hidden = false;
  toast.classList.add("show");
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    toast.classList.remove("show");
    toast.hidden = true;
  }, 1800);
}

function updateSelectionHint() {
  const hint = $("selection-hint");
  if (hint) {
    const selected = state.selected.length;
    hint.textContent = `${selected}/2 selected · click cameras to add/remove`;
  }
  setText("m-selected", `${state.selected.length}`);
}

function renderCameraList(rebuild) {
  const list = $("camera-list");
  if (!list) return;
  if (!state.cameras.length) {
    list.innerHTML = '<div class="empty small">Waiting for cameras…</div>';
    state.cameraRows.clear();
    return;
  }
  if (!rebuild && state.cameraRows.size === state.cameras.length) return;

  state.cameraRows.clear();
  list.innerHTML = "";
  for (const cam of state.cameras) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "camera-row";
    button.dataset.cameraId = cam.camera_id;
    button.setAttribute("aria-pressed", "false");
    button.innerHTML = `
      <span class="cam-dot"></span>
      <span class="camera-row-main">
        <span class="camera-row-id">${escapeHtml(cam.camera_id)}</span>
        <span class="camera-row-sub">waiting</span>
      </span>
      <span class="camera-row-state">WAITING</span>
      <span class="selected-pill">VIEW</span>
    `;
    list.appendChild(button);
    state.cameraRows.set(cam.camera_id, button);
  }
}

function updateCameraRows(cameras) {
  for (const cam of cameras) {
    const row = state.cameraRows.get(cam.camera_id);
    if (!row) continue;
    const dot = row.querySelector(".cam-dot");
    const sub = row.querySelector(".camera-row-sub");
    const stateEl = row.querySelector(".camera-row-state");
    const selected = state.selected.includes(cam.camera_id);

    row.classList.toggle("selected", selected);
    row.setAttribute("aria-pressed", selected ? "true" : "false");

    if (dot) {
      dot.className = "cam-dot";
      if (cam.error) dot.classList.add("error");
      else if (cam.frames > 0) dot.classList.add("online");
    }
    if (sub) {
      if (cam.error) {
        sub.textContent = cam.error;
      } else {
        sub.textContent = `${cam.backend || "waiting"} · ${Number(cam.fps || 0).toFixed(1)} fps · ${cam.active_tracks || 0} active / ${cam.total_tracks || 0} total`;
      }
    }
    if (stateEl) {
      if (cam.error) stateEl.textContent = "ERROR";
      else if (cam.active_tracks > 0) stateEl.textContent = "TRACKING";
      else if (cam.frames > 0) stateEl.textContent = "IDLE";
      else stateEl.textContent = "WAITING";
    }
  }
}

function updateVideoHeaders(cameras) {
  for (const cam of cameras) {
    const card = state.videoEls.get(cam.camera_id);
    if (!card) continue;
    const dot = card.querySelector(".cam-dot");
    const badge = card.querySelector(".badge");
    const meta = card.querySelector(".video-meta");
    const errorBox = card.querySelector(".camera-error");

    if (dot) {
      dot.className = "cam-dot";
      if (cam.error) dot.classList.add("error");
      else if (cam.frames > 0) dot.classList.add("online");
    }
    if (badge) badge.textContent = cam.backend || "waiting";
    if (meta) {
      const viewFps = Number(cam.display_fps || 0);
      const viewText = viewFps > 0 ? viewFps.toFixed(1) : "–";
      const targetFps = Number(state.displayFps || 20);
      meta.textContent = `det ${Number(cam.fps || 0).toFixed(1)} fps · view ${viewText}/${targetFps} fps · ${cam.active_tracks || 0} tracks`;
    }
    if (errorBox) {
      if (cam.error) {
        errorBox.hidden = false;
        errorBox.textContent = cam.error;
      } else {
        errorBox.hidden = true;
        errorBox.textContent = "";
      }
    }
  }
}

function renderVideoStage(force) {
  const stage = $("video-stage");
  if (!stage) return;
  const selected = state.selected.map(getCamera).filter(Boolean);
  const key = selected.map((cam) => cam.camera_id).join("|");

  if (!force && key === state.videoKey && stage.childElementCount > 0) {
    updateVideoHeaders(state.cameras);
    return;
  }

  // Abort old MJPEG streams before rebuilding.
  for (const img of stage.querySelectorAll("img")) {
    img.removeAttribute("src");
  }
  state.videoEls.clear();
  stage.innerHTML = "";
  stage.className = `video-stage count-${selected.length}`;
  state.videoKey = key;

  if (!selected.length) {
    stage.innerHTML = '<div class="empty">Select up to 2 cameras to view tracking video.</div>';
    return;
  }

  for (const cam of selected) {
    const card = document.createElement("article");
    card.className = "video-card";
    card.dataset.cameraId = cam.camera_id;
    card.innerHTML = `
      <div class="video-head">
        <span class="cam-dot"></span>
        <span class="video-id">${escapeHtml(cam.camera_id)}</span>
        <span class="badge">${escapeHtml(cam.backend || "waiting")}</span>
        <span class="video-meta">-- fps · -- tracks</span>
        <a class="mjpeg-link" href="/video/${encodeURIComponent(cam.camera_id)}.mjpg" target="_blank" rel="noopener">5fps MJPEG</a>
      </div>
      <div class="video-view">
        <img class="cam-stream" alt="" src="/rawvideo/${encodeURIComponent(cam.camera_id)}.mjpg?t=${Date.now()}" />
        <canvas class="track-overlay"></canvas>
      </div>
      <div class="camera-error" hidden></div>
    `;
    stage.appendChild(card);
    state.videoEls.set(cam.camera_id, card);
  }
  updateVideoHeaders(state.cameras);
}

function bboxNormFor(track, cameraId) {
  if (Array.isArray(track.bbox_norm) && track.bbox_norm.length === 4) {
    return track.bbox_norm.map(Number);
  }
  const cam = getCamera(cameraId);
  const width = Number(cam && cam.width) || 0;
  const height = Number(cam && cam.height) || 0;
  if (!width || !height || !Array.isArray(track.bbox) || track.bbox.length !== 4) return null;
  return [
    Number(track.bbox[0]) / width,
    Number(track.bbox[1]) / height,
    Number(track.bbox[2]) / width,
    Number(track.bbox[3]) / height,
  ];
}

// Tracks stream at 5 Hz.  Each new observation becomes the target of a
// linear move that lasts one message interval, so boxes glide at display
// FPS instead of jumping five times per second.  This costs one interval
// (~200 ms) of latency and never extrapolates past the last detection.
function applyTrackStream(message) {
  const now = performance.now();
  const grouped = new Map();
  for (const track of message.tracks || []) {
    const cameraId = track.camera_id;
    if (!cameraId) continue;
    if (!grouped.has(cameraId)) grouped.set(cameraId, []);
    grouped.get(cameraId).push(track);
  }

  const selected = new Set(state.selected);
  for (const cameraId of state.selected) {
    let overlay = state.overlays.get(cameraId);
    if (!overlay) {
      overlay = { entries: new Map(), lastAt: 0, interval: 200 };
      state.overlays.set(cameraId, overlay);
    }
    let interval = overlay.interval || 200;
    if (overlay.lastAt > 0) {
      interval = clamp(now - overlay.lastAt, 80, 500);
    }
    overlay.lastAt = now;
    overlay.interval = interval;

    const seen = new Set();
    for (const track of grouped.get(cameraId) || []) {
      if (track.state !== "active") continue;
      const bbox = bboxNormFor(track, cameraId);
      if (!bbox) continue;
      const key = String(track.track_id);
      seen.add(key);
      const actualInterval = interval;
      let entry = overlay.entries.get(key);
      if (!entry) {
        entry = {
          from: bbox.slice(),
          to: bbox.slice(),
          start: now,
          dur: actualInterval,
          label: track,
        };
      } else {
        const alpha = clamp((now - entry.start) / Math.max(1, entry.dur), 0, 1);
        entry.from = lerpBBox(entry.from, entry.to, alpha);
        entry.to = bbox;
        entry.start = now;
        entry.dur = actualInterval;
        entry.label = track;
      }
      overlay.entries.set(key, entry);
    }
    // The message is a full snapshot for the camera; drop ended tracks.
    for (const key of [...overlay.entries.keys()]) {
      if (!seen.has(key)) overlay.entries.delete(key);
    }
  }
  for (const cameraId of [...state.overlays.keys()]) {
    if (!selected.has(cameraId)) state.overlays.delete(cameraId);
  }
}

function drawTrackOverlay(card, overlay, now) {
  const img = card.querySelector("img.cam-stream");
  const canvas = card.querySelector("canvas.track-overlay");
  if (!img || !canvas) return;
  const rect = img.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return;

  const dpr = window.devicePixelRatio || 1;
  const pixelWidth = Math.max(1, Math.round(rect.width * dpr));
  const pixelHeight = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!overlay) return;

  for (const entry of overlay.entries.values()) {
    const alpha = clamp((now - entry.start) / Math.max(1, entry.dur), 0, 1);
    const bbox = lerpBBox(entry.from, entry.to, alpha);
    const x1 = clamp(bbox[0], 0, 1) * rect.width;
    const y1 = clamp(bbox[1], 0, 1) * rect.height;
    const x2 = clamp(bbox[2], 0, 1) * rect.width;
    const y2 = clamp(bbox[3], 0, 1) * rect.height;
    if (x2 - x1 < 2 || y2 - y1 < 2) continue;

    const track = entry.label || {};
    const lost = track.state === "lost";
    const color = lost ? "rgb(150, 158, 170)" : colorFor(track.track_id);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    if (lost) ctx.setLineDash([5, 4]);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.restore();

    let label = track.global_id ? `${track.global_id} | t${track.track_id}` : `t${track.track_id}`;
    if (track.identity_state === "confirming") label += "?";
    if (track.score != null) label += ` ${Number(track.score).toFixed(2)}`;

    ctx.save();
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    const textWidth = ctx.measureText(label).width;
    const labelHeight = 16;
    const labelY = y1 >= labelHeight + 3 ? y1 - labelHeight - 2 : y1 + 1;
    ctx.fillStyle = lost ? "rgba(80, 86, 96, 0.9)" : color;
    ctx.fillRect(x1, labelY, textWidth + 8, labelHeight);
    ctx.fillStyle = "#0b0e13";
    ctx.textBaseline = "middle";
    ctx.fillText(label, x1 + 4, labelY + labelHeight / 2 + 0.5);
    ctx.restore();
  }
}

function renderOverlays() {
  const now = performance.now();
  for (const [cameraId, card] of state.videoEls) {
    drawTrackOverlay(card, state.overlays.get(cameraId), now);
  }
  requestAnimationFrame(renderOverlays);
}

function toggleCamera(cameraId) {
  const index = state.selected.indexOf(cameraId);
  if (index >= 0) {
    state.selected.splice(index, 1);
    state.overlays.delete(cameraId);
  } else {
    if (state.selected.length >= 2) {
      showToast("最多选择 2 路摄像头");
      return;
    }
    state.selected.push(cameraId);
    state.overlays.delete(cameraId);
  }
  updateCameraRows(state.cameras);
  renderVideoStage(true);
  updateSelectionHint();
}

function renderCameras(cameras) {
  const ids = cameras.map((cam) => cam.camera_id).join("|");
  const knownIds = state.cameras.map((cam) => cam.camera_id).join("|");
  state.cameras = cameras;

  if (!cameras.length) {
    const list = $("camera-list");
    if (list) list.innerHTML = '<div class="empty small">Waiting for cameras…</div>';
    renderVideoStage(true);
    return;
  }

  if (!state.selectionInitialized) {
    const params = new URLSearchParams(location.search);
    const requested = (params.get("cameras") || "")
      .split(",")
      .map((value) => value.trim())
      .filter((id) => cameras.some((cam) => cam.camera_id === id))
      .slice(0, 2);
    if (requested.length) {
      state.selected = requested;
    } else {
      const preferred = cameras.find((cam) => cam.camera_id === "cam_01") || cameras[0];
      state.selected = preferred ? [preferred.camera_id] : [];
    }
    state.selectionInitialized = true;
  }
  state.selected = state.selected.filter((id) => cameras.some((cam) => cam.camera_id === id));

  const rebuild = ids !== knownIds || state.cameraRows.size === 0;
  renderCameraList(rebuild);
  updateCameraRows(cameras);
  renderVideoStage(rebuild);
  updateSelectionHint();

  const online = cameras.filter((cam) => !cam.error).length;
  setText("camera-count", `${online}/${cameras.length} online`);
}

function renderMetrics(metrics) {
  if (!metrics) return;
  setText("m-cameras", metrics.cameras ?? "-");
  setText("m-online", metrics.online_cameras ?? "-");
  setText("m-selected", state.selected.length);
  setText("m-tracks", metrics.active_tracks ?? "-");
  setText("m-identities", metrics.identities ?? "-");
  setText("m-fps", Number(metrics.avg_fps || 0).toFixed(1));
  const viewRates = state.cameras
    .filter((cam) => state.selected.includes(cam.camera_id))
    .map((cam) => Number(cam.display_fps || 0))
    .filter((value) => value > 0);
  setText(
    "m-view-fps",
    viewRates.length ? (viewRates.reduce((sum, value) => sum + value, 0) / viewRates.length).toFixed(1) : "–"
  );
  setText("m-frames", metrics.frames ?? "-");
  setText("m-uptime", fmtDuration(metrics.uptime_s));
}

function renderIdentities(identities, stats) {
  const list = $("identity-list");
  if (!list) return;
  const s = stats || {};
  setText(
    "identity-count",
    `${identities.length} total · ${s.active ?? 0} active · ${s.lost ?? 0} lost`
  );
  if (!identities.length) {
    list.innerHTML = '<div class="empty small">No identities yet.</div>';
    return;
  }
  const rows = identities
    .slice(0, 40)
    .map((identity) => {
      const activeCams = Object.keys(identity.active_tracks || {});
      const visited = (identity.cameras_visited || []).join(" → ");
      const stateCls = identity.state === "lost" ? "lost" : "";
      const active = activeCams.length ? ` · ${activeCams.join(", ")}` : "";
      return `<div class="identity-row">
        <span class="gid">${escapeHtml(identity.global_id)}</span>
        <span class="identity-meta">last <b>${escapeHtml(identity.last_camera || "-")}</b> · ${escapeHtml(visited || "-")} · ${escapeHtml(identity.observations || 1)} obs · conf ${Number(identity.confidence || 0).toFixed(2)}</span>
        <span class="identity-state ${stateCls}">${escapeHtml(identity.state || "active")}${escapeHtml(active)}</span>
      </div>`;
    })
    .join("");
  list.innerHTML = rows;
}

function renderTracks(tracks) {
  const body = $("track-body");
  if (!body) return;
  setText("track-count", `${tracks.length}`);
  const confirming = tracks.filter((track) => track.identity_state === "confirming").length;
  setText("m-confirming", confirming);
  if (!tracks.length) {
    body.innerHTML = '<tr><td colspan="5" class="empty small">No tracks yet.</td></tr>';
    return;
  }
  const rows = tracks
    .slice()
    .sort((a, b) => String(a.camera_id).localeCompare(String(b.camera_id)) || a.track_id - b.track_id)
    .slice(0, 60)
    .map((t) => {
      const stateCls = t.state === "active" ? "state-active" : t.state === "lost" ? "state-lost" : "";
      return `<tr>
        <td class="mono">${escapeHtml(t.camera_id)}</td>
        <td class="mono">t${escapeHtml(t.track_id)}</td>
        <td class="mono">${escapeHtml(t.global_id || "—")}</td>
        <td class="${stateCls}">${escapeHtml(t.identity_state === "confirming" ? "confirming" : t.state)}</td>
        <td class="mono">${escapeHtml(t.hits)}</td>
      </tr>`;
    })
    .join("");
  body.innerHTML = rows;
}

function addEvent(ev) {
  const feed = $("event-feed");
  if (!feed) return;
  const empty = feed.querySelector(".empty");
  if (empty) empty.remove();

  const type = String(ev.type || "event");
  let cls = "";
  let text = "";
  const camera = ev.camera_id || "";

  if (type === "track_started") {
    cls = "started";
    const t = ev.track || {};
    text = `track t${t.track_id ?? "?"} started`;
  } else if (type === "track_lost") {
    cls = "lost";
    const t = ev.track || {};
    text = `track t${t.track_id ?? "?"} lost`;
  } else if (type === "track_resumed") {
    cls = "started";
    const t = ev.track || {};
    text = `track t${t.track_id ?? "?"} resumed`;
  } else if (type === "track_ended") {
    cls = "ended";
    const t = ev.track || {};
    text = `track t${t.track_id ?? "?"} ended`;
  } else if (type === "camera_online") {
    cls = "started";
    text = `camera online · ${ev.backend || "?"}`;
  } else if (type === "camera_offline" || type === "camera_done") {
    cls = "ended";
    text = "camera offline";
  } else if (type === "camera_error") {
    cls = "error";
    text = `camera error: ${ev.error || "unknown"}`;
  } else if (type.startsWith("identity_")) {
    const gid = ev.global_id || "?";
    const trackId = ev.track ? ev.track.track_id : "?";
    const sourceCam = ev.source && ev.source.last_camera ? ev.source.last_camera : null;
    const score = ev.score != null ? ` · ${Number(ev.score).toFixed(2)}` : "";
    if (type === "identity_new") {
      cls = "started";
      text = `new identity ${gid} (t${trackId})`;
    } else if (type === "identity_confirming") {
      cls = "lost";
      text = `confirming ${gid}${sourceCam ? " ← " + sourceCam : ""}${score} (t${trackId})`;
    } else {
      cls = "started";
      text = `${gid}${sourceCam ? " ← " + sourceCam : ""}${score} (t${trackId})`;
    }
  } else {
    text = type;
  }

  const item = document.createElement("div");
  item.className = `event ${cls}`;
  item.innerHTML = `<span class="event-time">${fmtClock(ev.ts)}</span><span class="event-cam">${escapeHtml(camera)}</span> · ${escapeHtml(text)}`;
  feed.prepend(item);
  state.eventCount += 1;
  setText("event-count", `${state.eventCount}`);
  while (feed.children.length > 120) feed.removeChild(feed.lastChild);
}

function applyEvents(events) {
  if (!Array.isArray(events) || !events.length) return;
  for (const ev of events) addEvent(ev);
  state.lastSeq = Number(events[events.length - 1].seq || state.lastSeq);
}

function applySnapshot(data) {
  if (!data) return;
  if (data.title) {
    setText("page-title", data.title);
    document.title = data.title;
  }
  if (data.display_target_fps) state.displayFps = Number(data.display_target_fps) || state.displayFps;
  if (data.cameras) renderCameras(data.cameras);
  if (data.tracks) {
    renderTracks(data.tracks);
    // WebSocket outage: keep the overlay moving at the poll rate.
    if (!state.wsConnected) applyTrackStream({ tracks: data.tracks });
  }
  if (data.identities) renderIdentities(data.identities, data.identity_stats);
  if (data.metrics) renderMetrics(data.metrics);

  const backends = [...new Set((data.cameras || []).map((cam) => cam.backend).filter(Boolean))];
  const embedder = data.embedder ? ` · embedder: ${data.embedder}` : "";
  setText("footer-mode", `backend: ${backends.length ? backends.join(", ") : "-"}${embedder}`);
}

async function fetchSnapshot() {
  const res = await fetch("/api/snapshot", { cache: "no-store" });
  if (!res.ok) throw new Error(`snapshot ${res.status}`);
  return res.json();
}

async function pollFallback() {
  if (state.wsConnected) return;
  try {
    const [snapshot, events] = await Promise.all([
      fetchSnapshot(),
      fetch(`/api/events?since=${state.lastSeq}`, { cache: "no-store" }).then((r) => r.json()),
    ]);
    applySnapshot(snapshot);
    applyEvents(events.events || []);
    setStatus("polling", "online");
  } catch (err) {
    setStatus("offline", "offline");
  }
}

function connectWebSocket() {
  if (state.ws) {
    try { state.ws.close(); } catch (_) { /* ignore */ }
  }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/events`);
  state.ws = ws;

  ws.onopen = () => {
    state.wsConnected = true;
    setStatus("live", "online");
  };

  ws.onmessage = (msg) => {
    try {
      const data = JSON.parse(msg.data);
      if (data.type === "events") applyEvents(data.events || []);
      else if (data.type === "tracks") applyTrackStream(data);
      else if (data.type === "snapshot") applySnapshot(data);
    } catch (err) {
      console.warn("bad ws message", err);
    }
  };

  ws.onclose = () => {
    state.wsConnected = false;
    setStatus("reconnecting", "offline");
    if (state.reconnectTimer) clearTimeout(state.reconnectTimer);
    state.reconnectTimer = setTimeout(connectWebSocket, 2000);
  };

  ws.onerror = () => {
    try { ws.close(); } catch (_) { /* ignore */ }
  };
}

async function init() {
  const cameraList = $("camera-list");
  if (cameraList) {
    cameraList.addEventListener("click", (event) => {
      const row = event.target.closest(".camera-row");
      if (row) toggleCamera(row.dataset.cameraId);
    });
  }

  try {
    const res = await fetch("/api/cameras", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      renderCameras(data.cameras || []);
    }
  } catch (err) {
    setStatus("offline", "offline");
  }
  connectWebSocket();
  setInterval(pollFallback, 2000);
  pollFallback();
  requestAnimationFrame(renderOverlays);
}

init();
