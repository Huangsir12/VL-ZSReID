"use strict";

const state = {
  cameras: [],
  cameraEls: new Map(),
  lastSeq: 0,
  eventCount: 0,
  ws: null,
  wsConnected: false,
  reconnectTimer: null,
  snapshotFps: 3,
  snapshotTimer: null,
};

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

function renderCameras(cameras) {
  const grid = $("camera-grid");
  if (!grid) return;
  const ids = cameras.map((c) => c.camera_id).join("|");
  const knownIds = state.cameras.map((c) => c.camera_id).join("|");
  state.cameras = cameras;

  if (!cameras.length) {
    grid.innerHTML = '<div class="empty">Waiting for cameras…</div>';
    return;
  }

  // Rebuild only when the camera set changes; otherwise update in place.
  if (ids !== knownIds || state.cameraEls.size === 0) {
    state.cameraEls.clear();
    grid.innerHTML = "";
    for (const cam of cameras) {
      const card = document.createElement("article");
      card.className = "camera-card";
      card.dataset.cameraId = cam.camera_id;
      card.innerHTML = `
        <div class="camera-head">
          <span class="cam-dot"></span>
          <span class="cam-id">${escapeHtml(cam.camera_id)}</span>
          <span class="badge">${escapeHtml(cam.backend || "waiting")}</span>
          <a class="mjpeg-link" href="/video/${encodeURIComponent(cam.camera_id)}.mjpg" target="_blank" rel="noopener">MJPEG</a>
        </div>
        <img class="cam-stream" alt="" />
        <div class="cam-loading">connecting…</div>
        <div class="camera-foot">
          <span class="cam-fps">-- fps</span>
          <span class="cam-tracks">-- tracks</span>
        </div>
        <div class="camera-error" hidden></div>
      `;
      grid.appendChild(card);
      state.cameraEls.set(cam.camera_id, card);
    }
  }

  for (const cam of cameras) {
    const card = state.cameraEls.get(cam.camera_id);
    if (!card) continue;
    const dot = card.querySelector(".cam-dot");
    const badge = card.querySelector(".badge");
    const errorBox = card.querySelector(".camera-error");
    const fpsEl = card.querySelector(".cam-fps");
    const tracksEl = card.querySelector(".cam-tracks");

    if (badge) badge.textContent = cam.backend || "waiting";
    if (fpsEl) fpsEl.textContent = `${Number(cam.fps || 0).toFixed(1)} fps`;
    if (tracksEl) tracksEl.textContent = `${cam.active_tracks || 0} tracks`;

    if (dot) {
      dot.className = "cam-dot";
      if (cam.error) dot.classList.add("error");
      else if (cam.frames > 0) dot.classList.add("online");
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

function refreshCameraSnapshot(cameraId) {
  const card = state.cameraEls.get(cameraId);
  if (!card) return;
  const img = card.querySelector("img.cam-stream");
  if (!img || img.dataset.loading === "1") return;
  img.dataset.loading = "1";
  card.dataset.lastSnapshot = String(Date.now());

  const loader = new Image();
  loader.onload = () => {
    img.src = loader.src;
    img.classList.add("loaded");
    img.dataset.loading = "0";
    const placeholder = card.querySelector(".cam-loading");
    if (placeholder) placeholder.remove();
  };
  loader.onerror = () => {
    img.dataset.loading = "0";
  };
  loader.src = `/snapshot/${encodeURIComponent(cameraId)}.jpg?t=${Date.now()}`;
}

function startSnapshotPolling() {
  if (state.snapshotTimer) return;
  state.snapshotTimer = setInterval(() => {
    const now = Date.now();
    const fps = Math.max(1, Number(state.snapshotFps) || 3);
    const minGap = 1000 / fps;
    for (const cam of state.cameras) {
      const card = state.cameraEls.get(cam.camera_id);
      if (!card) continue;
      const last = Number(card.dataset.lastSnapshot || 0);
      if (now - last >= minGap) refreshCameraSnapshot(cam.camera_id);
    }
  }, 200);
}

function renderMetrics(metrics) {
  if (!metrics) return;
  setText("m-cameras", metrics.cameras ?? "-");
  setText("m-online", metrics.online_cameras ?? "-");
  setText("m-tracks", metrics.active_tracks ?? "-");
  setText("m-identities", metrics.identities ?? "-");
  setText("m-fps", Number(metrics.avg_fps || 0).toFixed(1));
  setText("m-frames", metrics.frames ?? "-");
  setText("m-uptime", fmtDuration(metrics.uptime_s));
}

function renderIdentities(identities) {
  const list = $("identity-list");
  if (!list) return;
  setText("identity-count", `${identities.length}`);
  if (!identities.length) {
    list.innerHTML = '<div class="empty small">No identities yet.</div>';
    return;
  }
  const rows = identities
    .slice(0, 30)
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
  if (!tracks.length) {
    body.innerHTML = '<tr><td colspan="5" class="empty small">No tracks yet.</td></tr>';
    return;
  }
  const rows = tracks
    .slice()
    .sort((a, b) => String(a.camera_id).localeCompare(String(b.camera_id)) || a.track_id - b.track_id)
    .slice(0, 40)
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
  let camera = ev.camera_id || "";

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
  if (data.snapshot_fps) state.snapshotFps = Number(data.snapshot_fps) || state.snapshotFps;
  if (data.cameras) renderCameras(data.cameras);
  if (data.tracks) renderTracks(data.tracks);
  if (data.identities) renderIdentities(data.identities);
  if (data.metrics) renderMetrics(data.metrics);

  const backends = [...new Set((data.cameras || []).map((c) => c.backend).filter(Boolean))];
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
  startSnapshotPolling();
  setInterval(pollFallback, 2000);
  pollFallback();
}

init();
