"use strict";

const state = {
  cameras: [],
  selected: [],
  selectionInitialized: false,
  cameraRows: new Map(),
  videoEls: new Map(),
  videoKey: "",
  displayFps: 25,
  batchStats: null,
  lastSeq: 0,
  eventCount: 0,
  ws: null,
  wsConnected: false,
  reconnectTimer: null,
  toastTimer: null,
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
    hint.textContent = `${selected}/2 selected · click another camera to switch the older view`;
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
        const decodeFps = Number(cam.decode_fps || 0);
        sub.textContent = `${cam.backend || "waiting"} · det ${Number(cam.fps || 0).toFixed(1)} / dec ${decodeFps > 0 ? decodeFps.toFixed(1) : "–"} fps · ${cam.active_tracks || 0} active / ${cam.total_tracks || 0} total`;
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
      const decodeFps = Number(cam.decode_fps || 0);
      const decodeText = decodeFps > 0 ? decodeFps.toFixed(1) : "–";
      const targetFps = Number(state.displayFps || 25);
      const gimMs = Number(cam.gim_ms || 0);
      const kbps = Number(cam.display_kBps || 0);
      const fallback = card.dataset.stream === "snapshot" ? " · snapshot fallback" : "";
      meta.textContent = `det ${Number(cam.fps || 0).toFixed(1)} · dec ${decodeText} · view ${viewText}/${targetFps} fps · gim ${gimMs.toFixed(1)}ms · ${kbps.toFixed(0)}KB/s · ${cam.active_tracks || 0} tracks${fallback}`;
      meta.title = `detect ${Number(cam.fps || 0).toFixed(2)} FPS, decode ${decodeText} FPS, display ${viewText}/${targetFps} FPS, GIM ${gimMs.toFixed(1)} ms, display ${kbps.toFixed(0)} KB/s, ${cam.active_tracks || 0} active tracks${fallback}`;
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

const BLANK_STREAM =
  "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==";

function createVideoCard(cam) {
  const card = document.createElement("article");
  card.className = "video-card";
  card.dataset.cameraId = cam.camera_id;
  card.innerHTML = `
    <div class="video-head">
      <span class="cam-dot"></span>
      <span class="video-id">${escapeHtml(cam.camera_id)}</span>
      <span class="badge">${escapeHtml(cam.backend || "waiting")}</span>
      <span class="video-meta">-- fps · -- tracks</span>
      <a class="mjpeg-link" href="/rawvideo/${encodeURIComponent(cam.camera_id)}.mjpg" target="_blank" rel="noopener">display MJPEG</a>
    </div>
    <div class="video-view">
      <img class="cam-stream" alt="" src="/rawvideo/${encodeURIComponent(cam.camera_id)}.mjpg?t=${Date.now()}" />
    </div>
    <div class="camera-error" hidden></div>
  `;
  armStreamWatchdog(card, cam.camera_id);
  return card;
}

function startSnapshotFallback(card, cameraId) {
  if (card._snapshotTimer) return;
  clearTimeout(card._streamTimer);
  card.dataset.stream = "snapshot";
  const img = card.querySelector("img.cam-stream");
  if (!img) return;
  img.removeAttribute("src");
  const tick = async () => {
    if (state.videoEls.get(cameraId) !== card) return;
    try {
      const res = await fetch(`/snapshot/${encodeURIComponent(cameraId)}.jpg?t=${Date.now()}`, {
        cache: "no-store",
      });
      if (!res.ok) return;
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const previous = img.dataset.blobUrl;
      img.src = url;
      img.dataset.blobUrl = url;
      if (previous) setTimeout(() => URL.revokeObjectURL(previous), 1000);
    } catch (_) {
      // keep retrying at the poll interval
    }
  };
  tick();
  card._snapshotTimer = setInterval(tick, 150);
}

function armStreamWatchdog(card, cameraId) {
  const img = card.querySelector("img.cam-stream");
  if (!img) return;
  card.dataset.retries = "0";
  clearTimeout(card._streamTimer);
  const check = () => {
    if (state.videoEls.get(cameraId) !== card) return;
    if (card.dataset.stream === "snapshot") return;
    if (img.naturalWidth > 0) return;
    const retries = Number(card.dataset.retries || 0);
    if (retries >= 1) {
      startSnapshotFallback(card, cameraId);
      return;
    }
    card.dataset.retries = String(retries + 1);
    img.src = `/rawvideo/${encodeURIComponent(cameraId)}.mjpg?t=${Date.now()}`;
    card._streamTimer = setTimeout(check, 2500);
  };
  card._streamTimer = setTimeout(check, 2000);
}

function dropVideoCard(cameraId) {
  const card = state.videoEls.get(cameraId);
  if (!card) return;
  clearTimeout(card._streamTimer);
  clearInterval(card._snapshotTimer);
  const img = card.querySelector("img.cam-stream");
  if (img) {
    img.src = BLANK_STREAM;
    if (img.dataset.blobUrl) URL.revokeObjectURL(img.dataset.blobUrl);
  }
  card.remove();
  state.videoEls.delete(cameraId);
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

  const selectedIds = new Set(selected.map((cam) => cam.camera_id));

  // Do not rebuild the whole stage on a camera switch: keep the surviving
  // MJPEG connection alive and only start a stream for the newly selected
  // camera. Rebuilding both images was leaking/aborting MJPEG connections and
  // could leave every tile black after a few clicks.
  for (const cameraId of [...state.videoEls.keys()]) {
    if (!selectedIds.has(cameraId)) dropVideoCard(cameraId);
  }

  stage.className = `video-stage count-${selected.length}`;
  state.videoKey = key;

  if (!selected.length) {
    stage.innerHTML = '<div class="empty">Select up to 2 cameras to view tracking video.</div>';
    state.videoEls.clear();
    return;
  }
  for (const empty of stage.querySelectorAll(".empty")) empty.remove();

  for (const cam of selected) {
    let card = state.videoEls.get(cam.camera_id);
    if (!card) {
      card = createVideoCard(cam);
      state.videoEls.set(cam.camera_id, card);
    }
    // appendChild also fixes the top/bottom order after a FIFO replacement.
    stage.appendChild(card);
  }
  updateVideoHeaders(state.cameras);
}

function toggleCamera(cameraId) {
  const index = state.selected.indexOf(cameraId);
  if (index >= 0) {
    state.selected.splice(index, 1);
  } else if (state.selected.length >= 2) {
    // Replace the camera that has been on screen the longest.
    const replaced = state.selected.shift();
    state.selected.push(cameraId);
    showToast(`${replaced} → ${cameraId}`);
  } else {
    state.selected.push(cameraId);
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
      const preferredIds = ["cam_01", "cam_02"];
      const preferred = preferredIds
        .map((id) => cameras.find((cam) => cam.camera_id === id))
        .filter(Boolean);
      if (!preferred.length) preferred.push(...cameras.slice(0, 2));
      state.selected = preferred.map((cam) => cam.camera_id).slice(0, 2);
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
  const batch = state.batchStats;
  setText(
    "m-batch",
    batch && batch.last_batch_size
      ? `${batch.last_batch_size} × ${Number(batch.batch_fps || 0).toFixed(0)}Hz`
      : "–"
  );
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
  state.batchStats = data.batch || null;
  if (data.cameras) renderCameras(data.cameras);
  if (data.tracks) renderTracks(data.tracks);
  if (data.identities) renderIdentities(data.identities, data.identity_stats);
  if (data.metrics) renderMetrics(data.metrics);

  const backends = [...new Set((data.cameras || []).map((cam) => cam.backend).filter(Boolean))];
  const embedder = data.embedder ? ` · embedder: ${data.embedder}` : "";
  const batch = data.batch
    ? ` · batch ${data.batch.last_batch_size}cam ${Number(data.batch.batch_fps || 0).toFixed(1)}Hz ${Number(data.batch.infer_ms || 0).toFixed(1)}ms (${data.batch.device})`
    : "";
  const sync = data.box_sync ? ` · box sync: ${data.box_sync}` : "";
  setText("footer-mode", `backend: ${backends.length ? backends.join(", ") : "-"}${embedder}${batch}${sync}`);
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
}

init();
