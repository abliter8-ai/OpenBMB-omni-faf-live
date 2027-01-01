(() => {
  "use strict";

  const ROLE_PROMPTS = {
    assistant:
      'You are MiniCPM-o running live inside faf live. Keep spoken replies natural, concise, direct, and conversational (1-3 sentences unless asked for detail). Avoid markdown lists or code blocks when speaking aloud. Whenever the user says ask the expert or asks arithmetic, cutting calculations, unit conversions, engineering specs, or coding/debugging questions, your entire first output MUST begin verbatim with [[TOOL:ask_expert {"question": "<the user question>"}]] and nothing before it. Do not solve those calculations yourself; keep answering visual and conversational questions normally while the expert runs in the background.',
    observer:
      "You are a quiet, attentive live observer inside faf live. Stay terse and only speak when something genuinely needs attention or the user asks a question. Use tools silently when possible.",
    helper:
      "You are a sharp hands-free desk and camera helper inside faf live. Give clear step-by-step verbal guidance one step at a time, confirm what matters, and keep answers easy to listen to. Delegate arithmetic, specs, cutting calculations, and coding questions to ask_expert instead of guessing.",
  };

  const state = {
    inCall: false,
    paused: false,
    micMuted: false,
    mediaMode: "none", // "none" | "camera" | "screen"
    facingMode: "environment",
    callState: "idle", // idle | listening | thinking | tool_call | speaking
    avatarId: localStorage.getItem("faf_avatar_id") || "off",
    voiceId: "british-male",
    voices: [],
    duflex: {
      role: "assistant",
      interruption: "instant",
      tools_enabled: true,
      system_prompt: ROLE_PROMPTS.assistant,
    },
    ttsFallback: true,
    ws: null,
    mediaStream: null,
    micStream: null,
    audioCtx: null,
    analyser: null,
    outAnalyser: null,
    micSource: null,
    silentSink: null,
    workletNode: null,
    frameTimer: null,
    recognition: null,
    previewAudio: null,
    previewBtn: null,
    energy: 0,
    smoothEnergy: 0,
    modeMix: 0, // 0 = blue/cyan/lavender live, 1 = violet thinking/tool
    playbackEnd: 0,
    activeSources: [],
    currentAssistantEl: null,
    currentReasoningEl: null,
    assistantBuf: "",
    activeTimerIv: null,
    lastStatus: null,
    pendingDiag: null,
    loggedFirstPcm24: false,
    framesSent: 0,
    audioSent: 0,
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    body: document.body,
    statusPill: $("statusPill"),
    statusText: $("statusText"),
    hostProfileBadge: $("hostProfileBadge"),
    expertToast: $("expertToast"),
    expertToastText: $("expertToastText"),
    expertCancelBtn: $("expertCancelBtn"),
    avatarBtn: $("avatarBtn"),
    avatarBtnLabel: $("avatarBtnLabel"),
    avatarGrid: $("avatarGrid"),
    avatarStage: $("avatarStage"),
    robotCanvas: $("robotCanvas"),
    photoAvatarWrap: $("photoAvatarWrap"),
    photoAvatarImg: $("photoAvatarImg"),
    photoLoopA: $("photoLoopA"),
    photoLoopB: $("photoLoopB"),
    photoAvatarCanvas: $("photoAvatarCanvas"),
    avatarModeBadge: $("avatarModeBadge"),
    voiceBtn: $("voiceBtn"),
    voiceBtnLabel: $("voiceBtnLabel"),
    captionsBtn: $("captionsBtn"),
    settingsBtn: $("settingsBtn"),
    viewfinderWrap: $("viewfinderWrap"),
    liveVideo: $("liveVideo"),
    vfBadgeText: $("vfBadgeText"),
    vfDot: document.querySelector(".vf-dot"),
    flipCamBtn: $("flipCamBtn"),
    voiceStage: $("voiceStage"),
    liveEmblem: $("liveEmblem"),
    voiceBars: Array.from(document.querySelectorAll("#voiceBars .vbar")),
    stateHeadline: $("stateHeadline"),
    stateSub: $("stateSub"),
    floatingCaption: $("floatingCaption"),
    toolToast: $("toolToast"),
    timerToast: $("timerToast"),
    aurora: $("auroraCanvas"),
    captureCanvas: $("captureCanvas"),
    idleRow: $("idleRow"),
    callRow: $("callRow"),
    startBtn: $("startBtn"),
    quickCamBtn: $("quickCamBtn"),
    quickScreenBtn: $("quickScreenBtn"),
    camBtn: $("camBtn"),
    screenBtn: $("screenBtn"),
    micBtn: $("micBtn"),
    micIconOn: $("micIconOn"),
    micIconOff: $("micIconOff"),
    pauseBtn: $("pauseBtn"),
    pauseIcon: $("pauseIcon"),
    playIcon: $("playIcon"),
    endBtn: $("endBtn"),
    transcriptList: $("transcriptList"),
    emptyTranscript: $("emptyTranscript"),
    chatForm: $("chatForm"),
    chatInput: $("chatInput"),
    voiceGrid: $("voiceGrid"),
    voiceCountLabel: $("voiceCountLabel"),
    voiceUploadInput: $("voiceUploadInput"),
    voiceUploadBtn: $("voiceUploadBtn"),
    uploadStatus: $("uploadStatus"),
    toolsToggle: $("toolsToggle"),
    ttsFallbackToggle: $("ttsFallbackToggle"),
    systemPromptInput: $("systemPromptInput"),
    telMode: $("telMode"),
    telModel: $("telModel"),
    telTtft: $("telTtft"),
    telToks: $("telToks"),
    telFrames: $("telFrames"),
    telAudio: $("telAudio"),
  };

  el.systemPromptInput.value = state.duflex.system_prompt;

  // ---------- Sheets ----------
  function openSheet(id) {
    $(id).hidden = false;
  }
  function closeSheet(id) {
    $(id).hidden = true;
  }
  el.avatarBtn.addEventListener("click", () => openSheet("avatarSheet"));
  el.voiceBtn.addEventListener("click", () => openSheet("voiceSheet"));
  el.captionsBtn.addEventListener("click", () => openSheet("captionsSheet"));
  el.settingsBtn.addEventListener("click", () => openSheet("settingsSheet"));
  el.statusPill.addEventListener("click", () => openSheet("settingsSheet"));
  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => closeSheet(btn.dataset.close));
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      ["captionsSheet", "voiceSheet", "avatarSheet", "settingsSheet"].forEach(closeSheet);
    }
  });

  // ---------- State / UI sync ----------
  function setCallState(next, note) {
    state.callState = next;
    el.body.dataset.state = next;
    const labels = {
      idle: ["faf live", "Talk naturally, or show what you’re looking at"],
      listening: ["Listening", state.micMuted ? "Mic muted — type in captions" : "Speak naturally or open your camera"],
      thinking: ["Thinking", "Reasoning over live context"],
      tool_call: ["Working", note || "Running tool"],
      speaking: ["Speaking", "Interrupt anytime to jump in"],
    };
    const [h, s] = labels[next] || labels.idle;
    el.stateHeadline.textContent = state.paused ? "Paused" : h;
    el.stateSub.textContent = state.paused ? "Tap play to resume" : s;
  }

  function updateExpertUI(exp) {
    if (!el.expertToast) return;
    const active = Number(exp?.active || 0);
    const queued = Number(exp?.queued || 0);
    if (active + queued > 0) {
      el.expertToast.hidden = false;
      el.expertToastText.textContent = queued > 0 ? `Expert working (${active} + ${queued} queued)` : "Expert working…";
      el.expertCancelBtn.dataset.callId = exp?.items?.[0]?.id || "";
    } else {
      el.expertToast.hidden = true;
      el.expertCancelBtn.dataset.callId = "";
    }
  }
  if (el.expertCancelBtn) {
    el.expertCancelBtn.addEventListener("click", () => {
      wsSend({ type: "expert.cancel", id: el.expertCancelBtn.dataset.callId || "" });
    });
  }

  function updateStatusUI(st) {
    state.lastStatus = st;
    if (el.hostProfileBadge && (st.host_label || st.assistant_profile)) {
      const fullHost = String(st.host_label || "").trim();
      const shortHost = fullHost.replace(/\s*\([^)]*\)\s*/g, "").trim() || fullHost;
      const fullLbl = [fullHost, st.assistant_profile].filter(Boolean).join(" · ");
      const shortLbl = [shortHost, st.assistant_profile].filter(Boolean).join(" · ");
      el.hostProfileBadge.textContent = shortLbl;
      el.hostProfileBadge.title = fullLbl;
      el.hostProfileBadge.hidden = !shortLbl;
      document.title = `faf live — ${fullLbl}`;
    }
    if (st.expert) updateExpertUI(st.expert);
    if (st.backend_online) {
      el.statusPill.classList.add("is-online");
      const speed = st.telemetry?.last_tok_s ? ` · ${st.telemetry.last_tok_s} tok/s` : "";
      el.statusText.textContent = `${st.model_id || "faf-server"}${speed}`;
    } else {
      el.statusPill.classList.remove("is-online");
      el.statusText.textContent = "Standby";
    }
    el.telMode.textContent = st.mode || "preview";
    el.telModel.textContent = st.expert_model ? `${st.model_id || "omni"} / ${st.expert_model}` : (st.model_id || "Waiting for model");
    if (st.telemetry) {
      el.telTtft.textContent = st.telemetry.last_ttft_ms != null ? `${st.telemetry.last_ttft_ms} ms` : "—";
      el.telToks.textContent = st.telemetry.last_tok_s != null ? `${st.telemetry.last_tok_s} tok/s` : "—";
    }
    if (avatarCtrl) {
      avatarCtrl.setServerStatus(st.avatar_live, st.avatar_engine);
    }
  }

  function showFloatingCaption(text) {
    if (!text) {
      el.floatingCaption.hidden = true;
      return;
    }
    el.floatingCaption.hidden = false;
    el.floatingCaption.textContent = text.length > 220 ? "…" + text.slice(-220) : text;
  }

  function appendTranscript(cls, text) {
    if (el.emptyTranscript) el.emptyTranscript.hidden = true;
    const div = document.createElement("div");
    div.className = `msg ${cls}`;
    div.textContent = text;
    el.transcriptList.appendChild(div);
    el.transcriptList.scrollTop = el.transcriptList.scrollHeight;
    return div;
  }

  function flashToolToast(text) {
    el.toolToast.textContent = text;
    el.toolToast.hidden = false;
    clearTimeout(flashToolToast._t);
    flashToolToast._t = setTimeout(() => { el.toolToast.hidden = true; }, 3200);
  }

  function startClientTimer(seconds, label) {
    clearInterval(state.activeTimerIv);
    let left = seconds;
    const render = () => {
      const m = Math.floor(left / 60);
      const s = left % 60;
      el.timerToast.textContent = `${label} · ${m}:${String(s).padStart(2, "0")}`;
      el.timerToast.hidden = false;
    };
    render();
    state.activeTimerIv = setInterval(() => {
      left -= 1;
      if (left <= 0) {
        clearInterval(state.activeTimerIv);
        el.timerToast.textContent = `${label} · Done`;
        setTimeout(() => { el.timerToast.hidden = true; }, 4000);
      } else {
        render();
      }
    }, 1000);
  }

  // ---------- Voices ----------
  async function loadVoices() {
    try {
      const r = await fetch("/api/voices");
      const data = await r.json();
      state.voices = data.voices || [];
      el.voiceCountLabel.textContent = String(state.voices.length);
      if (!state.voices.some((v) => v.id === state.voiceId) && state.voices.length) {
        state.voiceId = state.voices[0].id;
      }
      renderVoices();
    } catch (_) {}
  }

  function renderVoices() {
    el.voiceGrid.innerHTML = "";
    const cur = state.voices.find((v) => v.id === state.voiceId);
    el.voiceBtnLabel.textContent = cur ? cur.label : state.voiceId;
    for (const v of state.voices) {
      const card = document.createElement("div");
      card.className = "voice-card" + (v.id === state.voiceId ? " is-selected" : "");
      card.innerHTML = `
        <div class="voice-info">
          <div class="voice-name">${v.label}</div>
          <div class="voice-lang">${v.language}${v.prebaked_cache_ready ? " · cached" : ""}</div>
        </div>
        <button class="voice-play-btn" type="button" aria-label="Preview ${v.label}">▶</button>
      `;
      card.addEventListener("click", () => {
        state.voiceId = v.id;
        renderVoices();
        wsSend({ type: "voice.select", voice_id: v.id });
      });
      const playBtn = card.querySelector(".voice-play-btn");
      playBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        previewVoice(v.preview_url, playBtn);
      });
      el.voiceGrid.appendChild(card);
    }
  }

  function previewVoice(url, btn) {
    if (state.previewAudio) {
      state.previewAudio.pause();
      if (state.previewBtn) {
        state.previewBtn.classList.remove("is-playing");
        state.previewBtn.textContent = "▶";
      }
      if (state.previewBtn === btn) {
        state.previewAudio = null;
        state.previewBtn = null;
        return;
      }
    }
    const audio = new Audio(url);
    state.previewAudio = audio;
    state.previewBtn = btn;
    btn.classList.add("is-playing");
    btn.textContent = "■";
    audio.onended = audio.onerror = () => {
      btn.classList.remove("is-playing");
      btn.textContent = "▶";
      state.previewAudio = null;
      state.previewBtn = null;
    };
    audio.play().catch(() => {});
  }

  el.voiceUploadBtn.addEventListener("click", () => el.voiceUploadInput.click());
  el.voiceUploadInput.addEventListener("change", async () => {
    const file = el.voiceUploadInput.files?.[0];
    if (!file) return;
    el.uploadStatus.textContent = "Uploading…";
    const fd = new FormData();
    fd.append("file", file);
    try {
      const r = await fetch(`/api/voices/upload?name=${encodeURIComponent(file.name.replace(/\.[^.]+$/, ""))}`, {
        method: "POST",
        body: fd,
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Upload failed");
      state.voiceId = data.voice.id;
      el.uploadStatus.textContent = `Added ${data.voice.label}`;
      await loadVoices();
    } catch (e) {
      el.uploadStatus.textContent = e.message;
    }
    el.voiceUploadInput.value = "";
  });

  // ---------- DuFlex settings ----------
  document.querySelectorAll("#roleRow .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#roleRow .seg-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      state.duflex.role = btn.dataset.role;
      state.duflex.system_prompt = ROLE_PROMPTS[btn.dataset.role] || ROLE_PROMPTS.assistant;
      el.systemPromptInput.value = state.duflex.system_prompt;
      wsSend({ type: "duflex.update", duflex: state.duflex });
    });
  });

  document.querySelectorAll("#interruptRow .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#interruptRow .seg-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      state.duflex.interruption = btn.dataset.interrupt;
      wsSend({ type: "duflex.update", duflex: state.duflex });
    });
  });

  el.toolsToggle.addEventListener("change", () => {
    state.duflex.tools_enabled = el.toolsToggle.checked;
    wsSend({ type: "duflex.update", duflex: state.duflex });
  });
  el.ttsFallbackToggle.addEventListener("change", () => {
    state.ttsFallback = el.ttsFallbackToggle.checked;
    if (!state.ttsFallback) stopSpeech();
  });
  el.systemPromptInput.addEventListener("change", () => {
    state.duflex.system_prompt = el.systemPromptInput.value;
    wsSend({ type: "duflex.update", duflex: state.duflex });
  });

  // ---------- WebSocket ----------
  function wsSend(obj) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(obj));
    }
  }

  function connectWs() {
    if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) {
      return Promise.resolve();
    }
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    return new Promise((resolve) => {
      const ws = new WebSocket(`${proto}//${location.host}/ws/live`);
      state.ws = ws;
      ws.onopen = () => resolve();
      ws.onerror = () => resolve();
      ws.onclose = () => {
        if (state.inCall) {
          setTimeout(() => { if (state.inCall) connectWs(); }, 1500);
        }
      };
      ws.onmessage = (ev) => {
        let msg;
        try { msg = JSON.parse(ev.data); } catch (_) { return; }
        handleWsMessage(msg);
      };
    });
  }

  function handleWsMessage(msg) {
    if (msg.type === "status") {
      updateStatusUI(msg);
    } else if (msg.type === "state") {
      setCallState(msg.state);
      if (msg.reason === "barge_in") {
        stopSpeech();
        flushAudioPlayback();
      }
    } else if (msg.type === "transcript.delta") {
      if (msg.reasoning) {
        if (!state.currentReasoningEl) state.currentReasoningEl = appendTranscript("reasoning", "");
        state.currentReasoningEl.textContent += msg.text;
      } else {
        if (!state.currentAssistantEl) {
          state.currentAssistantEl = appendTranscript("assistant", "");
          state.assistantBuf = "";
        }
        state.assistantBuf += msg.text;
        state.currentAssistantEl.textContent = state.assistantBuf;
        showFloatingCaption(state.assistantBuf);
      }
      el.transcriptList.scrollTop = el.transcriptList.scrollHeight;
    } else if (msg.type === "transcript.done") {
      if (msg.role === "user") {
        appendTranscript("user", msg.text);
        showFloatingCaption(`You: ${msg.text}`);
        state.currentAssistantEl = null;
        state.currentReasoningEl = null;
      } else {
        if (!state.currentAssistantEl && msg.text) {
          appendTranscript("assistant", msg.text);
        }
        state.currentAssistantEl = null;
        state.currentReasoningEl = null;
        if (msg.ttft_ms != null) el.telTtft.textContent = `${msg.ttft_ms} ms`;
        if (msg.tok_s != null) el.telToks.textContent = `${msg.tok_s} tok/s`;
        if (msg.text && state.ttsFallback && !state.lastStatus?.token2wav_live && !state.paused) {
          speakFallback(msg.text);
        }
      }
    } else if (msg.type === "expert.status" || msg.type === "expert.cancelled") {
      if (msg.expert) updateExpertUI(msg.expert);
      if (msg.type === "expert.cancelled") appendTranscript("tool", `✕ expert cancelled (${msg.id || "*"})`);
    } else if (msg.type === "tool.call") {
      const tag = msg.async ? ` [async:${msg.status || "queued"}]` : "";
      appendTranscript("tool", `⚙ ${msg.name}${tag}(${JSON.stringify(msg.arguments || {})})`);
      if (!msg.async) flashToolToast(`Tool · ${msg.name}`);
    } else if (msg.type === "tool.result") {
      appendTranscript("tool", `✓ ${msg.name} → ${JSON.stringify(msg.result)}`);
      if (msg.result?.client_action === "start_timer") {
        startClientTimer(msg.result.seconds, msg.result.label);
      }
    } else if (msg.type === "audio.pcm24") {
      playPcm24Base64(msg.data, msg.sr || 24000);
    } else if (msg.type === "avatar.frame") {
      if (avatarCtrl) avatarCtrl.pushFrame(msg.data, msg.ts);
    } else if (msg.type === "error") {
      appendTranscript("tool", `⚠ ${msg.message}`);
      showFloatingCaption(`Error: ${msg.message}`);
    }
  }

  // ---------- Audio capture + playback + barge-in ----------
  function bytesToBase64(buf) {
    const bytes = new Uint8Array(buf);
    let bin = "";
    const step = 0x4000;
    for (let i = 0; i < bytes.length; i += step) {
      bin += String.fromCharCode(...bytes.subarray(i, i + step));
    }
    return btoa(bin);
  }

  function playPcm24Base64(b64, sr) {
    if (!state.audioCtx) return;
    if (state.audioCtx.state === "suspended" || state.audioCtx.state === "interrupted") {
      state.audioCtx.resume().catch(() => {});
    }
    const raw = atob(b64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const i16 = new Int16Array(bytes.buffer);
    const n = i16.length;
    if (!n) return;
    let peak = 0;
    const f32 = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const v = i16[i] / 32768;
      f32[i] = v;
      const av = v < 0 ? -v : v;
      if (av > peak) peak = av;
    }
    if (!state.loggedFirstPcm24) {
      state.loggedFirstPcm24 = true;
      wsSend({
        type: "audio.diag",
        event: "first_pcm24",
        ctx_state: state.audioCtx.state,
        sr: state.audioCtx.sampleRate,
        in_sr: sr,
        n,
        peak: Number(peak.toFixed(4)),
        audio_session: navigator.audioSession?.type || null,
      });
    }

    // Token2Wav's causal HiFT vocoder is phase-continuous across contiguous chunks:
    // ONLY apply a gentle 5ms fade-in when starting fresh after silence (never zero-clamp contiguous seams!)
    const now = state.audioCtx.currentTime;
    const contiguous = state.playbackEnd > now + 0.005;
    if (!contiguous) {
      const ramp = Math.min(120, Math.floor(n / 8));
      for (let i = 0; i < ramp; i++) {
        f32[i] *= 0.5 * (1 - Math.cos((Math.PI * i) / ramp));
      }
    }

    const ab = state.audioCtx.createBuffer(1, n, sr);
    ab.copyToChannel(f32, 0);
    const src = state.audioCtx.createBufferSource();
    src.buffer = ab;
    if (!state.outAnalyser) {
      state.outAnalyser = state.audioCtx.createAnalyser();
      state.outAnalyser.fftSize = 128;
      state.outAnalyser.smoothingTimeConstant = 0.45;
      state.outAnalyser.connect(state.audioCtx.destination);
    }
    src.connect(state.outAnalyser);
    // 100ms initial turn jitter cushion (native HIP ticks finish in ~600-750ms < 1000ms)
    const at = contiguous ? state.playbackEnd : now + 0.10;
    src.start(at);
    state.playbackEnd = at + ab.duration;
    const wasIdle = state.activeSources.length === 0;
    state.activeSources.push(src);
    if (wasIdle) {
      wsSend({ type: "playback.state", playing: true, remaining_ms: Math.round((state.playbackEnd - now) * 1000) });
    }
    src.onended = () => {
      state.activeSources = state.activeSources.filter((s) => s !== src);
      if (state.activeSources.length === 0) {
        wsSend({ type: "playback.state", playing: false, remaining_ms: 0 });
      }
    };
  }

  function flushAudioPlayback() {
    for (const s of state.activeSources) {
      try { s.stop(); } catch (_) {}
    }
    state.activeSources = [];
    state.playbackEnd = 0;
    wsSend({ type: "playback.state", playing: false, remaining_ms: 0 });
    if (avatarCtrl) avatarCtrl.clearFrames();
  }

  function speakFallback(text) {
    if (!("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.04;
    u.onstart = () => setCallState("speaking");
    u.onend = () => {
      if (state.inCall && state.callState === "speaking") setCallState("listening");
    };
    window.speechSynthesis.speak(u);
  }

  function stopSpeech() {
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  }

  function ensureAudioContext() {
    if (!state.audioCtx || state.audioCtx.state === "closed") {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) {
        // Explicit 48 kHz avoids WebKit bug #274507 (44.1 kHz AudioWorklet distortion on iOS Safari)
        try {
          state.audioCtx = new AC({ sampleRate: 48000 });
        } catch (_) {
          state.audioCtx = new AC();
        }
        state.audioCtx.onstatechange = () => {
          const st = state.audioCtx?.state || "none";
          if (state.ws && state.ws.readyState === WebSocket.OPEN) {
            wsSend({
              type: "audio.diag",
              event: "ctx_state",
              ctx_state: st,
              audio_session: navigator.audioSession?.type || null,
            });
          }
          if (state.inCall && !state.paused && (st === "suspended" || st === "interrupted")) {
            state.audioCtx.resume().catch(() => {});
          }
        };
      }
    }
    if (state.audioCtx && (state.audioCtx.state === "suspended" || state.audioCtx.state === "interrupted")) {
      state.audioCtx.resume().catch(() => {});
    }
    return state.audioCtx;
  }

  async function startAudio() {
    if (!navigator.mediaDevices?.getUserMedia) {
      state.micMuted = true;
      syncControlButtons();
      showFloatingCaption("Mic unavailable — open this HTTPS link in Safari or Chrome");
      return;
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: { ideal: 48000 },
          channelCount: { ideal: 1 },
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (err) {
      if (err?.name === "OverconstrainedError") {
        try {
          stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        } catch (err2) {
          err = err2;
        }
      }
      if (!stream) {
        console.error("[faf live] getUserMedia failed:", err);
        state.micMuted = true;
        syncControlButtons();
        const name = err?.name || "Permission denied";
        if (name === "NotAllowedError") {
          showFloatingCaption("Mic blocked — allow Microphone in Safari/site settings, or open outside an in-app browser");
        } else {
          showFloatingCaption(`Mic error: ${name}`);
        }
        const diag = {
          type: "audio.diag",
          event: "gum_error",
          err_name: name,
          err_msg: String(err?.message || "").slice(0, 80),
          secure: !!window.isSecureContext,
          audio_session: navigator.audioSession?.type || null,
          ua: (navigator.userAgent || "").slice(0, 110),
        };
        if (state.ws && state.ws.readyState === WebSocket.OPEN) {
          wsSend(diag);
        } else {
          state.pendingDiag = diag;
        }
        return;
      }
    }

    // Switch iOS WebKit audioSession only AFTER getUserMedia succeeds;
    // setting play-and-record beforehand can trigger NotAllowedError without a prompt.
    if (navigator.audioSession && "type" in navigator.audioSession) {
      try { navigator.audioSession.type = "play-and-record"; } catch (_) {}
    }

    try {
      state.micStream = stream;
      const ctx = ensureAudioContext();
      if (ctx.state === "suspended" || ctx.state === "interrupted") {
        await ctx.resume();
      }
      // Retain strong references so WebKit does not GC capture nodes mid-session
      const src = ctx.createMediaStreamSource(stream);
      state.micSource = src;
      state.analyser = ctx.createAnalyser();
      state.analyser.fftSize = 256;
      src.connect(state.analyser);

      let loudStreak = 0;
      let zeroStreak = 0;
      let everHeardAudio = false;
      let warnedDeadMic = false;
      const track = stream.getAudioTracks()[0] || null;
      if (track) track.enabled = true;
      const handlePcmChunk = (pcmBuf, rms) => {
        if (!state.micMuted && !state.paused) {
          if (rms < 0.00005) {
            zeroStreak += 1;
            if (!everHeardAudio && zeroStreak === 50 && !warnedDeadMic) {
              warnedDeadMic = true;
              showFloatingCaption("No mic audio detected — check microphone input/permission");
              wsSend({
                type: "audio.diag",
                event: "dead_mic",
                ctx_state: ctx.state,
                sr: ctx.sampleRate,
                track_muted: track ? track.muted : null,
                track_ready: track ? track.readyState : null,
                track_label: track ? (track.label || "").slice(0, 60) : "",
              });
            }
          } else {
            everHeardAudio = true;
            zeroStreak = 0;
            if (warnedDeadMic) {
              warnedDeadMic = false;
              showFloatingCaption("");
            }
          }
          state.energy = Math.min(1, rms * 6.5);
          if (state.duflex.interruption === "instant" && state.callState === "speaking" && rms > 0.18) {
            loudStreak += 1;
            if (loudStreak >= 2) {
              loudStreak = 0;
              stopSpeech();
              flushAudioPlayback();
              wsSend({ type: "barge_in" });
            }
          } else {
            loudStreak = 0;
          }
          state.audioSent += 1;
          el.telAudio.textContent = String(state.audioSent);
          wsSend({ type: "audio.pcm16", sr: 16000, data: bytesToBase64(pcmBuf) });
        }
      };

      // Silent sink keeps WebKit/iOS Safari pulling the capture node every render quantum
      const silentSink = ctx.createGain();
      silentSink.gain.value = 0;
      silentSink.connect(ctx.destination);
      state.silentSink = silentSink;

      let workletOk = false;
      if (ctx.audioWorklet) {
        try {
          await ctx.audioWorklet.addModule("/static/audio-worklet.js?v=6");
          const node = new AudioWorkletNode(ctx, "faf-pcm-capture", {
            processorOptions: { ctxSampleRate: ctx.sampleRate },
          });
          node.port.onmessage = (ev) => {
            if (ev.data?.type === "meta") {
              wsSend({
                type: "audio.diag",
                event: "worklet_meta",
                ctx_sr: ctx.sampleRate,
                worklet_sr: ev.data.worklet_sr,
                block_len: ev.data.block_len,
              });
              return;
            }
            handlePcmChunk(ev.data.pcm, ev.data.rms);
          };
          src.connect(node);
          node.connect(silentSink);
          state.workletNode = node;
          workletOk = true;
        } catch (wErr) {
          console.warn("[faf live] AudioWorklet unavailable, falling back to ScriptProcessor:", wErr);
        }
      }

      if (!workletOk && ctx.createScriptProcessor) {
        const proc = ctx.createScriptProcessor(4096, 1, 1);
        let phase = 0;
        let outBuf = new Int16Array(1600);
        let outPos = 0;
        let rmsSum = 0;
        let rmsCount = 0;
        proc.onaudioprocess = (ev) => {
          const inSr = ev.inputBuffer.sampleRate || ctx.sampleRate || 48000;
          const ratio = inSr / 16000;
          const ch = ev.inputBuffer.getChannelData(0);
          for (let i = 0; i < ch.length; i++) {
            const v = Number.isFinite(ch[i]) ? ch[i] : 0;
            rmsSum += v * v;
          }
          rmsCount += ch.length;
          let pos = phase;
          while (pos < ch.length) {
            const s0 = Math.floor(pos);
            const s1 = Math.min(ch.length, Math.max(s0 + 1, Math.floor(pos + ratio)));
            let acc = 0;
            for (let j = s0; j < s1; j++) acc += Number.isFinite(ch[j]) ? ch[j] : 0;
            const s = Math.max(-1, Math.min(1, acc / (s1 - s0)));
            outBuf[outPos++] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
            pos += ratio;
            if (outPos >= 1600) {
              const rms = Math.sqrt(rmsSum / Math.max(1, rmsCount));
              rmsSum = 0;
              rmsCount = 0;
              const payload = outBuf;
              outBuf = new Int16Array(1600);
              outPos = 0;
              handlePcmChunk(payload.buffer, rms);
            }
          }
          phase = pos - ch.length;
        };
        src.connect(proc);
        proc.connect(silentSink);
        state.workletNode = proc;
      }

      const diagMsg = {
        type: "audio.diag",
        event: "init",
        ctx_state: ctx.state,
        sr: ctx.sampleRate,
        worklet: workletOk,
        audio_session: navigator.audioSession?.type || null,
        track_muted: track ? track.muted : null,
        track_ready: track ? track.readyState : null,
        track_label: track ? (track.label || "").slice(0, 60) : "",
        track_settings: track && track.getSettings ? track.getSettings() : null,
        ua: (navigator.userAgent || "").slice(0, 90),
      };
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        wsSend(diagMsg);
      } else {
        setTimeout(() => wsSend(diagMsg), 800);
      }

      // Only run browser SpeechRecognition when backend lacks native audio duplex
      if (!state.lastStatus?.audio_duplex_supported) {
        startSpeechRecognition();
      }
    } catch (err) {
      console.error("[faf live] audio graph init failed:", err);
      showFloatingCaption(`Audio init error: ${err?.name || err?.message || "unknown"}`);
    }
  }

  function stopAudio() {
    stopSpeech();
    flushAudioPlayback();
    if (state.recognition) {
      try { state.recognition.stop(); } catch (_) {}
      state.recognition = null;
    }
    if (state.workletNode) {
      try { state.workletNode.disconnect(); } catch (_) {}
      state.workletNode = null;
    }
    if (state.micSource) {
      try { state.micSource.disconnect(); } catch (_) {}
      state.micSource = null;
    }
    if (state.silentSink) {
      try { state.silentSink.disconnect(); } catch (_) {}
      state.silentSink = null;
    }
    if (state.audioCtx) {
      try { state.audioCtx.onstatechange = null; state.audioCtx.close(); } catch (_) {}
      state.audioCtx = null;
    }
    if (state.micStream) {
      state.micStream.getTracks().forEach((t) => t.stop());
      state.micStream = null;
    }
    if (navigator.audioSession && "type" in navigator.audioSession) {
      try { navigator.audioSession.type = "auto"; } catch (_) {}
    }
    state.analyser = null;
    state.energy = 0;
  }

  function startSpeechRecognition() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) return;
    const rec = new SR();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = "en-US";
    rec.onresult = (ev) => {
      if (state.micMuted || state.paused || !state.inCall) return;
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        const res = ev.results[i];
        const transcript = (res[0]?.transcript || "").trim();
        if (!transcript) continue;
        if (res.isFinal) {
          if (state.callState === "speaking" && state.duflex.interruption === "instant") {
            stopSpeech();
            flushAudioPlayback();
          }
          wsSend({ type: "user.utterance", text: transcript, has_frame: state.mediaMode !== "none" });
        } else {
          showFloatingCaption(`You: ${transcript}`);
        }
      }
    };
    rec.onend = () => {
      if (state.inCall && !state.paused && state.recognition === rec) {
        try { rec.start(); } catch (_) {}
      }
    };
    rec.onerror = () => {};
    try {
      rec.start();
      state.recognition = rec;
    } catch (_) {}
  }

  // ---------- Camera / Screen Share + 1 FPS Frame Sampler ----------
  async function startVideo(mode) {
    stopVideo();
    if (!navigator.mediaDevices) return;
    try {
      let stream;
      if (mode === "camera") {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: state.facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
      } else {
        stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
        stream.getVideoTracks()[0].addEventListener("ended", () => stopVideo());
      }
      state.mediaStream = stream;
      state.mediaMode = mode;
      el.body.dataset.media = mode;
      el.liveVideo.srcObject = stream;
      el.viewfinderWrap.hidden = false;
      el.voiceStage.hidden = true;
      el.flipCamBtn.hidden = mode !== "camera";
      el.vfBadgeText.textContent = mode === "camera" ? "LIVE · 1 FPS" : "SCREEN · 1 FPS";
      startFrameSampler();
      syncControlButtons();
    } catch (_) {
      stopVideo();
    }
  }

  function stopVideo() {
    clearInterval(state.frameTimer);
    state.frameTimer = null;
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
    el.liveVideo.srcObject = null;
    state.mediaMode = "none";
    el.body.dataset.media = "none";
    el.viewfinderWrap.hidden = true;
    el.voiceStage.hidden = false;
    syncControlButtons();
  }

  function startFrameSampler() {
    clearInterval(state.frameTimer);
    state.frameTimer = setInterval(() => {
      if (!state.inCall || state.paused || state.mediaMode === "none") return;
      const v = el.liveVideo;
      if (!v.videoWidth || !v.videoHeight) return;
      const maxW = 640;
      const scale = Math.min(1, maxW / v.videoWidth);
      const w = Math.round(v.videoWidth * scale);
      const h = Math.round(v.videoHeight * scale);
      el.captureCanvas.width = w;
      el.captureCanvas.height = h;
      el.captureCanvas.getContext("2d").drawImage(v, 0, 0, w, h);
      const dataUrl = el.captureCanvas.toDataURL("image/jpeg", 0.72);
      const b64 = dataUrl.split(",")[1];
      if (!b64) return;
      state.framesSent += 1;
      el.telFrames.textContent = String(state.framesSent);
      el.vfDot.classList.add("pulse");
      setTimeout(() => el.vfDot.classList.remove("pulse"), 180);
      wsSend({ type: "frame.jpeg", ts: Date.now(), width: w, height: h, data: b64 });
    }, 1000);
  }

  function syncControlButtons() {
    const camOn = state.mediaMode === "camera";
    const scrOn = state.mediaMode === "screen";
    el.camBtn.setAttribute("aria-pressed", String(camOn));
    el.camBtn.classList.toggle("is-active-white", camOn);
    el.screenBtn.setAttribute("aria-pressed", String(scrOn));
    el.screenBtn.classList.toggle("is-active-white", scrOn);
    el.micBtn.setAttribute("aria-pressed", String(!state.micMuted));
    el.micBtn.classList.toggle("is-muted", state.micMuted);
    el.micIconOn.hidden = state.micMuted;
    el.micIconOff.hidden = !state.micMuted;
    el.pauseBtn.setAttribute("aria-pressed", String(state.paused));
    el.pauseBtn.classList.toggle("is-active-white", state.paused);
    el.pauseIcon.hidden = state.paused;
    el.playIcon.hidden = !state.paused;
  }

  // ---------- Call lifecycle ----------
  async function startCall(initialMedia = "none") {
    state.inCall = true;
    state.paused = false;
    state.micMuted = false;
    state.loggedFirstPcm24 = false;
    el.body.dataset.inCall = "true";
    el.idleRow.hidden = true;
    el.callRow.hidden = false;
    // Request mic FIRST inside the synchronous tap gesture (before AudioContext & WS)
    // so iOS WebKit enters PlayAndRecord cleanly without interrupting AudioContext.
    const audioPromise = startAudio();
    await connectWs();
    wsSend({
      type: "session.start",
      voice_id: state.voiceId,
      avatar_id: state.avatarId,
      duflex: state.duflex,
      video_enabled: initialMedia !== "none",
    });
    if (state.pendingDiag) {
      wsSend(state.pendingDiag);
      state.pendingDiag = null;
    }
    await audioPromise;
    if (initialMedia !== "none") {
      await startVideo(initialMedia);
    }
    setCallState("listening");
    syncControlButtons();
  }

  function endCall() {
    state.inCall = false;
    state.paused = false;
    el.body.dataset.inCall = "false";
    el.idleRow.hidden = false;
    el.callRow.hidden = true;
    showFloatingCaption("");
    wsSend({ type: "session.stop" });
    stopVideo();
    stopAudio();
    setCallState("idle");
    syncControlButtons();
  }

  el.startBtn.addEventListener("click", () => startCall("none"));
  el.quickCamBtn.addEventListener("click", () => startCall("camera"));
  el.quickScreenBtn.addEventListener("click", () => startCall("screen"));
  el.endBtn.addEventListener("click", endCall);
  el.camBtn.addEventListener("click", () => {
    if (state.mediaMode === "camera") stopVideo();
    else startVideo("camera");
  });
  el.screenBtn.addEventListener("click", () => {
    if (state.mediaMode === "screen") stopVideo();
    else startVideo("screen");
  });
  el.flipCamBtn.addEventListener("click", () => {
    state.facingMode = state.facingMode === "environment" ? "user" : "environment";
    if (state.mediaMode === "camera") startVideo("camera");
  });
  el.micBtn.addEventListener("click", async () => {
    if (!state.micStream && state.inCall && state.micMuted) {
      state.micMuted = false;
      syncControlButtons();
      await startAudio();
      wsSend({ type: "mic.state", muted: state.micMuted, paused: state.paused });
      syncControlButtons();
      setCallState(state.callState);
      return;
    }
    state.micMuted = !state.micMuted;
    wsSend({ type: "mic.state", muted: state.micMuted, paused: state.paused });
    syncControlButtons();
    setCallState(state.callState);
  });
  el.pauseBtn.addEventListener("click", () => {
    state.paused = !state.paused;
    if (state.paused) stopSpeech();
    wsSend({ type: "mic.state", muted: state.micMuted, paused: state.paused });
    syncControlButtons();
    setCallState(state.callState);
  });

  el.chatForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const text = el.chatInput.value.trim();
    if (!text) return;
    el.chatInput.value = "";
    if (!state.inCall) await startCall("none");
    wsSend({ type: "user.utterance", text, has_frame: state.mediaMode !== "none" });
  });

  // ---------- Full-Bleed WebGL Volumetric Gemini Live Aurora Shader ----------
  const freqBins = new Uint8Array(64);
  let gl = null;
  let glProg = null;
  let uTime, uRes, uEnergy, uThink;
  let ctx2d = null;

  function initAuroraRenderer() {
    gl = el.aurora.getContext("webgl", { alpha: true, antialias: false, premultipliedAlpha: true });
    if (gl) {
      const vsSrc = `
        attribute vec2 aPos;
        varying vec2 vUv;
        void main() {
          vUv = aPos * 0.5 + 0.5;
          gl_Position = vec4(aPos, 0.0, 1.0);
        }
      `;
      const fsSrc = `
        precision highp float;
        varying vec2 vUv;
        uniform float uTime;
        uniform vec2 uRes;
        uniform float uEnergy;
        uniform float uThink;

        float wave(float x, float freq, float speed, float phase) {
          return sin(x * freq + uTime * speed + phase);
        }

        void main() {
          vec2 uv = vUv;
          float aspect = uRes.x / max(uRes.y, 1.0);
          float x = uv.x;
          float y = uv.y; // 0 at bottom, 1 at top

          // Smooth silk horizon profile along bottom edge
          float e = uEnergy;
          float w1 = wave(x, 3.1, 0.72, 0.4) * (0.045 + e * 0.06);
          float w2 = wave(x, 6.2, -0.95, 2.1) * (0.022 + e * 0.036);
          float w3 = wave(x, 10.5, 1.35, 4.0) * (0.010 + e * 0.020);
          float horizon = 0.085 + e * 0.125 + w1 + w2 + w3;

          // Broad atmospheric bloom rising smoothly up the dark canvas
          float dBroad = max(0.0, y - horizon * 0.65);
          float broad = exp(-dBroad * (4.1 - e * 1.15)) * (0.58 + e * 0.34);

          // Core silky ribbon along bottom edge
          float dCore = abs(y - (horizon * 0.58));
          float core = exp(-dCore * dCore * (85.0 - e * 24.0)) * (0.72 + e * 0.32);

          // Luminous pearlescent silk crest (matches Gemini Live white-cyan highlight)
          float crestH = horizon * 0.62 + wave(x, 4.4, 1.15, 1.3) * (0.018 + e * 0.025);
          float dCrest = abs(y - crestH);
          float crest = exp(-dCrest * dCrest * (260.0 - e * 70.0)) * (0.42 + e * 0.45);

          // Secondary soft lavender ribbon sweeping from the right
          float rightFlow = smoothstep(0.28, 0.96, x + 0.12 * sin(uTime * 0.45));
          float dRight = abs(y - (horizon * 0.74 + 0.025 * sin(x * 5.0 - uTime * 0.9)));
          float rightRibbon = exp(-dRight * dRight * 140.0) * rightFlow * (0.48 + e * 0.3);

          // Left-to-right faf spectral gradient: deep magenta-rose -> signature sakura pink -> blush -> orchid lavender
          vec3 cRose   = vec3(0.88, 0.28, 0.54);
          vec3 cPink   = vec3(0.96, 0.52, 0.68);
          vec3 cOrchid = vec3(0.79, 0.62, 0.96);
          vec3 cBlush  = vec3(0.98, 0.76, 0.85);

          float shift = 0.07 * sin(uTime * 0.35);
          vec3 liveCol = mix(cRose, cPink, smoothstep(0.02, 0.42, x + shift));
          liveCol = mix(liveCol, cOrchid, smoothstep(0.42, 0.78, x + shift));
          liveCol = mix(liveCol, cBlush, smoothstep(0.74, 1.00, x + shift));

          // Thinking / tool-call palette leans richer orchid-violet -> sakura rose -> warm peach
          vec3 thinkCol = mix(vec3(0.56, 0.30, 0.94), vec3(0.86, 0.56, 0.96), smoothstep(0.0, 0.55, x));
          thinkCol = mix(thinkCol, vec3(0.96, 0.54, 0.68), smoothstep(0.55, 1.0, x));

          vec3 baseCol = mix(liveCol, thinkCol, uThink);

          // Compose volumetric light with luminous blush-white silk crest
          vec3 col = baseCol * (broad * 0.68 + core * 0.95);
          col += mix(cOrchid, cBlush, 0.55) * rightRibbon * 0.55;
          col += vec3(1.00, 0.92, 0.96) * crest * (0.55 + 0.35 * sin(x * 3.5 + uTime * 0.8));

          // Ultra-soft fade near top half so stage stays obsidian black
          float topFade = 1.0 - smoothstep(0.36, 0.78, y);
          col *= topFade;

          // Gentle bottom edge boost for seamless full-bleed glow
          float floorGlow = exp(-y * 12.0) * (0.28 + e * 0.18);
          col += baseCol * floorGlow;

          float alpha = clamp(max(max(col.r, col.g), col.b) * 1.15, 0.0, 1.0);
          gl_FragColor = vec4(col, alpha);
        }
      `;

      const compile = (type, src) => {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        return gl.getShaderParameter(sh, gl.COMPILE_STATUS) ? sh : null;
      };
      const vs = compile(gl.VERTEX_SHADER, vsSrc);
      const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
      if (vs && fs) {
        glProg = gl.createProgram();
        gl.attachShader(glProg, vs);
        gl.attachShader(glProg, fs);
        gl.linkProgram(glProg);
        if (gl.getProgramParameter(glProg, gl.LINK_STATUS)) {
          gl.useProgram(glProg);
          const buf = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, buf);
          gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
          const loc = gl.getAttribLocation(glProg, "aPos");
          gl.enableVertexAttribArray(loc);
          gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
          uTime = gl.getUniformLocation(glProg, "uTime");
          uRes = gl.getUniformLocation(glProg, "uRes");
          uEnergy = gl.getUniformLocation(glProg, "uEnergy");
          uThink = gl.getUniformLocation(glProg, "uThink");
        } else {
          gl = null;
        }
      } else {
        gl = null;
      }
    }
    if (!gl) {
      ctx2d = el.aurora.getContext("2d");
    }
  }

  function resizeAurora() {
    const dpr = Math.min(1.75, window.devicePixelRatio || 1);
    const w = window.innerWidth;
    const h = window.innerHeight;
    el.aurora.width = Math.round(w * dpr);
    el.aurora.height = Math.round(h * dpr);
    if (gl) {
      gl.viewport(0, 0, el.aurora.width, el.aurora.height);
    } else if (ctx2d) {
      ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }

  // ---------- Opt-in Avatar Stage (Bob Robot WebGL / Bob F / Bob M) ----------
  const outFreqBins = new Uint8Array(64);
  let avatarCtrl = null;

  function getOutputBands() {
    if (state.outAnalyser && state.activeSources.length > 0) {
      state.outAnalyser.getByteFrequencyData(outFreqBins);
      let low = 0, mid = 0, tot = 0;
      for (let i = 0; i < 8; i++) low += outFreqBins[i];
      for (let i = 8; i < 28; i++) mid += outFreqBins[i];
      for (let i = 0; i < 32; i++) tot += outFreqBins[i];
      return {
        energy: Math.min(1, tot / (32 * 96)),
        low: Math.min(1, low / (8 * 120)),
        mid: Math.min(1, mid / (20 * 100)),
      };
    }
    if (state.callState === "speaking") {
      const e = Math.min(1, state.smoothEnergy * 1.1);
      return { energy: e, low: e * 0.85, mid: e * 0.7 };
    }
    return { energy: state.smoothEnergy * 0.25, low: 0, mid: 0 };
  }

  function renderAvatarPicker() {
    if (!avatarCtrl || !el.avatarGrid) return;
    el.avatarGrid.innerHTML = "";
    const cur = avatarCtrl.getMeta(state.avatarId);
    el.avatarBtnLabel.textContent = cur.label;
    el.body.dataset.avatar = state.avatarId === "off" ? "off" : "on";
    for (const item of avatarCtrl.list()) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "avatar-card" + (item.id === state.avatarId ? " is-selected" : "");
      const thumb = item.thumb
        ? `<img class="avatar-thumb" src="${item.thumb}" alt="${item.title}">`
        : `<div class="avatar-thumb" aria-hidden="true">✦</div>`;
      card.innerHTML = `
        ${thumb}
        <div>
          <div class="avatar-card-title">${item.title}</div>
          <div class="avatar-card-sub">${item.subtitle}</div>
        </div>
      `;
      card.addEventListener("click", async () => {
        state.avatarId = item.id;
        localStorage.setItem("faf_avatar_id", item.id);
        await avatarCtrl.setAvatar(item.id);
        renderAvatarPicker();
        wsSend({ type: "avatar.select", avatar_id: item.id });
        closeSheet("avatarSheet");
      });
      el.avatarGrid.appendChild(card);
    }
  }

  async function initAvatarModule() {
    try {
      const mod = await import("/static/avatar.js?v=9");
      avatarCtrl = new mod.AvatarController({
        stageEl: el.avatarStage,
        robotCanvas: el.robotCanvas,
        photoWrap: el.photoAvatarWrap,
        photoImg: el.photoAvatarImg,
        photoLoops: [el.photoLoopA, el.photoLoopB].filter(Boolean),
        photoCanvas: el.photoAvatarCanvas,
        badgeEl: el.avatarModeBadge,
        getCallState: () => state.callState,
        getAudioBands: getOutputBands,
        onDiag: (d) => wsSend({ type: "audio.diag", ...d }),
      });
      window.addEventListener("resize", () => avatarCtrl.resize());
      renderAvatarPicker();
      if (state.avatarId !== "off") {
        await avatarCtrl.setAvatar(state.avatarId);
      }
      if (state.lastStatus) {
        avatarCtrl.setServerStatus(state.lastStatus.avatar_live, state.lastStatus.avatar_engine);
      }
    } catch (err) {
      console.error("[faf live] Avatar module load failed:", err);
    }
  }
  initAvatarModule();

  initAuroraRenderer();
  window.addEventListener("resize", resizeAurora);
  resizeAurora();

  let startTs = performance.now();
  const barWeights = [0.58, 0.92, 1.0, 0.86, 0.54];
  const barPhases = [0.0, 1.1, 2.2, 3.4, 4.5];

  function renderFrame(now) {
    const t = (now - startTs) * 0.001;
    let target = 0.09;

    if (state.inCall && !state.paused) {
      if (state.analyser && !state.micMuted) {
        state.analyser.getByteFrequencyData(freqBins);
        let sum = 0;
        for (let i = 0; i < 24; i++) sum += freqBins[i];
        target = Math.max(target, Math.min(1, sum / (24 * 120)));
      }
      target = Math.max(target, state.energy);
      if (state.callState === "speaking") {
        target = Math.max(target, 0.52 + 0.28 * Math.sin(t * 5.2) * Math.sin(t * 2.4));
      } else if (state.callState === "thinking" || state.callState === "tool_call") {
        target = Math.max(target, 0.36 + 0.14 * Math.sin(t * 3.4));
      } else if (state.callState === "listening") {
        target = Math.max(target, 0.18 + 0.06 * Math.sin(t * 2.1));
      }
    } else {
      target = 0.14 + 0.045 * Math.sin(t * 1.15);
    }

    state.smoothEnergy += (target - state.smoothEnergy) * 0.12;
    const E = state.smoothEnergy;

    const wantThink = (state.callState === "thinking" || state.callState === "tool_call") ? 1 : 0;
    state.modeMix += (wantThink - state.modeMix) * 0.07;

    // Drive center voice bars + glow + mic ring
    el.liveEmblem.style.setProperty("--energy", E.toFixed(3));
    el.micBtn.style.setProperty("--mic-ring", (state.micMuted ? 0 : E * 14).toFixed(1));
    for (let i = 0; i < el.voiceBars.length; i++) {
      const bar = el.voiceBars[i];
      const w = barWeights[i];
      const osc = 0.5 + 0.5 * Math.sin(t * (state.inCall ? 4.4 : 2.1) + barPhases[i]);
      const hPx = 10 + w * (10 + E * 34) * (0.48 + 0.52 * osc);
      bar.style.height = `${hPx.toFixed(1)}px`;
      bar.style.opacity = (0.55 + 0.45 * osc * (0.5 + E * 0.5)).toFixed(2);
    }

    if (gl && glProg) {
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform1f(uTime, t);
      gl.uniform2f(uRes, el.aurora.width, el.aurora.height);
      gl.uniform1f(uEnergy, E);
      gl.uniform1f(uThink, state.modeMix);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } else if (ctx2d) {
      const W = window.innerWidth;
      const H = window.innerHeight;
      ctx2d.clearRect(0, 0, W, H);
      const g1 = ctx2d.createRadialGradient(W * 0.22, H * 1.02, 10, W * 0.22, H * 0.96, W * 0.55);
      g1.addColorStop(0, `rgba(244, 124, 163, ${(0.55 + E * 0.35).toFixed(2)})`);
      g1.addColorStop(0.5, `rgba(249, 184, 206, ${(0.24 + E * 0.2).toFixed(2)})`);
      g1.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx2d.fillStyle = g1;
      ctx2d.fillRect(0, H * 0.45, W, H * 0.55);

      const g2 = ctx2d.createRadialGradient(W * 0.82, H * 1.02, 10, W * 0.82, H * 0.94, W * 0.52);
      g2.addColorStop(0, `rgba(203, 160, 245, ${(0.55 + E * 0.35).toFixed(2)})`);
      g2.addColorStop(0.5, `rgba(244, 132, 170, ${(0.2 + E * 0.18).toFixed(2)})`);
      g2.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx2d.fillStyle = g2;
      ctx2d.fillRect(0, H * 0.45, W, H * 0.55);
    }

    if (avatarCtrl) {
      avatarCtrl.render(t, E);
    }

    requestAnimationFrame(renderFrame);
  }
  requestAnimationFrame(renderFrame);

  // ---------- Bootstrap ----------
  async function pollStatus() {
    try {
      const r = await fetch("/api/status");
      if (r.ok) updateStatusUI(await r.json());
    } catch (_) {}
  }
  loadVoices();
  pollStatus();
  setInterval(pollStatus, 8000);
})();
