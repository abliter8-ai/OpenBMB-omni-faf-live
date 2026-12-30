(() => {
  "use strict";

  const ROLE_PROMPTS = {
    assistant:
      "You are MiniCPM-o running live inside faf live. Keep spoken replies natural, concise, direct, and conversational (1-3 sentences unless asked for detail). Avoid markdown lists or code blocks when speaking aloud. Use tools cleanly when helpful.",
    observer:
      "You are a quiet, attentive live observer inside faf live. Stay terse and only speak when something genuinely needs attention or the user asks a question. Use tools silently when possible.",
    helper:
      "You are a sharp hands-free desk and camera helper inside faf live. Give clear step-by-step verbal guidance one step at a time, confirm what matters, and keep answers easy to listen to.",
  };

  const state = {
    inCall: false,
    paused: false,
    micMuted: false,
    mediaMode: "none", // "none" | "camera" | "screen"
    facingMode: "environment",
    callState: "idle", // idle | listening | thinking | tool_call | speaking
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
    workletNode: null,
    frameTimer: null,
    recognition: null,
    previewAudio: null,
    previewBtn: null,
    energy: 0,
    smoothEnergy: 0,
    playbackEnd: 0,
    activeSources: [],
    currentAssistantEl: null,
    currentReasoningEl: null,
    assistantBuf: "",
    activeTimerIv: null,
    lastStatus: null,
    framesSent: 0,
    audioSent: 0,
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    body: document.body,
    statusPill: $("statusPill"),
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
    orbHalo: $("orbHalo"),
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
  el.voiceBtn.addEventListener("click", () => openSheet("voiceSheet"));
  el.captionsBtn.addEventListener("click", () => openSheet("captionsSheet"));
  el.settingsBtn.addEventListener("click", () => openSheet("settingsSheet"));
  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => closeSheet(btn.dataset.close));
  });

  // ---------- State / UI sync ----------
  function setCallState(next, note) {
    state.callState = next;
    el.body.dataset.state = next;
    const labels = {
      idle: ["faf live", "Tap start to talk, or open your camera"],
      listening: ["Listening…", state.micMuted ? "Mic muted — type in captions" : "Speak naturally or show something"],
      thinking: ["Thinking…", "Reasoning over live context"],
      tool_call: ["Running tool…", note || "Executing action"],
      speaking: ["Speaking", "Interrupt anytime to barge in"],
    };
    const [h, s] = labels[next] || labels.idle;
    el.stateHeadline.textContent = state.paused ? "Paused" : h;
    el.stateSub.textContent = state.paused ? "Tap play to resume" : s;
  }

  function updateStatusUI(st) {
    state.lastStatus = st;
    if (st.backend_online) {
      el.statusPill.classList.add("is-online");
      const speed = st.telemetry?.last_tok_s ? ` · ${st.telemetry.last_tok_s} tok/s` : "";
      el.statusPill.textContent = `${st.model_id || "faf-server"}${speed}`;
    } else {
      el.statusPill.classList.remove("is-online");
      el.statusPill.textContent = "Preview mode";
    }
    el.telMode.textContent = st.mode || "preview";
    el.telModel.textContent = st.model_id || "—";
    if (st.telemetry) {
      el.telTtft.textContent = st.telemetry.last_ttft_ms != null ? `${st.telemetry.last_ttft_ms} ms` : "—";
      el.telToks.textContent = st.telemetry.last_tok_s != null ? `${st.telemetry.last_tok_s} tok/s` : "—";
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
      el.voiceCountLabel.textContent = `(${state.voices.length})`;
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
    } else if (msg.type === "tool.call") {
      appendTranscript("tool", `⚙ ${msg.name}(${JSON.stringify(msg.arguments || {})})`);
      flashToolToast(`Tool · ${msg.name}`);
    } else if (msg.type === "tool.result") {
      appendTranscript("tool", `✓ ${msg.name} → ${JSON.stringify(msg.result)}`);
      if (msg.result?.client_action === "start_timer") {
        startClientTimer(msg.result.seconds, msg.result.label);
      }
    } else if (msg.type === "audio.pcm24") {
      playPcm24Base64(msg.data, msg.sr || 24000);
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
    const raw = atob(b64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const i16 = new Int16Array(bytes.buffer);
    const f32 = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
    const ab = state.audioCtx.createBuffer(1, f32.length, sr);
    ab.copyToChannel(f32, 0);
    const src = state.audioCtx.createBufferSource();
    src.buffer = ab;
    src.connect(state.audioCtx.destination);
    const now = state.audioCtx.currentTime;
    const at = Math.max(now + 0.02, state.playbackEnd);
    src.start(at);
    state.playbackEnd = at + ab.duration;
    state.activeSources.push(src);
    src.onended = () => {
      state.activeSources = state.activeSources.filter((s) => s !== src);
    };
  }

  function flushAudioPlayback() {
    for (const s of state.activeSources) {
      try { s.stop(); } catch (_) {}
    }
    state.activeSources = [];
    state.playbackEnd = 0;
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

  async function startAudio() {
    if (!navigator.mediaDevices?.getUserMedia) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      state.micStream = stream;
      const AC = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AC();
      const src = state.audioCtx.createMediaStreamSource(stream);
      state.analyser = state.audioCtx.createAnalyser();
      state.analyser.fftSize = 256;
      src.connect(state.analyser);

      if (state.audioCtx.audioWorklet) {
        await state.audioCtx.audioWorklet.addModule("/static/audio-worklet.js");
        const node = new AudioWorkletNode(state.audioCtx, "faf-pcm-capture");
        node.port.onmessage = (ev) => {
          const { pcm, rms } = ev.data;
          if (!state.micMuted && !state.paused) {
            state.energy = Math.min(1, rms * 6.5);
            if (state.duflex.interruption === "instant" && state.callState === "speaking" && rms > 0.08) {
              stopSpeech();
              flushAudioPlayback();
              wsSend({ type: "barge_in" });
            }
            state.audioSent += 1;
            el.telAudio.textContent = String(state.audioSent);
            wsSend({ type: "audio.pcm16", sr: 16000, data: bytesToBase64(pcm) });
          }
        };
        src.connect(node);
        state.workletNode = node;
      }
      startSpeechRecognition();
    } catch (_) {
      state.micMuted = true;
      syncControlButtons();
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
    if (state.audioCtx) {
      try { state.audioCtx.close(); } catch (_) {}
      state.audioCtx = null;
    }
    if (state.micStream) {
      state.micStream.getTracks().forEach((t) => t.stop());
      state.micStream = null;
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
  async function startCall() {
    state.inCall = true;
    state.paused = false;
    el.body.dataset.inCall = "true";
    el.idleRow.hidden = true;
    el.callRow.hidden = false;
    await connectWs();
    wsSend({
      type: "session.start",
      voice_id: state.voiceId,
      duflex: state.duflex,
      video_enabled: state.mediaMode !== "none",
    });
    await startAudio();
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

  el.startBtn.addEventListener("click", startCall);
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
  el.micBtn.addEventListener("click", () => {
    state.micMuted = !state.micMuted;
    syncControlButtons();
    setCallState(state.callState);
  });
  el.pauseBtn.addEventListener("click", () => {
    state.paused = !state.paused;
    if (state.paused) stopSpeech();
    syncControlButtons();
    setCallState(state.callState);
  });

  el.chatForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const text = el.chatInput.value.trim();
    if (!text) return;
    el.chatInput.value = "";
    if (!state.inCall) await startCall();
    wsSend({ type: "user.utterance", text, has_frame: state.mediaMode !== "none" });
  });

  // ---------- 60 fps Gemini Live Aurora Wave Renderer ----------
  const ctx = el.aurora.getContext("2d");
  const freqBins = new Uint8Array(64);
  let t = 0;

  function resizeAurora() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = el.aurora.clientWidth || window.innerWidth;
    const h = el.aurora.clientHeight || 220;
    el.aurora.width = Math.round(w * dpr);
    el.aurora.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener("resize", resizeAurora);
  resizeAurora();

  function drawAurora() {
    t += 0.022;
    let target = 0.08;
    if (state.inCall && !state.paused) {
      if (state.analyser && !state.micMuted) {
        state.analyser.getByteFrequencyData(freqBins);
        let sum = 0;
        for (let i = 0; i < 24; i++) sum += freqBins[i];
        target = Math.max(target, Math.min(1, sum / (24 * 125)));
      }
      target = Math.max(target, state.energy);
      if (state.callState === "speaking") {
        target = Math.max(target, 0.48 + 0.28 * Math.sin(t * 4.2) * Math.sin(t * 2.1));
      } else if (state.callState === "thinking" || state.callState === "tool_call") {
        target = Math.max(target, 0.34 + 0.16 * Math.sin(t * 3.1));
      } else if (state.callState === "listening") {
        target = Math.max(target, 0.16 + 0.06 * Math.sin(t * 1.9));
      }
    } else {
      target = 0.11 + 0.04 * Math.sin(t * 1.1);
    }
    state.smoothEnergy += (target - state.smoothEnergy) * 0.14;
    const E = state.smoothEnergy;

    el.orbHalo.style.setProperty("--orb-scale", (0.94 + E * 0.36).toFixed(3));
    el.micBtn.style.setProperty("--mic-ring", (state.micMuted ? 0 : E * 14).toFixed(1));

    const W = el.aurora.clientWidth || window.innerWidth;
    const H = el.aurora.clientHeight || 220;
    ctx.clearRect(0, 0, W, H);

    const isThink = state.callState === "thinking" || state.callState === "tool_call";
    const grad = ctx.createLinearGradient(0, 0, W, 0);
    if (isThink) {
      grad.addColorStop(0.0, "rgba(118, 75, 255, 0.85)");
      grad.addColorStop(0.42, "rgba(166, 130, 255, 0.92)");
      grad.addColorStop(0.75, "rgba(82, 193, 255, 0.86)");
      grad.addColorStop(1.0, "rgba(155, 118, 255, 0.8)");
    } else {
      grad.addColorStop(0.0, "rgba(18, 102, 255, 0.92)");
      grad.addColorStop(0.32, "rgba(82, 193, 255, 0.95)");
      grad.addColorStop(0.66, "rgba(164, 130, 255, 0.92)");
      grad.addColorStop(1.0, "rgba(128, 86, 255, 0.85)");
    }

    const baseLift = 26 + E * 74;
    ctx.save();
    ctx.filter = `blur(${26 + E * 12}px)`;
    ctx.globalAlpha = 0.38 + E * 0.56;
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(-40, H + 40);
    const steps = 32;
    for (let i = 0; i <= steps; i++) {
      const x = (i / steps) * (W + 80) - 40;
      const u = i / steps;
      const wave =
        Math.sin(u * 5.2 + t * 1.6) * (16 + E * 28) +
        Math.cos(u * 9.0 - t * 2.3) * (8 + E * 18);
      const arch = Math.sin(u * Math.PI) * (20 + E * 34);
      const y = H - (baseLift + arch + wave);
      ctx.lineTo(x, y);
    }
    ctx.lineTo(W + 40, H + 40);
    ctx.closePath();
    ctx.fill();

    // Soft white luminous crest core (matching screenshot glow)
    ctx.filter = "blur(18px)";
    ctx.globalAlpha = 0.25 + E * 0.45;
    ctx.fillStyle = "rgba(235, 246, 255, 0.85)";
    ctx.beginPath();
    ctx.moveTo(W * 0.1, H + 20);
    for (let i = 0; i <= 20; i++) {
      const u = i / 20;
      const x = W * (0.1 + 0.8 * u);
      const y = H - (baseLift * 0.55 + Math.sin(u * Math.PI) * (18 + E * 26) + Math.sin(u * 7 + t * 2.1) * (6 + E * 10));
      ctx.lineTo(x, y);
    }
    ctx.lineTo(W * 0.9, H + 20);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    requestAnimationFrame(drawAurora);
  }
  requestAnimationFrame(drawAurora);

  // ---------- Boot ----------
  async function boot() {
    await loadVoices();
    try {
      const r = await fetch("/api/status");
      updateStatusUI(await r.json());
    } catch (_) {}
    setInterval(async () => {
      try {
        const r = await fetch("/api/status");
        updateStatusUI(await r.json());
      } catch (_) {}
    }, 10000);
  }
  boot();
})();
