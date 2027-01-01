// Opt-in Avatar stage for faf live:
//   - "off"       -> Aurora only (default, zero overhead)
//   - "bob-robot" -> Meshy GLB + Three.js + live Canvas2D glowing magenta LED pixel-matrix visor
//   - "bob-f"     -> Studio portrait + live streaming neural frames (SoulX-FlashHead Model_Lite)
//   - "bob-m"     -> Studio portrait + live streaming neural frames (SoulX-FlashHead Model_Lite)

const AVATAR_META = {
  off: { label: "Avatar", title: "Off", subtitle: "Aurora light-field only", kind: "off" },
  "bob-robot": {
    label: "Bob",
    title: "Bob · Robot",
    subtitle: "3D WebGL + live LED visor",
    kind: "webgl",
    thumb: "/static/avatars/bob-robot-poster.jpg",
    glb: "/static/avatars/bob-robot.glb",
  },
  "bob-f": {
    label: "Bob F",
    title: "Bob F · Real",
    subtitle: "Photorealistic talking head",
    kind: "photo",
    thumb: "/static/avatars/bob-f.jpg",
    poster: "/static/avatars/bob-f.jpg",
  },
  "bob-m": {
    label: "Bob M",
    title: "Bob M · Real",
    subtitle: "Photorealistic talking head",
    kind: "photo",
    thumb: "/static/avatars/bob-m.jpg",
    poster: "/static/avatars/bob-m.jpg",
  },
};

const VISOR_COLS = 44;
const VISOR_ROWS = 18;

// Default visor placement in normalized normalized-bust space (model height scaled to 2.0, centered at origin).
// Exposed via window.__bobAvatar.setVisor(...) for rapid visual calibration.
const DEFAULT_VISOR = {
  x: 0.0,
  y: 0.105,
  z: 0.295,
  w: 0.68,
  h: 0.24,
  curve: 0.05,
  rotX: 0.0,
};

function drawVisorMatrix(ctx, W, H, state, t, energy, lowBand, midBand) {
  ctx.clearRect(0, 0, W, H);
  // Pure glowing LEDs over the model's real glossy black visor (no opaque box overlay)
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(0, 0, W, H, Math.min(W, H) * 0.18);
  ctx.clip();

  const grid = Array.from({ length: VISOR_ROWS }, () => new Float32Array(VISOR_COLS));
  const setPx = (x, y, v = 1.0) => {
    const ix = Math.round(x);
    const iy = Math.round(y);
    if (ix >= 0 && ix < VISOR_COLS && iy >= 0 && iy < VISOR_ROWS) {
      grid[iy][ix] = Math.max(grid[iy][ix], Math.min(1, v));
    }
  };
  const rectPx = (x0, y0, x1, y1, v = 1.0) => {
    for (let y = Math.round(y0); y <= Math.round(y1); y++) {
      for (let x = Math.round(x0); x <= Math.round(x1); x++) setPx(x, y, v);
    }
  };

  if (state === "tool_call") {
    // Crisp glowing >_ prompt glyph
    const pulse = 0.72 + 0.28 * Math.sin(t * 14);
    for (let i = 0; i <= 4; i++) {
      setPx(12 + i, 4 + i, pulse);
      setPx(13 + i, 4 + i, pulse);
      setPx(12 + i, 12 - i, pulse);
      setPx(13 + i, 12 - i, pulse);
    }
    if (Math.floor(t * 4) % 2 === 0) {
      rectPx(21, 11, 30, 12, 1.0);
    }
    // Scanning side ticks
    const scanY = Math.round(((t * 18) % VISOR_ROWS));
    setPx(3, scanY, 0.55);
    setPx(VISOR_COLS - 4, VISOR_ROWS - 1 - scanY, 0.55);
  } else if (state === "thinking") {
    // Narrowed analytical eyes + scanning dots
    const sacc = Math.round(Math.sin(t * 2.2) * 2.0);
    for (const cx of [13, 30]) {
      rectPx(cx - 5, 5, cx + 5, 5, 1.0);
      rectPx(cx - 3 + sacc, 6, cx + 3 + sacc, 7, 0.92);
    }
    const dot = Math.floor(t * 6) % 5;
    for (let i = 0; i < 5; i++) {
      const a = i === dot ? 1.0 : Math.abs(i - dot) === 1 ? 0.55 : 0.2;
      rectPx(14 + i * 4, 13, 15 + i * 4, 14, a);
    }
  } else {
    // Classic smug Bob pixel eyes + live blink + saccades
    const blinkCycle = t % 4.3;
    const isBlinking = blinkCycle > 4.14;
    const gx = Math.round(Math.sin(t * 0.7) * (state === "speaking" ? 0.9 : 1.5));
    const gy = Math.round(Math.cos(t * 0.45) * 0.45);
    const browDrop = state === "speaking" ? Math.round(midBand * 1.1) : 0;

    for (let side = 0; side < 2; side++) {
      const cx = side === 0 ? 12 : 31;
      const dir = side === 0 ? 1 : -1;
      if (isBlinking) {
        rectPx(cx - 5, 8, cx + 5, 8, 1.0);
      } else {
        // Slanted eyebrow (iconic Bob smirk!)
        for (let dx = -5; dx <= 5; dx++) {
          const by = 4 + browDrop + Math.round((dx * dir) * 0.16);
          setPx(cx + dx, by, 1.0);
        }
        // Pixel eye body (slightly narrower inside corner)
        for (let y = 6; y <= 10; y++) {
          const halfW = y === 10 ? 3 : y === 9 ? 4 : 5;
          for (let dx = -halfW; dx <= halfW; dx++) {
            // Pupil cutout inside top center of eye
            const px = cx + dx;
            const isPupil = Math.abs(dx - gx) <= 1 && y >= 7 + gy && y <= 8 + gy;
            if (!isPupil) setPx(px, y, y === 6 ? 1.0 : 0.88);
          }
        }
      }
    }

    // Mouth: iconic smirk when idle/listening, live audio-reactive LED mouth when speaking!
    if (state === "speaking") {
      const open = Math.max(0.18, Math.min(1.0, energy * 1.25 + lowBand * 0.65));
      const mouthHalf = 4 + Math.round(open * 3);
      const mouthH = Math.max(1, Math.round(open * 3.8));
      const my = 14;
      for (let dx = -mouthHalf; dx <= mouthHalf; dx++) {
        const edge = Math.abs(dx) / Math.max(1, mouthHalf);
        const barH = Math.max(1, Math.round(mouthH * (1.0 - edge * 0.55) + 0.35 * Math.sin(t * 28 + dx * 0.9)));
        for (let r = 0; r < barH; r++) {
          const yUp = my - Math.floor((barH - 1) / 2) + r;
          setPx(22 + dx, yUp, 0.95 - edge * 0.25);
        }
      }
    } else {
      // Iconic slight off-center smirk
      setPx(19, 14, 0.85);
      setPx(20, 14, 1.0);
      setPx(21, 14, 1.0);
      setPx(22, 14, 1.0);
      setPx(23, 13, 0.95);
      setPx(24, 12, 0.82);
    }
  }

  // Render glowing LED matrix dots
  const cw = W / VISOR_COLS;
  const ch = H / VISOR_ROWS;
  const pad = Math.min(cw, ch) * 0.16;

  // Faint unlit grid substrate
  ctx.fillStyle = "rgba(120, 26, 78, 0.07)";
  for (let y = 0; y < VISOR_ROWS; y++) {
    for (let x = 0; x < VISOR_COLS; x++) {
      ctx.fillRect(x * cw + pad, y * ch + pad, cw - pad * 2, ch - pad * 2);
    }
  }

  ctx.save();
  ctx.shadowColor = "#ff2e9b";
  ctx.shadowBlur = Math.max(8, cw * 1.15);
  for (let y = 0; y < VISOR_ROWS; y++) {
    for (let x = 0; x < VISOR_COLS; x++) {
      const v = grid[y][x];
      if (v <= 0.01) continue;
      const r = Math.min(255, Math.round(255));
      const g = Math.round(48 + 115 * v * v);
      const b = Math.round(145 + 75 * v);
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${Math.min(1, v * 1.05).toFixed(2)})`;
      const rx = x * cw + pad * 0.7;
      const ry = y * ch + pad * 0.7;
      const rw = cw - pad * 1.4;
      const rh = ch - pad * 1.4;
      ctx.fillRect(rx, ry, rw, rh);
    }
  }
  ctx.restore();
  ctx.restore();
}

export class AvatarController {
  constructor(opts) {
    this.stageEl = opts.stageEl;
    this.robotCanvas = opts.robotCanvas;
    this.photoWrap = opts.photoWrap;
    this.photoImg = opts.photoImg;
    this.photoLoops = opts.photoLoops || [];
    this.photoCanvas = opts.photoCanvas;
    this.badgeEl = opts.badgeEl;
    this.getCallState = opts.getCallState;
    this.getAudioBands = opts.getAudioBands;
    this.avatarId = "off";

    this.three = null;
    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.rootGroup = null;
    this.modelGroup = null;
    this.visorMesh = null;
    this.visorCanvas = null;
    this.visorCtx = null;
    this.visorTex = null;
    this.visorCfg = { ...DEFAULT_VISOR };
    this.robotLoading = false;
    this.robotLoaded = false;

    this.frameQueue = [];
    this.photoCtx = this.photoCanvas ? this.photoCanvas.getContext("2d") : null;
    this.lastFrameDraw = 0;
    this.serverAvatarLive = false;
    this.serverEngineName = null;
    this.robotFallbackLoops = false;
    this.activeLoopSlot = 0;
    this.activeLoopKey = null;
    this.loopReqSeq = 0;
    this.inTransition = false;
    this.waitingForFrames = false;
    this.stutterFallbackMs = 650;
    this.preloadedAvatars = new Set();
    this._lastPlayRetry = 0;
    this.onDiag = typeof opts.onDiag === "function" ? opts.onDiag : null;
    for (const v of this.photoLoops) {
      if (!v) continue;
      v.muted = true;
      v.defaultMuted = true;
      v.playsInline = true;
      v.setAttribute("muted", "");
      v.setAttribute("playsinline", "");
      v.setAttribute("webkit-playsinline", "");
      v.setAttribute("autoplay", "");
    }

    window.__bobAvatar = {
      setVisor: (patch) => {
        Object.assign(this.visorCfg, patch || {});
        this._rebuildVisorGeometry();
      },
      getVisor: () => ({ ...this.visorCfg }),
      setModelRot: (rx, ry, rz) => {
        if (this.modelGroup) this.modelGroup.rotation.set(rx, ry, rz);
      },
      getStats: () => ({
        avatarId: this.avatarId,
        robotLoaded: this.robotLoaded,
        activeLoopKey: this.activeLoopKey,
        canvasOpacity: this.photoCanvas ? this.photoCanvas.style.opacity : "",
        waitingForFrames: this.waitingForFrames,
        queueLen: this.frameQueue.length,
        inTransition: this.inTransition,
      }),
    };
  }

  getMeta(id) {
    return AVATAR_META[id] || AVATAR_META.off;
  }

  list() {
    return Object.entries(AVATAR_META).map(([id, m]) => ({ id, ...m }));
  }

  setServerStatus(live, engineName) {
    this.serverAvatarLive = Boolean(live);
    if (engineName) this.serverEngineName = engineName;
    this._syncBadge();
  }

  _syncBadge(engineName) {
    if (!this.badgeEl) return;
    const meta = this.getMeta(this.avatarId);
    if (meta.kind === "webgl") {
      this.badgeEl.textContent = this.robotFallbackLoops ? "Loops · Zero GPU" : "WebGL · Local";
      this.badgeEl.hidden = false;
    } else if (meta.kind === "photo") {
      if (this.inTransition) {
        this.badgeEl.textContent = "Transforming…";
      } else {
        const name = engineName || this.serverEngineName || "FlashHead";
        this.badgeEl.textContent = this.serverAvatarLive
          ? `Live · ${name}`
          : "Loops · Zero GPU";
      }
      this.badgeEl.hidden = false;
    } else {
      this.badgeEl.hidden = true;
    }
  }

  async setAvatar(id) {
    const prev = this.avatarId;
    const next = AVATAR_META[id] ? id : "off";
    this.avatarId = next;
    this.frameQueue.length = 0;
    this.inTransition = false;

    if (next === "off") {
      this._stopLoops();
      this.stageEl.hidden = true;
      this.robotCanvas.hidden = true;
      this.photoWrap.hidden = true;
      return;
    }

    const meta = AVATAR_META[next];
    this.stageEl.hidden = false;
    this._syncBadge();

    if (meta.kind === "webgl") {
      if (this.robotFallbackLoops) {
        this.robotCanvas.hidden = true;
        this.photoWrap.hidden = false;
        this.photoImg.src = meta.thumb;
        this.photoCanvas.style.opacity = "0";
        this._preloadAvatarLoops(next);
        this._syncLoopState(this.getCallState());
      } else {
        this._stopLoops();
        this.photoWrap.hidden = true;
        this.robotCanvas.hidden = false;
        await this._ensureRobotScene();
        this.resize();
      }
    } else {
      this.robotCanvas.hidden = true;
      this.photoWrap.hidden = false;
      this.photoImg.src = meta.poster;
      this.photoCanvas.style.opacity = "0";
      this._preloadAvatarLoops(next);
      if (prev === "bob-robot" && (next === "bob-f" || next === "bob-m") && this.photoLoops.length >= 2) {
        this._playTransition(`/static/avatars/transitions/bob-robot-to-${next}.mp4`, next);
      } else {
        this._syncLoopState(this.getCallState());
      }
    }
  }

  _playTransition(url, targetAvatarId) {
    this.inTransition = true;
    this.activeLoopKey = `${targetAvatarId}:__transition__`;
    this._syncBadge();
    const seq = ++this.loopReqSeq;
    const nextSlot = 1 - this.activeLoopSlot;
    const nextVid = this.photoLoops[nextSlot];
    const prevVid = this.photoLoops[this.activeLoopSlot];

    const finish = () => {
      if (seq !== this.loopReqSeq) return;
      nextVid.loop = true;
      nextVid.onended = null;
      this.inTransition = false;
      this.activeLoopKey = null;
      this._syncBadge();
      this._syncLoopState(this.getCallState());
    };

    nextVid.oncanplay = null;
    nextVid.onended = finish;
    nextVid.onerror = finish;
    nextVid.loop = false;
    nextVid.dataset.loopUrl = url;
    nextVid.src = url;
    nextVid.currentTime = 0;
    nextVid.oncanplay = () => {
      nextVid.oncanplay = null;
      if (seq !== this.loopReqSeq) return;
      nextVid.play().catch(finish);
      nextVid.classList.add("is-active");
      prevVid.classList.remove("is-active");
      this.activeLoopSlot = nextSlot;
      setTimeout(() => {
        if (seq === this.loopReqSeq && prevVid !== nextVid) prevVid.pause();
      }, 320);
    };
    nextVid.load();
  }

  _loopStateFor(callState) {
    if (callState === "thinking") return "thinking";
    if (callState === "tool_call") return "tool_call";
    return "listening";
  }

  _stopLoops() {
    this.loopReqSeq++;
    this.inTransition = false;
    this.activeLoopKey = null;
    for (const v of this.photoLoops) {
      if (!v) continue;
      v.oncanplay = null;
      v.onended = null;
      v.loop = true;
      v.classList.remove("is-active");
      v.pause();
    }
  }

  _preloadAvatarLoops(avatarId) {
    if (this.preloadedAvatars.has(avatarId)) return;
    this.preloadedAvatars.add(avatarId);
    for (const st of ["listening", "thinking", "tool_call"]) {
      const url = `/static/avatars/loops/${avatarId}-${st}.mp4`;
      fetch(url, { priority: "low" }).catch(() => {});
    }
  }

  _syncLoopState(callState) {
    if (this.inTransition) return;
    const useLoops = this.getMeta(this.avatarId).kind === "photo" || this.robotFallbackLoops;
    if (this.photoLoops.length < 2 || !useLoops) return;
    const loopState = this._loopStateFor(callState);
    const key = `${this.avatarId}:${loopState}`;
    if (key === this.activeLoopKey) return;
    this.activeLoopKey = key;

    const seq = ++this.loopReqSeq;
    const nextSlot = 1 - this.activeLoopSlot;
    const nextVid = this.photoLoops[nextSlot];
    const prevVid = this.photoLoops[this.activeLoopSlot];
    const url = `/static/avatars/loops/${this.avatarId}-${loopState}.mp4`;

    const tryPlay = (v, label) => {
      if (!v) return;
      v.muted = true;
      const p = v.play();
      if (p && typeof p.catch === "function") {
        p.catch((err) => {
          console.warn("[faf live] avatar loop play blocked:", label, err?.name, err?.message);
          if (this.onDiag) {
            this.onDiag({
              event: "avatar_play_err",
              loop: label,
              err_name: err?.name || "PlayError",
              err_msg: String(err?.message || "").slice(0, 80),
            });
          }
        });
      }
    };

    const activate = () => {
      if (seq !== this.loopReqSeq) return;
      tryPlay(nextVid, key);
      nextVid.classList.add("is-active");
      prevVid.classList.remove("is-active");
      this.activeLoopSlot = nextSlot;
      setTimeout(() => {
        if (seq === this.loopReqSeq && prevVid !== nextVid) prevVid.pause();
      }, 320);
    };

    nextVid.oncanplay = null;
    nextVid.onloadeddata = null;
    nextVid.onended = null;
    nextVid.loop = true;
    nextVid.onerror = () => {
      if (seq === this.loopReqSeq) nextVid.classList.remove("is-active");
    };
    if (nextVid.dataset.loopUrl !== url) {
      nextVid.dataset.loopUrl = url;
      nextVid.src = url;
      // Show and attempt play immediately (keeps iOS gesture activation when called from click)
      nextVid.load();
      activate();
      const onReady = () => {
        if (seq !== this.loopReqSeq) return;
        if (nextVid.paused) tryPlay(nextVid, key);
      };
      nextVid.onloadeddata = onReady;
      nextVid.oncanplay = onReady;
    } else {
      if (nextVid.readyState >= 1) {
        try { nextVid.currentTime = 0; } catch (_) {}
      }
      activate();
    }
  }

  pushFrame(b64Jpeg, ts) {
    if (this.getMeta(this.avatarId).kind !== "photo") return;
    const img = new Image();
    img.onload = () => {
      if (this.frameQueue.length > 75) this.frameQueue.shift();
      this.frameQueue.push({ img, ts: ts || performance.now() });
    };
    img.src = `data:image/jpeg;base64,${b64Jpeg}`;
  }

  clearFrames() {
    this.frameQueue.length = 0;
    if (this.photoCanvas) this.photoCanvas.style.opacity = "0";
  }

  resize() {
    if (!this.renderer || !this.camera || this.robotCanvas.hidden) return;
    const rect = this.stageEl.getBoundingClientRect();
    const w = Math.max(120, Math.floor(rect.width));
    const h = Math.max(120, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  async _ensureRobotScene() {
    if (this.robotLoaded || this.robotLoading) return;
    this.robotLoading = true;
    try {
      const THREE = await import("three");
      const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
      this.three = THREE;

      const renderer = new THREE.WebGLRenderer({
        canvas: this.robotCanvas,
        alpha: true,
        antialias: true,
        powerPreference: "high-performance",
      });
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.08;
      this.renderer = renderer;

      const scene = new THREE.Scene();
      this.scene = scene;

      const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 30);
      camera.position.set(0, 0.08, 3.85);
      camera.lookAt(0, 0.04, 0);
      this.camera = camera;

      // Studio lighting echoing Bob's off-white / charcoal / hot-pink rim look
      scene.add(new THREE.HemisphereLight(0xffe6f2, 0x261030, 1.35));
      const key = new THREE.DirectionalLight(0xfff5f9, 2.0);
      key.position.set(1.6, 2.4, 3.2);
      scene.add(key);

      const rimL = new THREE.PointLight(0xff4fa3, 7.5, 10, 1.6);
      rimL.position.set(-2.3, 0.8, 1.0);
      scene.add(rimL);

      const rimR = new THREE.PointLight(0xff2f92, 6.0, 10, 1.6);
      rimR.position.set(2.3, 0.4, 0.8);
      scene.add(rimR);

      const back = new THREE.DirectionalLight(0xb982f5, 1.8);
      back.position.set(0, 1.8, -2.5);
      scene.add(back);

      const rootGroup = new THREE.Group();
      scene.add(rootGroup);
      this.rootGroup = rootGroup;

      const modelGroup = new THREE.Group();
      rootGroup.add(modelGroup);
      this.modelGroup = modelGroup;

      // Live LED pixel-matrix visor canvas texture
      const vc = document.createElement("canvas");
      vc.width = 512;
      vc.height = 224;
      this.visorCanvas = vc;
      this.visorCtx = vc.getContext("2d");
      const vTex = new THREE.CanvasTexture(vc);
      vTex.colorSpace = THREE.SRGBColorSpace;
      vTex.minFilter = THREE.LinearFilter;
      vTex.magFilter = THREE.LinearFilter;
      this.visorTex = vTex;

      const vMat = new THREE.MeshBasicMaterial({
        map: vTex,
        transparent: true,
        depthWrite: false,
        toneMapped: false,
      });
      this.visorMat = vMat;
      this._rebuildVisorGeometry();

      const loader = new GLTFLoader();
      const gltf = await loader.loadAsync(AVATAR_META["bob-robot"].glb);
      const obj = gltf.scene;
      // Center and normalize to height = 2.0
      const box = new THREE.Box3().setFromObject(obj);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);
      const s = 2.0 / Math.max(size.y, 0.001);
      obj.scale.setScalar(s);
      obj.position.sub(center.multiplyScalar(s));
      modelGroup.add(obj);

      this.robotLoaded = true;
      this.resize();
    } catch (err) {
      console.warn("[faf live] Robot Bob WebGL unavailable, falling back to loops:", err);
      this.robotFallbackLoops = true;
      if (this.avatarId === "bob-robot") {
        this.robotCanvas.hidden = true;
        this.photoWrap.hidden = false;
        this.photoImg.src = AVATAR_META["bob-robot"].thumb;
        this.photoCanvas.style.opacity = "0";
        this._preloadAvatarLoops("bob-robot");
        this._syncLoopState(this.getCallState());
        this._syncBadge();
      }
    } finally {
      this.robotLoading = false;
    }
  }

  _rebuildVisorGeometry() {
    if (!this.three || !this.modelGroup || !this.visorMat) return;
    const THREE = this.three;
    if (this.visorMesh) {
      this.modelGroup.remove(this.visorMesh);
      this.visorMesh.geometry.dispose();
    }
    const { x, y, z, w, h, curve, rotX } = this.visorCfg;
    const geo = new THREE.PlaneGeometry(w, h, 24, 6);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const px = pos.getX(i);
      const nx = px / (w * 0.5);
      pos.setZ(i, -curve * nx * nx);
    }
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, this.visorMat);
    mesh.position.set(x, y, z);
    mesh.rotation.x = rotX;
    mesh.renderOrder = 10;
    this.visorMesh = mesh;
    this.modelGroup.add(mesh);
  }

  render(t, smoothEnergy) {
    if (this.avatarId === "off") return;
    const meta = this.getMeta(this.avatarId);
    const callState = this.getCallState();
    const bands = this.getAudioBands ? this.getAudioBands() : { energy: smoothEnergy, low: smoothEnergy, mid: smoothEnergy * 0.7 };

    if (meta.kind === "webgl" && !this.robotFallbackLoops && this.robotLoaded && this.renderer) {
      drawVisorMatrix(
        this.visorCtx,
        this.visorCanvas.width,
        this.visorCanvas.height,
        callState,
        t,
        bands.energy,
        bands.low,
        bands.mid,
      );
      this.visorTex.needsUpdate = true;

      // Subtle living motion
      const speakBoost = callState === "speaking" ? bands.energy : 0;
      this.rootGroup.position.y = Math.sin(t * 1.45) * 0.025 + speakBoost * 0.018;
      this.rootGroup.rotation.y = Math.sin(t * 0.65) * 0.065 + Math.sin(t * 2.7) * speakBoost * 0.04;
      this.rootGroup.rotation.x = Math.cos(t * 0.8) * 0.025 - speakBoost * 0.04;
      this.rootGroup.rotation.z = Math.sin(t * 0.55) * 0.016 + Math.cos(t * 3.1) * speakBoost * 0.022;
      this.renderer.render(this.scene, this.camera);
    } else if (meta.kind === "photo" || (meta.kind === "webgl" && this.robotFallbackLoops)) {
      // Subtle breathing halo on portrait frame
      const halo = Math.min(1, 0.22 + bands.energy * 0.75);
      this.photoWrap.style.setProperty("--avatar-glow", halo.toFixed(3));
      const now = performance.now();
      if (this.frameQueue.length > 0 && now - this.lastFrameDraw >= 44) {
        const next = this.frameQueue.shift();
        if (this.photoCanvas.width !== next.img.naturalWidth || this.photoCanvas.height !== next.img.naturalHeight) {
          this.photoCanvas.width = next.img.naturalWidth;
          this.photoCanvas.height = next.img.naturalHeight;
        }
        this.photoCtx.drawImage(next.img, 0, 0);
        this.photoCanvas.style.opacity = "1";
        this.waitingForFrames = false;
        this.lastFrameDraw = now;
      } else if (this.frameQueue.length === 0 && callState === "speaking" && now - this.lastFrameDraw > this.stutterFallbackMs) {
        // Stutter guard: if live speaking frames stall, fade smoothly to the thinking waiting loop instead of freezing
        if (this.photoCanvas.style.opacity !== "0") {
          this.photoCanvas.style.opacity = "0";
        }
        this.waitingForFrames = true;
      } else if (this.frameQueue.length === 0 && callState !== "speaking" && now - this.lastFrameDraw > 1200) {
        this.photoCanvas.style.opacity = "0";
        this.waitingForFrames = false;
      }
      if (now - this._lastPlayRetry > 1500) {
        const av = this.photoLoops[this.activeLoopSlot];
        if (av && av.classList.contains("is-active") && av.paused && av.readyState >= 2) {
          this._lastPlayRetry = now;
          av.muted = true;
          av.play().catch(() => {});
        }
      }
      this._syncLoopState(this.waitingForFrames && callState === "speaking" ? "thinking" : callState);
    }
  }
}
