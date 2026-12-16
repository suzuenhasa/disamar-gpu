// ============================================================================
// DISAMAR-GPU Live 3D Wind-Advected Playback & Astronomical Sun Controller
// Works seamlessly across BOTH Cinema (WebGL2 raymarched globe + Side View)
// AND Pinpoint (3D interactive point-cloud globe)!
// ============================================================================
(function(){
  'use strict';

  const WIND_SETS = {
    mosaic:      { dir: 'data/wind_mosaic',      label: 'Canada Wildfires · 3D ECMWF ERA5 Wind' },
    '39588':     { dir: 'data/wind_mosaic',      label: 'Canada Wildfires · 3D ECMWF ERA5 Wind' },
    '39589':     { dir: 'data/wind_mosaic',      label: 'Canada Wildfires · 3D ECMWF ERA5 Wind' },
    blacksummer: { dir: 'data/wind_blacksummer', label: 'Black Summer · 10-Day 3D ERA5 Wind' },
  };

  let manifest = null;
  let cinemaBytes = null;     // Uint8Array: frames * cw * ch * 4
  let pinpointI16 = null;     // Int16Array: frames * N_pts * 5
  let loadedDir = null;
  let staticSwathTex = null;
  let windSwathTex = null;

  let windActive = false;
  let windPlaying = false;
  let windFrameF = 14.0;      // continuous float frame index [0 .. frames-1]
  const secondsPerDay = 60;
  let playback = null;
  let windSpeed = 1;
  let windRaf = 0;
  let lastTickMs = 0;
  let lastSideBuildMs = 0;
  let pinMesh = null;
  let pinGeoArr = null;
  let pinMetArr = null;

  function fmtUtc(h) {
    const wrapped = ((h % 24) + 24) % 24;
    let hh = Math.floor(wrapped);
    let mm = Math.round((wrapped - hh) * 60);
    if (mm >= 60) { hh = (hh + 1) % 24; mm = 0; }
    return String(hh).padStart(2, '0') + ':' + String(mm).padStart(2, '0') + ' UTC';
  }

  function fmtClock(m, tHr) {
    if (!m.multi_day) return `${m.date} · ${fmtUtc(tHr)}`;
    const baseMs = Date.parse(m.date + 'T00:00:00Z');
    const dt = new Date(baseMs + Math.round(tHr * 3600) * 1000);
    return `${dt.toISOString().slice(0, 10)} · ${dt.toISOString().slice(11, 16)} UTC`;
  }

  function syncSunUniforms() {
    const view = views[activeOrbitId] || views.mosaic;
    if (!windActive) {
      realSunDoy = view.doy || 154;
      if (!realSunOn) {
        realSunUtc = view.utc || 18.5;
      }
    }
    const ss = subsolarLatLon(realSunDoy, realSunUtc);
    const sunVec = geo(ss.lat, ss.lon);

    // Update Pinpoint Earth shader
    if (typeof earthMat !== 'undefined' && earthMat.uniforms && earthMat.uniforms.sunDir) {
      earthMat.uniforms.sunDir.value.copy(sunVec);
      earthMat.uniforms.useRealSun.value = realSunOn ? 1.0 : 0.0;
    }

    // Update Cinema Sunlight readout & Real Sun button states
    const btnSun = $('btn-real-sun');
    if (btnSun) btnSun.setAttribute('aria-pressed', String(realSunOn));
    const chkPinSun = $('chk-pin-realsun');
    if (chkPinSun) chkPinSun.checked = realSunOn;

    if (realSunOn) {
      const latS = `${Math.abs(ss.lat).toFixed(0)}°${ss.lat >= 0 ? 'N' : 'S'}`;
      const lonS = `${Math.abs(ss.lon).toFixed(0)}°${ss.lon >= 0 ? 'E' : 'W'}`;
      const ph = $('phase');
      if (ph) ph.textContent = `${fmtUtc(realSunUtc)} · ☀ ${latS} ${lonS}`;
      const ps = $('wind-sun-info');
      if (ps) ps.textContent = `☀ Subsolar ${latS}, ${lonS}`;
    } else {
      const ps = $('wind-sun-info');
      if (ps) ps.textContent = 'Manual sunlight';
    }
  }

  window.setRealSunMode = function(on, customUtc) {
    realSunOn = !!on;
    const view = views[activeOrbitId] || views.mosaic;
    realSunDoy = (windActive && manifest) ? manifest.doy : (view.doy || 154);
    if (typeof customUtc === 'number') realSunUtc = customUtc;
    else if (!windActive) realSunUtc = view.utc || 18.5;
    syncSunUniforms();
    if (cinema) requestWorld(false);
    else if (typeof requestPoints === 'function') requestPoints();
  };

  async function ensureWindData(dir) {
    if (loadedDir === dir && manifest && cinemaBytes && pinpointI16) return true;
    const msgEl = $('wind-status-msg');
    if (msgEl) msgEl.textContent = 'Loading GPU 3D wind frames…';
    const bust = '?t=' + Date.now();
    const [mRes, cRes, pRes] = await Promise.all([
      fetch(`${dir}/manifest.json${bust}`, { cache: 'no-store' }),
      fetch(`${dir}/cinema_frames.bin${bust}`, { cache: 'no-store' }),
      fetch(`${dir}/pinpoint_frames.bin${bust}`, { cache: 'no-store' }),
    ]);
    if (!mRes.ok || !cRes.ok || !pRes.ok) {
      throw new Error('3D wind frames not found at ' + dir + ' (run bin/wind-advect-gpu first).');
    }
    manifest = await mRes.json();
    cinemaBytes = new Uint8Array(await cRes.arrayBuffer());
    pinpointI16 = new Int16Array(await pRes.arrayBuffer());
    loadedDir = dir;
    if (msgEl) msgEl.textContent = '';
    buildPinpointWindMesh();
    renderOrbitMarkers();
    return true;
  }

  function buildPinpointWindMesh() {
    if (pinMesh) {
      scene.remove(pinMesh);
      pinMesh.geometry.dispose();
      pinMesh.material.dispose();
      pinMesh = null;
    }
    const n = manifest.pinpoint_count;
    pinGeoArr = new Float32Array(n * 3);
    pinMetArr = new Float32Array(n * 3);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pinGeoArr, 3));
    geom.setAttribute('aGeo', new THREE.BufferAttribute(pinGeoArr, 3));
    geom.setAttribute('aMetrics', new THREE.BufferAttribute(pinMetArr, 3));
    const mat = new THREE.ShaderMaterial({
      vertexShader: LAYER_VERT,
      fragmentShader: LAYER_FRAG,
      transparent: true,
      depthWrite: true,
      uniforms: {
        uExag:      sharedUniforms.uExag,
        uAltMin:    sharedUniforms.uAltMin,
        uAltMax:    sharedUniforms.uAltMax,
        uAaiMin:    sharedUniforms.uAaiMin,
        uPointSize: sharedUniforms.uPointSize,
        uColorMode: sharedUniforms.uColorMode,
        uLayerType: { value: 0 },
        uOpacity:   { value: 0.96 },
      },
    });
    pinMesh = new THREE.Points(geom, mat);
    pinMesh.frustumCulled = false;
    pinMesh.visible = false;
    scene.add(pinMesh);
  }

  function renderOrbitMarkers() {
    const el = $('wind-markers');
    if (!el || !manifest) return;
    el.innerHTML = '';
    const span = Math.max(1e-4, manifest.t_end - manifest.t_start);
    if (manifest.day_labels && manifest.day_labels.length) {
      manifest.day_labels.forEach((d) => {
        const pct = Math.max(0, Math.min(100, ((d.t - manifest.t_start) / span) * 100));
        const m = document.createElement('span');
        m.className = 'wind-tick';
        m.style.left = pct.toFixed(1) + '%';
        m.textContent = d.label;
        m.title = `Jump to ${d.label}`;
        m.onclick = () => {
          const f = ((d.t - manifest.t_start) / span) * (manifest.frames - 1);
          setWindFrame(Math.max(0, Math.min(manifest.frames - 1, f)), false);
        };
        el.appendChild(m);
      });
      return;
    }
    const labels = ['39588', '39589'];
    manifest.orbit_times.forEach((t, idx) => {
      const pct = Math.max(0, Math.min(100, ((t - manifest.t_start) / span) * 100));
      const m = document.createElement('span');
      m.className = 'wind-tick';
      m.style.left = pct.toFixed(1) + '%';
      m.textContent = labels[idx] || `Orb ${idx + 1}`;
      m.title = `Jump to Orbit ${labels[idx] || idx + 1} (${fmtUtc(t)})`;
      m.onclick = () => {
        const f = ((t - manifest.t_start) / span) * (manifest.frames - 1);
        setWindFrame(f, false);
      };
      el.appendChild(m);
    });
  }

  function ensureWindSwathTex() {
    if (!manifest) return null;
    if (windSwathTex && windSwathTex.image.width === manifest.tex_w && windSwathTex.image.height === manifest.tex_h) {
      return windSwathTex;
    }
    if (windSwathTex) windSwathTex.dispose();
    const buf = new Uint8Array(manifest.tex_w * manifest.tex_h * 4);
    const tex = new THREE.DataTexture(buf, manifest.tex_w, manifest.tex_h);
    tex.wrapS = THREE.RepeatWrapping;
    tex.minFilter = tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    windSwathTex = tex;
    return windSwathTex;
  }

  function captureStaticBackup() {
    if (optics.swath.value && optics.swath.value !== windSwathTex) {
      staticSwathTex = optics.swath.value;
    }
  }

  function restoreStaticSwath() {
    if (staticSwathTex) {
      optics.swath.value = staticSwathTex;
    }
    if (pinMesh) pinMesh.visible = false;
    if (activeLayerMeshes && activeLayerMeshes.ours_5band) {
      for (const m of activeLayerMeshes.ours_5band) m.visible = layerState.ours_5band.visible;
    }
  }

  function applyWindFrame(frameFloat) {
    if (!manifest || !cinemaBytes || !pinpointI16) return;
    const F = manifest.frames;
    const fc = Math.max(0, Math.min(F - 1, frameFloat));
    const f0 = Math.floor(fc);
    const f1 = Math.min(F - 1, f0 + 1);
    const alpha = fc - f0;

    // 1. Exact UTC timestamp & astronomical sun for this frame (multi-day calendar + solstice aware!)
    const t0 = manifest.frame_times[f0];
    const t1 = manifest.frame_times[f1];
    const tUtc = t0 + (t1 - t0) * alpha;
    const dayOff = manifest.multi_day ? Math.floor(tUtc / 24) : 0;
    realSunDoy = (((manifest.doy - 1 + dayOff) % 365) + 365) % 365 + 1;
    realSunUtc = ((tUtc % 24) + 24) % 24;
    syncSunUniforms();

    // Update UI clocks & scrubbers in BOTH Cinema and Pinpoint
    const clockTxt = fmtClock(manifest, tUtc);
    const wc = $('wind-clock'); if (wc) wc.textContent = clockTxt;
    const pc = $('pin-wind-clock'); if (pc) pc.textContent = clockTxt;
    const ws = $('wind-scrub');
    if (ws) {
      ws.value = String(fc.toFixed(2));
      ws.style.setProperty('--val', (100 * fc / Math.max(1, F - 1)).toFixed(2) + '%');
    }
    const ps = $('pin-wind-scrub'); if (ps) ps.value = String(fc.toFixed(2));

    // 2. Patch dedicated Cinema Wind DataTexture (supports full-globe 1024x512 OR 2048x1024 seamlessly!)
    const wTex = ensureWindSwathTex();
    if (wTex) {
      if (optics.swath.value !== wTex) {
        captureStaticBackup();
        optics.swath.value = wTex;
      }
      const [x0, y0, cw, ch] = manifest.crop;
      const W = manifest.tex_w;
      const dst = wTex.image.data;
      const frameStride = cw * ch * 4;
      const off0 = f0 * frameStride;
      const off1 = f1 * frameStride;
      if (alpha < 0.02 || f0 === f1) {
        if (x0 === 0 && cw === W) {
          dst.set(cinemaBytes.subarray(off0, off0 + frameStride), y0 * W * 4);
        } else {
          for (let y = 0; y < ch; y++) {
            const sOff = off0 + y * cw * 4;
            const dOff = ((y0 + y) * W + x0) * 4;
            dst.set(cinemaBytes.subarray(sOff, sOff + cw * 4), dOff);
          }
        }
      } else {
        const w0 = 1.0 - alpha, w1 = alpha;
        if (x0 === 0 && cw === W) {
          let s0 = off0, s1 = off1, d = y0 * W * 4;
          const end = off0 + frameStride;
          while (s0 < end) {
            dst[d++] = (cinemaBytes[s0++] * w0 + cinemaBytes[s1++] * w1) | 0;
          }
        } else {
          for (let y = 0; y < ch; y++) {
            let s0 = off0 + y * cw * 4;
            let s1 = off1 + y * cw * 4;
            let d  = ((y0 + y) * W + x0) * 4;
            const end = s0 + cw * 4;
            while (s0 < end) {
              dst[d++] = (cinemaBytes[s0++] * w0 + cinemaBytes[s1++] * w1) | 0;
            }
          }
        }
      }
      wTex.needsUpdate = true;
    }

    // 3. Update Pinpoint 3D live advected particle mesh!
    if (pinMesh && (!cinema || windActive)) {
      const n = manifest.pinpoint_count;
      const pStride = manifest.pinpoint_stride || 5;
      const stride = n * pStride;
      const o0 = f0 * stride;
      const o1 = f1 * stride;
      const w0 = 1.0 - alpha, w1 = alpha;
      for (let i = 0; i < n; i++) {
        const k0 = o0 + i * pStride;
        const k1 = o1 + i * pStride;
        const j = i * 3;
        const lat0 = pinpointI16[k0] * 0.01,     lat1 = pinpointI16[k1] * 0.01;
        const lon0 = pinpointI16[k0 + 1] * 0.01, lon1 = pinpointI16[k1 + 1] * 0.01;
        const z0   = pinpointI16[k0 + 2] * 0.001, z1  = pinpointI16[k1 + 2] * 0.001;
        const aod0 = pinpointI16[k0 + 3] * 0.001, aod1 = pinpointI16[k1 + 3] * 0.001;
        const aai0 = pinpointI16[k0 + 4] * 0.002, aai1 = pinpointI16[k1 + 4] * 0.002;
        const env0 = pStride >= 6 ? (pinpointI16[k0 + 5] * 0.0001) : 0.95;
        const env1 = pStride >= 6 ? (pinpointI16[k1 + 5] * 0.0001) : 0.95;
        const env  = env0 * w0 + env1 * w1;
        if (z0 <= 0.005 || z1 <= 0.005 || env <= 0.004) {
          pinGeoArr[j] = 0; pinGeoArr[j + 1] = 0; pinGeoArr[j + 2] = -5.0;
          pinMetArr[j] = 0; pinMetArr[j + 1] = -9.0; pinMetArr[j + 2] = 0.0;
        } else {
          let dlon = lon1 - lon0;
          if (dlon > 180.0) dlon -= 360.0;
          if (dlon < -180.0) dlon += 360.0;
          pinGeoArr[j]     = lat0 * w0 + lat1 * w1;
          pinGeoArr[j + 1] = lon0 + dlon * w1;
          pinGeoArr[j + 2] = z0 * w0 + z1 * w1;
          pinMetArr[j]     = aod0 * w0 + aod1 * w1;
          pinMetArr[j + 1] = aai0 * w0 + aai1 * w1;
          pinMetArr[j + 2] = env;
        }
      }
      pinMesh.geometry.attributes.aGeo.needsUpdate = true;
      pinMesh.geometry.attributes.aMetrics.needsUpdate = true;
      pinMesh.material.uniforms.uOpacity.value = layerState.ours_5band ? layerState.ours_5band.opacity : 0.96;
      pinMesh.visible = layerState.ours_5band ? layerState.ours_5band.visible : true;
      if (activeLayerMeshes && activeLayerMeshes.ours_5band) {
        for (const m of activeLayerMeshes.ours_5band) m.visible = false;
      }
    }

    // 4. Keep Side View live-animated during 3D Wind playback!
    if (cinema && typeof sideOn !== 'undefined' && sideOn && pinMesh) {
      const nowMs = performance.now();
      if (!windPlaying || nowMs - lastSideBuildMs > 85) {
        lastSideBuildMs = nowMs;
        const savedSources = sources;
        sources = [{ meshes: { ours_5band: pinMesh }, ground: null }];
        try { buildProfile(); } finally { sources = savedSources; }
      }
    }

    if (cinema) {
      // Full crisp resolution & raymarching quality during playback (only preview-res while actively dragging)
      drawWorld(typeof contacts !== 'undefined' && contacts.size > 0);
    } else if (typeof requestPoints === 'function') {
      requestPoints();
    }
  }

  function setWindFrame(f, keepPlaying) {
    if (!keepPlaying) pauseWind();
    windFrameF = f;
    applyWindFrame(windFrameF);
  }

  function windLoop(now) {
    if (!windPlaying || !windActive) { windRaf = 0; return; }
    const dt = Math.max(0, now - lastTickMs) * 0.001;
    lastTickMs = now;
    const end = manifest.frames - 1;
    // Fractional frames keep motion smooth even below two source frames per second.
    windFrameF = end > 0 ? (windFrameF + dt * end * windSpeed / playback.seconds) % end : 0;
    applyWindFrame(windFrameF);
    windRaf = requestAnimationFrame(windLoop);
  }

  document.addEventListener('visibilitychange', () => {
    if (windPlaying) lastTickMs = performance.now();
  });

  function playbackFor(m) {
    if (!m.multi_day) return { seconds: 8.5, maxSpeed: 4 };
    // Manifest times are hours from midnight, including partial first and last days.
    return { seconds: (m.t_end - m.t_start) / 24 * secondsPerDay, maxSpeed: 6 };
  }

  function setWindSpeed(speed) {
    windSpeed = speed;
    const button = $('wind-speed');
    button.textContent = speed + '×';
    const seconds = playback.seconds / speed;
    const rounded = Math.round(seconds);
    const duration = manifest.multi_day
      ? `${secondsPerDay / speed} seconds per day · ${Math.floor(rounded / 60)}m ${rounded % 60}s`
      : `${+seconds.toFixed(1)} seconds`;
    button.title = `Playback speed ${speed}× · ${duration} per loop`;
    button.setAttribute('aria-label', button.title);
  }

  function playWind() {
    if (!windActive) return;
    if (typeof stopMotion === 'function') stopMotion();
    windPlaying = true;
    lastTickMs = performance.now();
    updatePlayButtons();
    if (!windRaf) windRaf = requestAnimationFrame(windLoop);
  }

  function pauseWind() {
    windPlaying = false;
    cancelAnimationFrame(windRaf);
    windRaf = 0;
    updatePlayButtons();
    if (windActive && cinema) drawWorld(false);
  }

  function updatePlayButtons() {
    const b1 = $('wind-play');
    if (b1) b1.textContent = windPlaying ? '⏸ Pause' : '▶ Play';
    const b2 = $('pin-wind-play');
    if (b2) {
      b2.textContent = windPlaying ? '⏸ Pause 3D Wind' : '▶ Play 3D Wind';
      b2.classList.toggle('active', windActive);
    }
    const bTop = $('btn-wind-cinema');
    if (bTop) bTop.setAttribute('aria-pressed', String(windActive));
  }

  async function toggleWindMode(forceState) {
    const target = (typeof forceState === 'boolean') ? forceState : !windActive;
    if (!target) {
      pauseWind();
      windActive = false;
      restoreStaticSwath();
      const bar = $('wind-bar'); if (bar) bar.hidden = true;
      updatePlayButtons();
      syncSunUniforms();
      if (cinema) requestWorld(false);
      else if (typeof requestPoints === 'function') requestPoints();
      return;
    }

    // Ensure Canada Mosaic scene is active when launching wind playback from Sahara
    if (!WIND_SETS[activeOrbitId]) {
      await switchOrbit('mosaic');
    }
    const cfg = WIND_SETS[activeOrbitId] || WIND_SETS.mosaic;
    const prevDir = loadedDir;
    try {
      await ensureWindData(cfg.dir);
    } catch (err) {
      if (typeof message === 'function') message(err.message);
      console.error(err);
      return;
    }
    if (prevDir !== cfg.dir) {
      playback = playbackFor(manifest);
      setWindSpeed(1);
      windFrameF = manifest.multi_day ? Math.round(manifest.frames * 0.34) : Math.round(manifest.frames * 0.30);
    }
    captureStaticBackup();
    windActive = true;
    realSunOn = true;
    const bar = $('wind-bar'); if (bar) bar.hidden = false;
    const ws = $('wind-scrub'); if (ws) ws.max = String(manifest.frames - 1);
    const ps = $('pin-wind-scrub'); if (ps) ps.max = String(manifest.frames - 1);
    applyWindFrame(windFrameF);
    playWind();
  }

  // Hook into existing sunlight slider so manual drag turns off Real Sun cleanly
  const lightSlider = $('light');
  if (lightSlider) {
    lightSlider.addEventListener('input', () => {
      if (realSunOn) {
        realSunOn = false;
        syncSunUniforms();
      }
    }, true);
  }
  const dayBtn = $('day'), nightBtn = $('night');
  if (dayBtn) dayBtn.addEventListener('click', () => { realSunOn = false; syncSunUniforms(); }, true);
  if (nightBtn) nightBtn.addEventListener('click', () => { realSunOn = false; syncSunUniforms(); }, true);

  // Hook into Cinema / Pinpoint mode switching so Pinpoint wind mesh syncs immediately!
  const origCinemaBtn = $('cinema'), origPinBtn = $('pinpoint');
  if (origCinemaBtn) origCinemaBtn.addEventListener('click', () => {
    setTimeout(() => { if (windActive) applyWindFrame(windFrameF); else syncSunUniforms(); }, 30);
  });
  if (origPinBtn) origPinBtn.addEventListener('click', () => {
    setTimeout(() => { if (windActive) applyWindFrame(windFrameF); else syncSunUniforms(); }, 30);
  });

  // Hook orbit changes to reset static backup cleanly
  const origOpenLandscape = window.openLandscape;
  if (typeof origOpenLandscape === 'function') {
    window.openLandscape = function(id, entries) {
      if (windActive) toggleWindMode(false);
      staticSwathTex = null;
      const ret = origOpenLandscape.apply(this, arguments);
      captureStaticBackup();
      syncSunUniforms();
      return ret;
    };
  }

  // Wire UI buttons once DOM is ready
  function bindUI() {
    const bTop = $('btn-wind-cinema');
    if (bTop) bTop.onclick = () => toggleWindMode();

    const bPlay = $('wind-play');
    if (bPlay) bPlay.onclick = () => (windPlaying ? pauseWind() : playWind());

    const bClose = $('wind-close');
    if (bClose) bClose.onclick = () => toggleWindMode(false);

    const bSpd = $('wind-speed');
    if (bSpd) bSpd.onclick = () => setWindSpeed(windSpeed % playback.maxSpeed + 1);

    const ws = $('wind-scrub');
    if (ws) ws.oninput = (e) => setWindFrame(parseFloat(e.target.value), false);

    const bRealSun = $('btn-real-sun');
    if (bRealSun) bRealSun.onclick = () => window.setRealSunMode(!realSunOn);

    // Pinpoint HUD controls
    const bpPlay = $('pin-wind-play');
    if (bpPlay) bpPlay.onclick = () => {
      if (!windActive) toggleWindMode(true);
      else (windPlaying ? pauseWind() : playWind());
    };
    const bpStop = $('pin-wind-stop');
    if (bpStop) bpStop.onclick = () => toggleWindMode(false);

    const ps = $('pin-wind-scrub');
    if (ps) ps.oninput = (e) => {
      if (!windActive) toggleWindMode(true).then(() => setWindFrame(parseFloat(e.target.value), false));
      else setWindFrame(parseFloat(e.target.value), false);
    };

    const chkPinSun = $('chk-pin-realsun');
    if (chkPinSun) chkPinSun.onchange = (e) => window.setRealSunMode(e.target.checked);
  }

  bindUI();
  window.windPlayer = { toggle: toggleWindMode, play: playWind, pause: pauseWind, setFrame: setWindFrame };
})();
