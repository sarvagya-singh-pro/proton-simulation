'use client';

import { useEffect, useRef, useState } from 'react';
import * as ort from 'onnxruntime-web';

// Optical penetration depths (Bashkatov et al. 2005, approximate)
const DELTA: Record<number, number> = {
  450: Math.sqrt(3 / (0.40 * 2.00)),
  550: Math.sqrt(3 / (0.30 * 1.65)),
  650: Math.sqrt(3 / (0.20 * 1.35)),
};

export default function Home() {
  const [sessions, setSessions] = useState<Record<number, ort.InferenceSession>>({});
  const [activeWl, setActiveWl] = useState(450);
  const [logs, setLogs] = useState<string[]>([]);
  const [sigma, setSigma] = useState(0.5);
  const [maxDepth, setMaxDepth] = useState(15);
  const [gridSize, setGridSize] = useState(150);
  const [outputVisible, setOutputVisible] = useState(false);
  const [stats, setStats] = useState({ wl: '—', delta: '—', time: '—', points: '—' });

  const mapCanvasRef = useRef<HTMLCanvasElement>(null);
  const profileCanvasRef = useRef<HTMLCanvasElement>(null);

  const addLog = (msg: string, cls = '') => {
    setLogs(prev => [...prev.slice(-3), `${cls ? '[' + cls + '] ' : ''}${msg}`]);
  };

  // Load all models from the root of public/ (not /models/)
  useEffect(() => {
    const loadModels = async () => {
      for (const wl of [450, 550, 650]) {
        try {
          addLog(`Loading ${wl} nm model...`, '');

          // 1. Fetch the ONNX file from root (e.g. /pinn_450nm.onnx)
          const modelResponse = await fetch(`/pinn_${wl}nm.onnx`);
          if (!modelResponse.ok) throw new Error(`HTTP ${modelResponse.status} for pinn_${wl}nm.onnx`);
          const modelBuffer = await modelResponse.arrayBuffer();

          // 2. Fetch the corresponding external data file (e.g. /pinn_450nm.onnx.data)
          const externalData: { data: Uint8Array; path: string }[] = [];
          try {
            const dataResponse = await fetch(`/pinn_${wl}nm.onnx.data`);
            if (dataResponse.ok) {
              const dataBuffer = await dataResponse.arrayBuffer();
              externalData.push({
                data: new Uint8Array(dataBuffer),
                path: `pinn_${wl}nm.onnx.data`, // must match exactly what the ONNX expects
              });
              addLog(`External data found for ${wl} nm`, 'ok');
            } else {
              addLog(`No external data for ${wl} nm – assuming embedded`, '');
            }
          } catch (e) {
            // No external data file – model may be self-contained
          }

          // 3. Create the inference session
          const session = await ort.InferenceSession.create(modelBuffer, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all',
            externalData: externalData.length > 0 ? externalData : undefined,
          });

          setSessions(prev => ({ ...prev, [wl]: session }));
          addLog(`${wl} nm loaded (${(modelBuffer.byteLength / 1024).toFixed(0)} KB)`, 'ok');
        } catch (err) {
          addLog(`${wl} nm failed: ${err instanceof Error ? err.message : String(err)}`, 'err');
        }
      }
    };
    loadModels();
  }, []);

  // Check if active model is ready
  const isReady = activeWl in sessions;

  // Wavelength tabs
  const handleWlTab = (wl: number) => setActiveWl(wl);

  // Run inference
  const runInference = async () => {
    if (!isReady) return;

    const session = sessions[activeWl];
    const n = gridSize;
    const latRange = 8;
    const N = n * n;

    // Build coordinate tensor
    const coords = new Float32Array(N * 2);
    const xs = linspace(-latRange / 2, latRange / 2, n);
    const zs = linspace(0, maxDepth, n);
    let idx = 0;
    for (let xi = 0; xi < n; xi++) {
      for (let zi = 0; zi < n; zi++) {
        coords[idx++] = xs[xi];
        coords[idx++] = zs[zi];
      }
    }
    const tensor = new ort.Tensor('float32', coords, [N, 2]);

    const t0 = performance.now();
    const out = await session.run({ coords: tensor });
    const ms = (performance.now() - t0).toFixed(1);

    // Get output tensor (assumes first/only output)
    const key = Object.keys(out)[0];
    const phi = out[key].data as Float32Array;

    // Render canvases
    renderMap(phi, n);
    renderProfile(phi, n, zs, DELTA[activeWl]);

    setOutputVisible(true);
    setStats({
      wl: activeWl + ' nm',
      delta: DELTA[activeWl].toFixed(2),
      time: ms + ' ms',
      points: (N / 1000).toFixed(0) + 'k',
    });

    addLog(`${activeWl} nm · ${n}×${n} · ${ms} ms`, 'ok');
  };

  // Helper: linear space
  const linspace = (a: number, b: number, n: number): Float32Array => {
    const arr = new Float32Array(n);
    for (let i = 0; i < n; i++) arr[i] = a + (b - a) * i / (n - 1);
    return arr;
  };

  // Colormap
  const colormap = (t: number): [number, number, number] => {
    t = Math.max(0, Math.min(1, t));
    const stops: [number, number, number][] = [
      [15, 15, 15],
      [26, 39, 68],
      [21, 78, 122],
      [14, 122, 171],
      [43, 175, 212],
      [115, 212, 232],
      [240, 233, 106],
      [240, 160, 48],
      [232, 48, 32],
    ];
    const s = t * (stops.length - 1);
    const i = Math.min(Math.floor(s), stops.length - 2);
    const f = s - i;
    return [
      Math.round(stops[i][0] + (stops[i + 1][0] - stops[i][0]) * f),
      Math.round(stops[i][1] + (stops[i + 1][1] - stops[i][1]) * f),
      Math.round(stops[i][2] + (stops[i + 1][2] - stops[i][2]) * f),
    ];
  };

  // Render fluence map
  const renderMap = (phi: Float32Array, n: number) => {
    const canvas = mapCanvasRef.current;
    if (!canvas) return;
    canvas.width = n;
    canvas.height = n;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(n, n);

    // Log transform
    let lmin = Infinity, lmax = -Infinity;
    const lv = new Float32Array(n * n);
    for (let i = 0; i < n * n; i++) {
      lv[i] = Math.log(Math.max(phi[i], 1e-9));
      if (lv[i] < lmin) lmin = lv[i];
      if (lv[i] > lmax) lmax = lv[i];
    }
    const rng = lmax - lmin || 1;

    // phi is x-major: phi[xi * n + zi]
    for (let zi = 0; zi < n; zi++) {
      for (let xi = 0; xi < n; xi++) {
        const t = (lv[xi * n + zi] - lmin) / rng;
        const rgb = colormap(t);
        const px = (zi * n + xi) * 4;
        img.data[px] = rgb[0];
        img.data[px + 1] = rgb[1];
        img.data[px + 2] = rgb[2];
        img.data[px + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  };

  // Render depth profile
  const renderProfile = (phi: Float32Array, n: number, zs: Float32Array, delta: number) => {
    const canvas = profileCanvasRef.current;
    if (!canvas) return;
    const W = 300, H = 260;
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = '#fafaf9';
    ctx.fillRect(0, 0, W, H);

    const pad = { t: 16, r: 16, b: 32, l: 40 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;

    // Centre x profile (xi = n/2)
    const cx = Math.floor(n / 2);
    const prof = Array.from({ length: n }, (_, i) => phi[cx * n + i]);
    const pmax = Math.max(...prof) || 1;
    const pn = prof.map(v => v / pmax);

    // Beer-Lambert
    const blN = zs.map(z => Math.exp(-z / delta));
    const bmax = blN[0] || 1;
    const blNorm = blN.map(v => v / bmax);

    const LOG_MIN = -5;
    const yS = (v: number) => pad.t + ch * (1 - (Math.log10(Math.max(v, 1e-5)) - LOG_MIN) / (0 - LOG_MIN));
    const xS = (i: number) => pad.l + cw * i / (n - 1);

    // Grid
    ctx.strokeStyle = '#e7e5e4';
    ctx.lineWidth = 1;
    for (let d = -4; d <= 0; d++) {
      const y = yS(Math.pow(10, d));
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + cw, y);
      ctx.stroke();
    }

    // Beer-Lambert (dashed)
    ctx.strokeStyle = '#a8a29e';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    blNorm.forEach((v, i) => {
      const y = yS(v);
      if (i === 0) ctx.moveTo(xS(i), y);
      else ctx.lineTo(xS(i), y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // PINN
    ctx.strokeStyle = '#111110';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    pn.forEach((v, i) => {
      const y = yS(v);
      if (i === 0) ctx.moveTo(xS(i), y);
      else ctx.lineTo(xS(i), y);
    });
    ctx.stroke();

    // Axis labels
    ctx.fillStyle = '#a8a29e';
    ctx.font = '9px Geist Mono, monospace';
    ctx.textAlign = 'right';
    for (let d = -4; d <= 0; d++) {
      ctx.fillText('10' + (d < 0 ? d : '⁰'), pad.l - 4, yS(Math.pow(10, d)) + 3);
    }
    ctx.textAlign = 'center';
    ctx.fillText('depth z (mm)', pad.l + cw / 2, H - 4);

    // Legend
    ctx.textAlign = 'left';
    ctx.font = '9px Geist Mono, monospace';
    ctx.fillStyle = '#111110';
    ctx.fillText('PINN', pad.l + 4, pad.t + 12);
    ctx.fillStyle = '#a8a29e';
    ctx.fillText('Beer-Lambert', pad.l + 44, pad.t + 12);
  };

  return (
    <div className="page">
      <header>
        <div className="site-name">Photon<em>Net</em></div>
        <div className="site-desc">Physics-informed neural network · tissue optics · visible spectrum</div>
      </header>

      {/* Models status */}
      <section className="loader">
        <div className="label">Models</div>
        <div className="model-row">
          {[450, 550, 650].map(wl => (
            <div
              key={wl}
              className={`model-cell ${sessions[wl] ? 'loaded' : ''}`}
            >
              <div className="cell-wl">{wl} nm</div>
              <div className="cell-status">
                {sessions[wl] ? 'loaded' : 'loading...'}
              </div>
            </div>
          ))}
        </div>
        <div id="log-area">
          {logs.map((log, i) => (
            <div key={i} className="log-line">{log}</div>
          ))}
        </div>
      </section>

      {/* Controls */}
      <section className="controls">
        <div className="label">Parameters</div>
        <div className="ctrl-grid">
          <div className="ctrl-item">
            <div className="ctrl-label">Wavelength</div>
            <div className="wl-tabs">
              <button
                className={`wl-tab ${activeWl === 450 ? 'active' : ''}`}
                onClick={() => handleWlTab(450)}
              >
                450
              </button>
              <button
                className={`wl-tab ${activeWl === 550 ? 'active' : ''}`}
                onClick={() => handleWlTab(550)}
              >
                550
              </button>
              <button
                className={`wl-tab ${activeWl === 650 ? 'active' : ''}`}
                onClick={() => handleWlTab(650)}
              >
                650
              </button>
            </div>
          </div>

          <div className="ctrl-item">
            <div className="ctrl-label">
              Beam width σ
              <span className="ctrl-val">{sigma.toFixed(1)} mm</span>
            </div>
            <input
              type="range"
              min="0.1"
              max="3"
              step="0.1"
              value={sigma}
              onChange={e => setSigma(parseFloat(e.target.value))}
            />
          </div>

          <div className="ctrl-item">
            <div className="ctrl-label">
              Depth
              <span className="ctrl-val">{maxDepth} mm</span>
            </div>
            <input
              type="range"
              min="4"
              max="20"
              step="1"
              value={maxDepth}
              onChange={e => setMaxDepth(parseInt(e.target.value))}
            />
          </div>

          <div className="ctrl-item">
            <div className="ctrl-label">
              Grid
              <span className="ctrl-val">{gridSize} × {gridSize}</span>
            </div>
            <input
              type="range"
              min="50"
              max="200"
              step="25"
              value={gridSize}
              onChange={e => setGridSize(parseInt(e.target.value))}
            />
          </div>
        </div>

        <button
          className="run-btn"
          disabled={!isReady}
          onClick={runInference}
        >
          Run simulation
        </button>
      </section>

      {/* Output */}
      <section className={`output ${outputVisible ? 'visible' : ''}`}>
        <div className="label">Output</div>
        <div className="output-grid">
          <div className="canvas-block">
            <div className="canvas-label">Fluence map Φ(x, z)</div>
            <canvas ref={mapCanvasRef}></canvas>
            <div style={{ marginTop: 10 }}>
              <div className="colorbar"></div>
              <div className="colorbar-labels">
                <span>low</span>
                <span>log Φ</span>
                <span>high</span>
              </div>
            </div>
          </div>
          <div className="canvas-block">
            <div className="canvas-label">Depth profile x ≈ 0</div>
            <canvas ref={profileCanvasRef}></canvas>
          </div>
        </div>

        <div className="stats">
          <div className="stat">
            <div className="stat-val">{stats.wl}</div>
            <div className="stat-key">wavelength</div>
          </div>
          <div className="stat">
            <div className="stat-val">{stats.delta}</div>
            <div className="stat-key">δ (mm)</div>
          </div>
          <div className="stat">
            <div className="stat-val">{stats.time}</div>
            <div className="stat-key">inference</div>
          </div>
          <div className="stat">
            <div className="stat-val">{stats.points}</div>
            <div className="stat-key">grid points</div>
          </div>
        </div>
      </section>

      <footer>
        <span>Sarvagya Singh · DPS Bokaro · 2025</span>
        <span>Bashkatov et al. 2005 · Beer-Lambert supervision · PDE regularisation</span>
      </footer>
    </div>
  );
}