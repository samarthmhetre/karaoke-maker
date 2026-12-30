// Audio engine: vocal separation (Spleeter 2-stem), key estimate, pitch/tempo render, MP3 encoding.
const N = 4096, HOP = 1024, HALF = N / 2, BINS = 1024, FRAMES = 512;
const MODEL_BYTES = 39362041, WASM_BYTES = 11246032;
const say = (type, data = {}, transfer = []) => postMessage({ type, ...data }, transfer);

const win = Float32Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N));
const cosT = Float64Array.from({ length: HALF }, (_, i) => Math.cos(2 * Math.PI * i / N));
const sinT = Float64Array.from({ length: HALF }, (_, i) => Math.sin(2 * Math.PI * i / N));
const rev = new Uint16Array(N);
for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < 12; b++) if (i >> b & 1) r |= 1 << (11 - b); rev[i] = r; }

// In-place complex FFT. The left channel sits in re and the right in im, so one FFT does both.
function fft(re, im, inverse) {
  for (let i = 0; i < N; i++) {
    const j = rev[i];
    if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let size = 2; size <= N; size *= 2) {
    const h = size / 2, step = N / size;
    for (let k = 0; k < h; k++) {
      const c = cosT[k * step], s = inverse ? sinT[k * step] : -sinT[k * step];
      for (let a = k; a < N; a += size) {
        const b = a + h, x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c;
        re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
      }
    }
  }
}

let sessions = null;
let got = 0;
async function grab(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error('Could not load ' + url + ' (' + res.status + ')');
  const reader = res.body.getReader(), parts = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); size += value.length; got += value.length;
    say('progress', { stage: 'load', done: Math.min(1, got / (MODEL_BYTES + WASM_BYTES)) });
  }
  const all = new Uint8Array(size);
  let at = 0;
  for (const p of parts) { all.set(p, at); at += p.length; }
  return all;
}
async function loadModels() {
  if (sessions) return sessions;
  got = 0;
  importScripts('lib/ort.wasm.min.js');
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  ort.env.wasm.wasmPaths = { mjs: new URL('lib/ort-wasm-simd-threaded.mjs', location.href).href };
  ort.env.wasm.wasmBinary = (await grab('lib/ort-wasm-simd-threaded.wasm')).buffer;
  const opt = { executionProviders: ['wasm'], enableMemPattern: false };
  const vocals = await ort.InferenceSession.create(await grab('model/vocals.onnx'), opt);
  const music = await ort.InferenceSession.create(await grab('model/music.onnx'), opt);
  return sessions = { vocals, music };
}

function findKey(chroma) {
  const maj = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
  const min = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
  const corr = (p, t) => {
    const mp = p.reduce((a, b) => a + b) / 12, mc = chroma.reduce((a, b) => a + b) / 12;
    let n = 0, a = 0, b = 0;
    for (let i = 0; i < 12; i++) { const x = p[i] - mp, y = chroma[(i + t) % 12] - mc; n += x * y; a += x * x; b += y * y; }
    return n / Math.sqrt(a * b || 1);
  };
  let best = { r: -2 };
  for (let t = 0; t < 12; t++) for (const [minor, p] of [[0, maj], [1, min]]) {
    const r = corr(p, t); if (r > best.r) best = { r, tonic: t, minor };
  }
  return best;
}
function keyOf(L, R) {
  const chroma = new Array(12).fill(0), re = new Float64Array(N), im = new Float64Array(N);
  const step = Math.max(N, Math.floor(L.length / 1500));
  for (let at = 0; at + N <= L.length; at += step) {
    for (let i = 0; i < N; i++) { re[i] = (L[at + i] + R[at + i]) * win[i]; im[i] = 0; }
    fft(re, im);
    const c = new Array(12).fill(0); let sum = 0, p = 0, m = Math.hypot(re[11], im[11]);
    for (let k = 12; k < 190; k++) {            // about 130 Hz to 2 kHz, spectral peaks only
      const n = Math.hypot(re[k + 1], im[k + 1]);
      if (m > p && m >= n) {
        const f = (k + 0.5 * (p - n) / (p - 2 * m + n || 1)) * 44100 / N;
        c[((Math.round(12 * Math.log2(f / 440)) + 9) % 12 + 12) % 12] += m; sum += m;
      }
      p = m; m = n;
    }
    if (sum > 1) for (let i = 0; i < 12; i++) chroma[i] += c[i] / sum;
  }
  return findKey(chroma);
}

async function separate(L, R) {
  const { vocals, music } = await loadModels();
  const len = L.length, pad = N - HOP;
  const total = Math.ceil((len + pad) / HOP);
  const outL = new Float32Array(len), outR = new Float32Array(len);
  const X = new Float64Array(FRAMES * N), Y = new Float64Array(FRAMES * N);
  const t0 = performance.now();
  for (let start = 0; start < total; start += FRAMES) {
    const mag = new Float32Array(2 * FRAMES * BINS), count = Math.min(FRAMES, total - start);
    for (let f = 0; f < count; f++) {
      const re = X.subarray(f * N, f * N + N), im = Y.subarray(f * N, f * N + N), at = (start + f) * HOP - pad;
      for (let i = 0; i < N; i++) { const j = at + i, w = win[i], ok = j >= 0 && j < len; re[i] = ok ? L[j] * w : 0; im[i] = ok ? R[j] * w : 0; }
      fft(re, im);
      for (let k = 0; k < BINS; k++) {
        const m = (N - k) % N, a = re[k], b = im[k], c = re[m], d = im[m];
        mag[f * BINS + k] = Math.hypot(a + c, b - d) / 2;
        mag[(FRAMES + f) * BINS + k] = Math.hypot(b + d, c - a) / 2;
      }
    }
    const x = new ort.Tensor('float32', mag, [2, 1, FRAMES, BINS]);
    const v = (await vocals.run({ x })).y, a = (await music.run({ x })).y;
    const V = v.data, A = a.data;
    for (let f = 0; f < count; f++) {
      const re = X.subarray(f * N, f * N + N), im = Y.subarray(f * N, f * N + N), at = (start + f) * HOP - pad;
      const ml = f * BINS, mr = (FRAMES + f) * BINS;
      const mask = i => { const p = A[i] * A[i], q = V[i] * V[i]; return (p + 5e-11) / (p + q + 1e-10); };
      let hl = 0, hr = 0;                       // above 11 kHz the model is blind: reuse the top band's average
      for (let k = 768; k < BINS; k++) { hl += mask(ml + k); hr += mask(mr + k); }
      hl /= 256; hr /= 256;
      for (let k = 0; k <= HALF; k++) {
        const m = (N - k) % N, a0 = re[k], b0 = im[k], c0 = re[m], d0 = im[m];
        const gl = k < BINS ? mask(ml + k) : hl, gr = k < BINS ? mask(mr + k) : hr;
        const lr = (a0 + c0) / 2 * gl, li = (b0 - d0) / 2 * gl, rr = (b0 + d0) / 2 * gr, ri = (c0 - a0) / 2 * gr;
        re[k] = lr - ri; im[k] = li + rr; re[m] = lr + ri; im[m] = rr - li;
      }
      fft(re, im, true);
      for (let i = 0; i < N; i++) { const j = at + i; if (j >= 0 && j < len) { const w = win[i] / (N * 1.5); outL[j] += re[i] * w; outR[j] += im[i] * w; } }
    }
    v.dispose?.(); a.dispose?.();
    const done = Math.min(1, (start + count) / total);
    say('progress', { stage: 'split', done, left: (performance.now() - t0) / 1000 * (1 - done) / done });
  }
  return [outL, outR];
}

// Quick mode: cancel whatever is identical in both channels, but keep the bass.
function quick(L, R) {
  const a = 1 - Math.exp(-2 * Math.PI * 160 / 44100), l = new Float32Array(L.length), r = new Float32Array(L.length);
  let p = 0, q = 0;
  for (let i = 0; i < L.length; i++) {
    p += a * ((L[i] + R[i]) / 2 - p); q += a * (p - q);
    const s = (L[i] - R[i]) * 0.8; l[i] = q + s; r[i] = q - s;
  }
  return [l, r];
}

let core = null;
async function render(L, R, semitones, rate) {
  if (typeof lamejs === 'undefined') importScripts('lib/lame.js');
  const enc = new lamejs.Mp3Encoder(2, 44100, 192), out = [];
  const S = 1152, total = Math.floor(L.length / rate);
  let ql = new Int16Array(S), qr = new Int16Array(S), n = 0, made = 0, last = 0;
  const push = (l, r) => {
    for (let i = 0; i < l.length && made < total; i++, made++) {
      ql[n] = Math.max(-1, Math.min(1, l[i])) * 32767; qr[n++] = Math.max(-1, Math.min(1, r[i])) * 32767;
      if (n === S) { const b = enc.encodeBuffer(ql, qr); if (b.length) out.push(new Uint8Array(b)); n = 0; }
    }
    if (made - last > 220500) { last = made; say('progress', { stage: 'mp3', done: made / total }); }
  };
  if (!semitones && rate === 1) for (let i = 0; i < L.length; i += 8192) push(L.subarray(i, i + 8192), R.subarray(i, i + 8192));
  else {
    if (!core) { importScripts('lib/stretch-core.js'); core = await SignalsmithStretch(); core._main(); }
    core._presetDefault(2, 44100); core._reset();
    core._setTransposeSemitones(semitones, 8000 / 44100);
    const inLat = core._inputLatency(), outLat = core._outputLatency(), size = Math.max(4096, inLat + outLat);
    const ptr = core._setBuffers(2, size);
    const feed = (from, count) => [L, R].forEach((src, c) => {
      const b = new Float32Array(core.HEAP8.buffer, ptr + size * 4 * c, count);
      for (let i = 0; i < count; i++) b[i] = src[from + i] || 0;
    });
    const primed = inLat + outLat;
    feed(inLat - primed, primed); core._seek(primed, rate);
    const B = 1024; let skip = outLat, inPos = 0, k = 0;
    while (made < total) {
      const next = Math.round(++k * B * rate), cnt = next - inPos;
      feed(inLat + inPos, cnt); core._process(cnt, B); inPos = next;
      const g = c => new Float32Array(core.HEAP8.buffer, ptr + size * 4 * (2 + c), B);
      const cut = Math.min(skip, B); skip -= cut;
      push(g(0).subarray(cut), g(1).subarray(cut));
    }
  }
  if (n) out.push(new Uint8Array(enc.encodeBuffer(ql.slice(0, n), qr.slice(0, n))));
  out.push(new Uint8Array(enc.flush()));
  return new Blob(out, { type: 'audio/mpeg' });
}

onmessage = async ({ data: d }) => {
  try {
    if (d.type === 'split') {
      say('key', keyOf(d.L, d.R));
      const [l, r] = d.quick ? quick(d.L, d.R) : await separate(d.L, d.R);
      say('split', { L: l, R: r }, [l.buffer, r.buffer]);
    } else say('mp3', { blob: await render(d.L, d.R, d.semitones, d.rate) });
  } catch (e) { say('error', { during: d.type, message: String(e?.message || e) }); }
};
