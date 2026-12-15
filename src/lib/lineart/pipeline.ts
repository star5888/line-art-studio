/**
 * Line-art vectorisation pipeline. Pure TypeScript, no DOM: it runs in a Web Worker
 * (and on the main thread as a fallback), and is unit-tested directly.
 *
 * photo -> grey -> lighting-normalised -> ink mask -> cleaned mask
 *       -> (centre lines of thin strokes + contours of solid shapes) -> Bézier paths
 */

export type Mode = "outline" | "detail" | "bw" | "simplify" | "invert";
export type LineStyle = "auto" | "center" | "contour";

export interface ProcessParams {
  mode: Mode;
  /** 0–100, 50 = automatic threshold. Higher keeps more (lighter) ink. */
  threshold: number;
  /** 0–100, higher keeps smaller details. */
  detail: number;
  /** 0–100, higher gives smoother, simpler paths. */
  smoothing: number;
  lineStyle: LineStyle;
}

export interface VecPath {
  d: string;
  kind: "fill" | "stroke";
}

export interface ProcessResult {
  width: number;
  height: number;
  paths: VecPath[];
  nodeCount: number;
}

export interface Prepared {
  w: number;
  h: number;
  /** Lighting-normalised grey image, 255 = paper. */
  norm: Uint8Array;
  otsu: number;
  inverted: boolean;
}

export type ProgressFn = (pct: number, label: string) => void;

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

/* ------------------------------------------------------------------ */
/* Stage 1: grey + lighting normalisation (done once per image)        */
/* ------------------------------------------------------------------ */

export function prepare(rgba: Uint8ClampedArray, w: number, h: number): Prepared {
  const n = w * h;
  const gray = new Uint8Array(n);

  // Transparent artwork: pick the matte that makes the artwork visible.
  let transparent = 0;
  let opaqueSum = 0;
  let opaqueCount = 0;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    if (rgba[j + 3]! < 128) transparent++;
    else {
      opaqueSum += 0.299 * rgba[j]! + 0.587 * rgba[j + 1]! + 0.114 * rgba[j + 2]!;
      opaqueCount++;
    }
  }
  const matte =
    transparent > n * 0.05 && opaqueCount > 0 && opaqueSum / opaqueCount > 170 ? 0 : 255;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const a = rgba[j + 3]!;
    const l = 0.299 * rgba[j]! + 0.587 * rgba[j + 1]! + 0.114 * rgba[j + 2]!;
    gray[i] = (l * a + matte * (255 - a)) / 255;
  }

  // Light artwork on a dark ground: invert so ink is always dark.
  const ring = Math.max(1, Math.round(Math.min(w, h) * 0.02));
  const hist = new Uint32Array(256);
  let borderCount = 0;
  for (let y = 0; y < h; y++) {
    const edgeRow = y < ring || y >= h - ring;
    for (let x = 0; x < w; x++) {
      if (edgeRow || x < ring || x >= w - ring) {
        hist[gray[y * w + x]!]!++;
        borderCount++;
      }
    }
  }
  let acc = 0;
  let median = 255;
  for (let v = 0; v < 256; v++) {
    acc += hist[v]!;
    if (acc >= borderCount / 2) {
      median = v;
      break;
    }
  }
  const inverted = median < 105;
  if (inverted) for (let i = 0; i < n; i++) gray[i] = 255 - gray[i]!;

  // 1-2-1 blur to calm sensor noise without eating thin lines.
  const tmp = new Uint8Array(n);
  for (let y = 0; y < h; y++) {
    const r = y * w;
    for (let x = 0; x < w; x++) {
      const a = gray[r + (x > 0 ? x - 1 : x)]!;
      const c = gray[r + (x < w - 1 ? x + 1 : x)]!;
      tmp[r + x] = (a + 2 * gray[r + x]! + c + 2) >> 2;
    }
  }
  for (let y = 0; y < h; y++) {
    const up = (y > 0 ? y - 1 : y) * w;
    const dn = (y < h - 1 ? y + 1 : y) * w;
    const r = y * w;
    for (let x = 0; x < w; x++) {
      gray[r + x] = (tmp[up + x]! + 2 * tmp[r + x]! + tmp[dn + x]! + 2) >> 2;
    }
  }

  // Paper estimate: block maxima, widened and smoothed, so shadows and uneven
  // lighting in phone photos do not turn into ink.
  const long = Math.max(w, h);
  const cs = Math.max(2, Math.ceil(long / 220));
  const sw = Math.ceil(w / cs);
  const sh = Math.ceil(h / cs);
  let small = new Float32Array(sw * sh);
  for (let y = 0; y < h; y++) {
    const sy = (y / cs) | 0;
    for (let x = 0; x < w; x++) {
      const si = sy * sw + ((x / cs) | 0);
      const v = gray[y * w + x]!;
      if (v > small[si]!) small[si] = v;
    }
  }
  const r = Math.max(2, Math.round(0.12 * Math.max(sw, sh)));
  const pass = (src: Float32Array, radius: number, useMax: boolean) => {
    const a = new Float32Array(sw * sh);
    const b = new Float32Array(sw * sh);
    for (let y = 0; y < sh; y++)
      for (let x = 0; x < sw; x++) {
        let m = 0;
        let c = 0;
        const x0 = Math.max(0, x - radius);
        const x1 = Math.min(sw - 1, x + radius);
        for (let k = x0; k <= x1; k++) {
          const v = src[y * sw + k]!;
          if (useMax) m = v > m ? v : m;
          else m += v;
          c++;
        }
        a[y * sw + x] = useMax ? m : m / c;
      }
    for (let y = 0; y < sh; y++) {
      const y0 = Math.max(0, y - radius);
      const y1 = Math.min(sh - 1, y + radius);
      for (let x = 0; x < sw; x++) {
        let m = 0;
        let c = 0;
        for (let k = y0; k <= y1; k++) {
          const v = a[k * sw + x]!;
          if (useMax) m = v > m ? v : m;
          else m += v;
          c++;
        }
        b[y * sw + x] = useMax ? m : m / c;
      }
    }
    return b;
  };
  small = pass(small, r, true);
  small = pass(small, Math.max(1, r >> 1), false);

  const gh = new Uint32Array(256);
  for (let i = 0; i < n; i++) gh[gray[i]!]!++;
  acc = 0;
  let p90 = 255;
  for (let v = 0; v < 256; v++) {
    acc += gh[v]!;
    if (acc >= n * 0.9) {
      p90 = v;
      break;
    }
  }
  const floor = Math.max(1, 0.55 * p90);
  for (let i = 0; i < small.length; i++) if (small[i]! < floor) small[i] = floor;

  const norm = new Uint8Array(n);
  for (let y = 0; y < h; y++) {
    const fy = clamp((y + 0.5) / cs - 0.5, 0, sh - 1);
    const y0 = fy | 0;
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = fy - y0;
    for (let x = 0; x < w; x++) {
      const fx = clamp((x + 0.5) / cs - 0.5, 0, sw - 1);
      const x0 = fx | 0;
      const x1 = Math.min(sw - 1, x0 + 1);
      const wx = fx - x0;
      const bg =
        (small[y0 * sw + x0]! * (1 - wx) + small[y0 * sw + x1]! * wx) * (1 - wy) +
        (small[y1 * sw + x0]! * (1 - wx) + small[y1 * sw + x1]! * wx) * wy;
      const v = (gray[y * w + x]! * 255) / bg;
      norm[y * w + x] = v > 255 ? 255 : v;
    }
  }

  // Otsu threshold on the normalised image.
  const nh = new Float64Array(256);
  for (let i = 0; i < n; i++) nh[norm[i]!]!++;
  let total = 0;
  for (let v = 0; v < 256; v++) total += v * nh[v]!;
  let sumB = 0;
  let wB = 0;
  let best = -1;
  let otsu = 128;
  for (let v = 0; v < 256; v++) {
    wB += nh[v]!;
    if (wB === 0) continue;
    const wF = n - wB;
    if (wF === 0) break;
    sumB += v * nh[v]!;
    const mB = sumB / wB;
    const mF = (total - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > best) {
      best = between;
      otsu = v;
    }
  }
  return { w, h, norm, otsu: clamp(otsu, 60, 235), inverted };
}

/* ------------------------------------------------------------------ */
/* Mask utilities                                                      */
/* ------------------------------------------------------------------ */

/** Flip connected components of `target` smaller than `minArea`. */
function removeSmall(
  mask: Uint8Array,
  w: number,
  h: number,
  target: 0 | 1,
  minArea: number,
  conn8: boolean,
) {
  if (minArea <= 1) return;
  const n = w * h;
  const seen = new Uint8Array(n);
  const queue = new Int32Array(n);
  for (let s = 0; s < n; s++) {
    if (seen[s] || mask[s] !== target) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = s;
    seen[s] = 1;
    while (head < tail) {
      const i = queue[head++]!;
      const x = i % w;
      const y = (i - x) / w;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue;
          if (!conn8 && dx && dy) continue;
          const xx = x + dx;
          if (xx < 0 || xx >= w) continue;
          const j = yy * w + xx;
          if (!seen[j] && mask[j] === target) {
            seen[j] = 1;
            queue[tail++] = j;
          }
        }
      }
    }
    if (tail < minArea) {
      const flip = target ? 0 : 1;
      for (let k = 0; k < tail; k++) mask[queue[k]!] = flip;
    }
  }
}

/** Fill every background region that is not connected to the image border. */
function fillHoles(mask: Uint8Array, w: number, h: number): Uint8Array {
  const n = w * h;
  const outside = new Uint8Array(n);
  const queue = new Int32Array(n);
  let tail = 0;
  const seed = (i: number) => {
    if (!mask[i] && !outside[i]) {
      outside[i] = 1;
      queue[tail++] = i;
    }
  };
  for (let x = 0; x < w; x++) {
    seed(x);
    seed((h - 1) * w + x);
  }
  for (let y = 0; y < h; y++) {
    seed(y * w);
    seed(y * w + w - 1);
  }
  for (let head = 0; head < tail; head++) {
    const i = queue[head]!;
    const x = i % w;
    if (x > 0) seed(i - 1);
    if (x < w - 1) seed(i + 1);
    if (i >= w) seed(i - w);
    if (i < n - w) seed(i + w);
  }
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = outside[i] ? 0 : 1;
  return out;
}

const BIG = 60000;
/** 3-4 chamfer distance (in thirds of a pixel) to the nearest 0 pixel of `src`. */
function chamfer(src: Uint8Array, w: number, h: number): Uint16Array {
  const d = new Uint16Array(w * h);
  for (let i = 0; i < d.length; i++) d[i] = src[i] ? BIG : 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      let v = d[i]!;
      if (!v) continue;
      v = Math.min(v, d[i - 1]! + 3, d[i - w]! + 3, d[i - w - 1]! + 4, d[i - w + 1]! + 4);
      d[i] = v;
    }
  }
  for (let y = h - 2; y >= 1; y--) {
    for (let x = w - 2; x >= 1; x--) {
      const i = y * w + x;
      let v = d[i]!;
      if (!v) continue;
      v = Math.min(v, d[i + 1]! + 3, d[i + w]! + 3, d[i + w + 1]! + 4, d[i + w - 1]! + 4);
      d[i] = v;
    }
  }
  return d;
}

/* ------------------------------------------------------------------ */
/* Contours: marching squares with sub-pixel interpolation             */
/* ------------------------------------------------------------------ */

// Corner bits: TL=8 TR=4 BR=2 BL=1. Edges: 0=T 1=R 2=B 3=L.
const MS_TABLE: number[][] = (() => {
  const corner = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ] as const; // TL TR BR BL
  const bits = [8, 4, 2, 1];
  const mid = [
    [0.5, 0],
    [1, 0.5],
    [0.5, 1],
    [0, 0.5],
  ] as const;
  const edgeCorners = [
    [0, 1],
    [1, 2],
    [3, 2],
    [0, 3],
  ] as const;
  const cornerEdges = [
    [0, 3],
    [0, 1],
    [1, 2],
    [2, 3],
  ] as const;
  const orient = (e1: number, e2: number, rx: number, ry: number, wantNegative: boolean) => {
    const p = mid[e1]!;
    const q = mid[e2]!;
    const cross = (q[0] - p[0]) * (ry - p[1]) - (q[1] - p[1]) * (rx - p[0]);
    return cross < 0 === wantNegative ? [e1, e2] : [e2, e1];
  };
  const table: number[][] = [];
  for (let idx = 0; idx < 16; idx++) {
    const segs: number[] = [];
    if (idx !== 0 && idx !== 15) {
      const inside = bits.map((b) => (idx & b) !== 0);
      if (idx === 5 || idx === 10) {
        // Saddle: keep the two ink corners connected, cut off each paper corner.
        for (let c = 0; c < 4; c++) {
          if (inside[c]) continue;
          const [e1, e2] = cornerEdges[c]!;
          segs.push(...orient(e1, e2, corner[c]![0], corner[c]![1], false));
        }
      } else {
        const crossing: number[] = [];
        for (let e = 0; e < 4; e++) {
          const [a, b] = edgeCorners[e]!;
          if (inside[a] !== inside[b]) crossing.push(e);
        }
        let cx = 0;
        let cy = 0;
        let cn = 0;
        for (let c = 0; c < 4; c++)
          if (inside[c]) {
            cx += corner[c]![0];
            cy += corner[c]![1];
            cn++;
          }
        segs.push(...orient(crossing[0]!, crossing[1]!, cx / cn, cy / cn, true));
      }
    }
    table.push(segs);
  }
  return table;
})();

interface Loop {
  pts: number[];
  /** Signed area: negative = outer boundary of ink, positive = hole. */
  area: number;
}

function contours(mask: Uint8Array, w: number, h: number, blurPasses: number): Loop[] {
  const W = w + 2;
  const H = h + 2;
  const N = W * H;
  let f = new Float32Array(N);
  for (let y = 0; y < h; y++) {
    const src = y * w;
    const dst = (y + 1) * W + 1;
    for (let x = 0; x < w; x++) f[dst + x] = mask[src + x]!;
  }
  let t = new Float32Array(N);
  for (let p = 0; p < blurPasses; p++) {
    for (let y = 0; y < H; y++) {
      const r = y * W;
      t[r] = f[r]!;
      t[r + W - 1] = f[r + W - 1]!;
      for (let x = 1; x < W - 1; x++)
        t[r + x] = 0.25 * f[r + x - 1]! + 0.5 * f[r + x]! + 0.25 * f[r + x + 1]!;
    }
    for (let x = 0; x < W; x++) {
      f[x] = t[x]!;
      f[N - W + x] = t[N - W + x]!;
    }
    for (let y = 1; y < H - 1; y++) {
      const r = y * W;
      for (let x = 0; x < W; x++)
        f[r + x] = 0.25 * t[r + x - W]! + 0.5 * t[r + x]! + 0.25 * t[r + x + W]!;
    }
  }
  t = f; // release the scratch buffer
  f = t;
  const iso = blurPasses <= 1 ? 0.4 : blurPasses === 2 ? 0.34 : 0.3;

  const next = new Map<number, number>();
  for (let y = 0; y < H - 1; y++) {
    const r = y * W;
    for (let x = 0; x < W - 1; x++) {
      const i = r + x;
      const idx =
        (f[i]! > iso ? 8 : 0) |
        (f[i + 1]! > iso ? 4 : 0) |
        (f[i + W + 1]! > iso ? 2 : 0) |
        (f[i + W]! > iso ? 1 : 0);
      if (idx === 0 || idx === 15) continue;
      const segs = MS_TABLE[idx]!;
      for (let s = 0; s < segs.length; s += 2) {
        const a = segs[s]!;
        const b = segs[s + 1]!;
        const ida = a === 0 ? i : a === 2 ? i + W : a === 3 ? N + i : N + i + 1;
        const idb = b === 0 ? i : b === 2 ? i + W : b === 3 ? N + i : N + i + 1;
        next.set(ida, idb);
      }
    }
  }

  const loops: Loop[] = [];
  for (const start of next.keys()) {
    if (!next.has(start)) continue;
    const pts: number[] = [];
    let cur: number | undefined = start;
    while (cur !== undefined) {
      const nx = next.get(cur);
      next.delete(cur);
      let px: number;
      let py: number;
      if (cur < N) {
        const a = f[cur]!;
        const b = f[cur + 1]!;
        px = (cur % W) + (iso - a) / (b - a);
        py = (cur / W) | 0;
      } else {
        const j = cur - N;
        const a = f[j]!;
        const b = f[j + W]!;
        px = j % W;
        py = ((j / W) | 0) + (iso - a) / (b - a);
      }
      pts.push(px - 0.5, py - 0.5);
      cur = nx === start ? undefined : nx;
    }
    const m = pts.length >> 1;
    if (m < 3) continue;
    let area = 0;
    for (let k = 0; k < m; k++) {
      const q = (k + 1) % m;
      area += pts[2 * k]! * pts[2 * q + 1]! - pts[2 * q]! * pts[2 * k + 1]!;
    }
    loops.push({ pts, area: area / 2 });
  }
  return loops;
}

/* ------------------------------------------------------------------ */
/* Centre lines: Zhang–Suen thinning + graph tracing                   */
/* ------------------------------------------------------------------ */

function thin(img: Uint8Array, w: number, h: number) {
  let list = new Int32Array(img.length);
  let len = 0;
  for (let i = 0; i < img.length; i++) if (img[i]) list[len++] = i;
  const del = new Int32Array(len);
  let changed = true;
  while (changed) {
    changed = false;
    for (let step = 0; step < 2; step++) {
      let nd = 0;
      for (let k = 0; k < len; k++) {
        const i = list[k]!;
        const p2 = img[i - w]!;
        const p3 = img[i - w + 1]!;
        const p4 = img[i + 1]!;
        const p5 = img[i + w + 1]!;
        const p6 = img[i + w]!;
        const p7 = img[i + w - 1]!;
        const p8 = img[i - 1]!;
        const p9 = img[i - w - 1]!;
        const b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
        if (b < 2 || b > 6) continue;
        const a =
          (!p2 && p3 ? 1 : 0) +
          (!p3 && p4 ? 1 : 0) +
          (!p4 && p5 ? 1 : 0) +
          (!p5 && p6 ? 1 : 0) +
          (!p6 && p7 ? 1 : 0) +
          (!p7 && p8 ? 1 : 0) +
          (!p8 && p9 ? 1 : 0) +
          (!p9 && p2 ? 1 : 0);
        if (a !== 1) continue;
        if (step === 0) {
          if (p2 && p4 && p6) continue;
          if (p4 && p6 && p8) continue;
        } else {
          if (p2 && p4 && p8) continue;
          if (p2 && p6 && p8) continue;
        }
        del[nd++] = i;
      }
      if (nd) {
        changed = true;
        for (let k = 0; k < nd; k++) img[del[k]!] = 0;
        let m = 0;
        for (let k = 0; k < len; k++) {
          const i = list[k]!;
          if (img[i]) list[m++] = i;
        }
        len = m;
      }
    }
  }
  // Remove redundant staircase corners so the skeleton is strictly 1px wide.
  for (let k = 0; k < len; k++) {
    const i = list[k]!;
    if (!img[i]) continue;
    const n = img[i - w]!;
    const e = img[i + 1]!;
    const s = img[i + w]!;
    const wv = img[i - 1]!;
    if (
      (n && e && !s && !wv && !img[i + w - 1]) ||
      (e && s && !n && !wv && !img[i - w - 1]) ||
      (s && wv && !n && !e && !img[i - w + 1]) ||
      (wv && n && !s && !e && !img[i + w + 1])
    )
      img[i] = 0;
  }
  list = new Int32Array(0);
}

interface Chain {
  pix: number[];
  degA: number;
  degB: number;
  closed: boolean;
}

function traceSkeleton(sk: Uint8Array, w: number): Chain[] {
  const n = sk.length;
  const off = [-w, -w + 1, 1, w + 1, w, w - 1, -1, -w - 1];
  const vd = new Uint8Array(n);
  const deg = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (!sk[i]) continue;
    let m = 0;
    let c = 0;
    for (let d = 0; d < 8; d++) {
      if (!sk[i + off[d]!]) continue;
      if (d & 1 && (sk[i + off[d - 1]!] || sk[i + off[(d + 1) & 7]!])) continue;
      m |= 1 << d;
      c++;
    }
    vd[i] = m;
    deg[i] = c;
  }
  const visited = new Uint8Array(n);
  const chains: Chain[] = [];
  const walk = (start: number, dir: number): Chain => {
    const pix = [start];
    let cur = start;
    let d = dir;
    for (;;) {
      visited[cur]! |= 1 << d;
      const nx = cur + off[d]!;
      visited[nx]! |= 1 << ((d + 4) & 7);
      pix.push(nx);
      if (deg[nx] !== 2 || nx === start) {
        return { pix, degA: deg[start]!, degB: deg[nx]!, closed: nx === start };
      }
      const rest = vd[nx]! & ~visited[nx]!;
      if (!rest) return { pix, degA: deg[start]!, degB: deg[nx]!, closed: false };
      d = 31 - Math.clz32(rest & -rest);
      cur = nx;
    }
  };
  for (let i = 0; i < n; i++) {
    if (!sk[i] || deg[i] === 2) continue;
    if (deg[i] === 0) {
      chains.push({ pix: [i], degA: 0, degB: 0, closed: false });
      continue;
    }
    for (let d = 0; d < 8; d++) {
      if (vd[i]! & (1 << d) && !(visited[i]! & (1 << d))) chains.push(walk(i, d));
    }
  }
  for (let i = 0; i < n; i++) {
    if (!sk[i] || deg[i] !== 2) continue;
    const rest = vd[i]! & ~visited[i]!;
    if (rest) chains.push(walk(i, 31 - Math.clz32(rest & -rest)));
  }
  return chains;
}

/* ------------------------------------------------------------------ */
/* Path fitting                                                        */
/* ------------------------------------------------------------------ */

function smoothPts(pts: number[], closed: boolean, passes: number): number[] {
  const n = pts.length >> 1;
  if (n < 3 || passes <= 0) return pts;
  let a = pts;
  for (let p = 0; p < passes; p++) {
    const b = new Array<number>(pts.length);
    for (let i = 0; i < n; i++) {
      if (!closed && (i === 0 || i === n - 1)) {
        b[2 * i] = a[2 * i]!;
        b[2 * i + 1] = a[2 * i + 1]!;
        continue;
      }
      const pr = (i - 1 + n) % n;
      const nx = (i + 1) % n;
      b[2 * i] = 0.25 * a[2 * pr]! + 0.5 * a[2 * i]! + 0.25 * a[2 * nx]!;
      b[2 * i + 1] = 0.25 * a[2 * pr + 1]! + 0.5 * a[2 * i + 1]! + 0.25 * a[2 * nx + 1]!;
    }
    a = b;
  }
  return a;
}

function rdp(pts: number[], eps: number): number[] {
  const n = pts.length >> 1;
  if (n <= 2) return pts.slice();
  const keep = new Uint8Array(n);
  keep[0] = 1;
  keep[n - 1] = 1;
  const stack = [0, n - 1];
  const e2 = eps * eps;
  while (stack.length) {
    const b = stack.pop()!;
    const a = stack.pop()!;
    if (b - a < 2) continue;
    const ax = pts[2 * a]!;
    const ay = pts[2 * a + 1]!;
    const dx = pts[2 * b]! - ax;
    const dy = pts[2 * b + 1]! - ay;
    const l2 = dx * dx + dy * dy;
    let md = -1;
    let mi = -1;
    for (let i = a + 1; i < b; i++) {
      const px = pts[2 * i]! - ax;
      const py = pts[2 * i + 1]! - ay;
      let d: number;
      if (l2 < 1e-9) d = px * px + py * py;
      else {
        const c = px * dy - py * dx;
        d = (c * c) / l2;
      }
      if (d > md) {
        md = d;
        mi = i;
      }
    }
    if (md > e2) {
      keep[mi] = 1;
      stack.push(a, mi, mi, b);
    }
  }
  const out: number[] = [];
  for (let i = 0; i < n; i++) if (keep[i]) out.push(pts[2 * i]!, pts[2 * i + 1]!);
  return out;
}

function rdpClosed(pts: number[], eps: number): number[] {
  const n = pts.length >> 1;
  if (n < 4) return pts.slice();
  let far = 1;
  let fd = -1;
  for (let i = 1; i < n; i++) {
    const dx = pts[2 * i]! - pts[0]!;
    const dy = pts[2 * i + 1]! - pts[1]!;
    const d = dx * dx + dy * dy;
    if (d > fd) {
      fd = d;
      far = i;
    }
  }
  const a = rdp(pts.slice(0, 2 * far + 2), eps);
  const second = pts.slice(2 * far);
  second.push(pts[0]!, pts[1]!);
  const b = rdp(second, eps);
  a.length -= 2;
  b.length -= 2;
  return a.concat(b);
}

const fmt = (v: number) => (Math.round(v * 10) / 10).toString();
const CORNER_COS = Math.cos((50 * Math.PI) / 180);

/** Smooth cubic Béziers through the points; turns sharper than 50° stay as corners. */
function toBezier(pts: number[], closed: boolean): string {
  const n = pts.length >> 1;
  const tx = new Float64Array(n);
  const ty = new Float64Array(n);
  const has = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (!closed && (i === 0 || i === n - 1)) continue;
    const p = (i - 1 + n) % n;
    const q = (i + 1) % n;
    const ax = pts[2 * i]! - pts[2 * p]!;
    const ay = pts[2 * i + 1]! - pts[2 * p + 1]!;
    const bx = pts[2 * q]! - pts[2 * i]!;
    const by = pts[2 * q + 1]! - pts[2 * i + 1]!;
    const la = Math.hypot(ax, ay);
    const lb = Math.hypot(bx, by);
    if (la < 1e-6 || lb < 1e-6) continue;
    if ((ax * bx + ay * by) / (la * lb) < CORNER_COS) continue;
    const ux = ax / la + bx / lb;
    const uy = ay / la + by / lb;
    const l = Math.hypot(ux, uy);
    if (l < 1e-6) continue;
    tx[i] = ux / l;
    ty[i] = uy / l;
    has[i] = 1;
  }
  let d = `M${fmt(pts[0]!)} ${fmt(pts[1]!)}`;
  const segs = closed ? n : n - 1;
  for (let s = 0; s < segs; s++) {
    const i = s;
    const j = (s + 1) % n;
    const x0 = pts[2 * i]!;
    const y0 = pts[2 * i + 1]!;
    const x1 = pts[2 * j]!;
    const y1 = pts[2 * j + 1]!;
    if (!has[i] && !has[j]) {
      d += `L${fmt(x1)} ${fmt(y1)}`;
      continue;
    }
    const k = Math.hypot(x1 - x0, y1 - y0) * 0.35;
    d += `C${fmt(x0 + tx[i]! * k)} ${fmt(y0 + ty[i]! * k)} ${fmt(x1 - tx[j]! * k)} ${fmt(
      y1 - ty[j]! * k,
    )} ${fmt(x1)} ${fmt(y1)}`;
  }
  return closed ? d + "Z" : d;
}

interface Fitted {
  d: string;
  pts: number[];
}

function fitClosed(raw: number[], passes: number, eps: number): Fitted | null {
  if (raw.length < 6) return null;
  let pts = rdpClosed(smoothPts(raw, true, passes), eps);
  if (pts.length < 6) pts = rdpClosed(raw, 0.1);
  if (pts.length < 6) return null;
  return { d: toBezier(pts, true), pts };
}

function inside(pts: number[], x: number, y: number): boolean {
  const n = pts.length >> 1;
  let c = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = pts[2 * i]!;
    const yi = pts[2 * i + 1]!;
    const xj = pts[2 * j]!;
    const yj = pts[2 * j + 1]!;
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
}

/* ------------------------------------------------------------------ */
/* Stage 2: mask -> vector paths (re-run on every parameter change)    */
/* ------------------------------------------------------------------ */

export function vectorize(
  prep: Prepared,
  params: ProcessParams,
  onProgress: ProgressFn = () => {},
): ProcessResult {
  const { w, h, norm } = prep;
  const n = w * h;
  const { mode } = params;
  const long = Math.max(w, h);
  const areaScale = (long / 1000) ** 2;
  const rel = clamp(long / 1400, 0.6, 1.6);
  const k = 1 - clamp(params.detail, 0, 100) / 100;
  const s = clamp(params.smoothing, 0, 100) / 100;
  const simple = mode === "simplify";
  const paths: VecPath[] = [];
  let nodeCount = 0;
  const done = (): ProcessResult => ({ width: w, height: h, paths, nodeCount });
  const count = (pts: number[]) => {
    nodeCount += pts.length >> 1;
  };

  onProgress(8, "正在分离线条与纸面…");
  const t = clamp(prep.otsu + (params.threshold - 50) * 1.6, 8, 250);
  const mask = new Uint8Array(n);
  for (let y = 1; y < h - 1; y++) {
    const r = y * w;
    for (let x = 1; x < w - 1; x++) if (norm[r + x]! < t) mask[r + x] = 1;
  }

  onProgress(20, "正在清理噪点…");
  const inkMul = mode === "outline" ? 3 : simple ? 4 : 1;
  removeSmall(mask, w, h, 1, Math.max(2, Math.round(areaScale * (4 + 150 * k * k) * inkMul)), true);
  removeSmall(mask, w, h, 0, Math.max(1, Math.round(areaScale * (2 + 100 * k * k) * (simple ? 4 : 1))), false);

  const loopPasses = Math.round(s * 3) + (simple ? 2 : 0);
  const loopEps = (0.25 + s * 1.2) * rel * (simple ? 2.2 : 1);
  const blur = s < 0.34 ? 1 : s < 0.67 ? 2 : 3;

  /* ---------- 黑白稿: filled shapes with their holes ---------- */
  if (mode === "bw") {
    onProgress(55, "正在追踪图形边界…");
    const loops = contours(mask, w, h, blur);
    onProgress(85, "正在生成矢量路径…");
    const outers: (Fitted & { area: number; holes: string })[] = [];
    const holes: (Fitted & { area: number })[] = [];
    for (const lp of loops) {
      if (Math.abs(lp.area) < 1) continue;
      const fit = fitClosed(lp.pts, Math.round(s * 2), loopEps);
      if (!fit) continue;
      count(fit.pts);
      if (lp.area < 0) outers.push({ ...fit, area: -lp.area, holes: "" });
      else holes.push({ ...fit, area: lp.area });
    }
    if (outers.length * holes.length > 4e6) {
      paths.push({ kind: "fill", d: outers.map((o) => o.d).join("") + holes.map((o) => o.d).join("") });
      return done();
    }
    outers.sort((a, b) => a.area - b.area);
    let orphan = "";
    for (const hole of holes) {
      const x = hole.pts[0]!;
      const y = hole.pts[1]!;
      const owner = outers.find((o) => o.area > hole.area && inside(o.pts, x, y));
      if (owner) owner.holes += hole.d;
      else orphan += hole.d;
    }
    for (const o of outers) paths.push({ kind: "fill", d: o.d + o.holes });
    if (orphan && paths[0]) paths[0] = { kind: "fill", d: paths[0].d + orphan };
    return done();
  }

  /* ---------- Split ink into thin strokes and solid shapes ---------- */
  onProgress(32, "正在分析线条结构…");
  const dist = chamfer(mask, w, h);
  const hist = new Uint32Array(4096);
  let ridges = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const v = dist[i]!;
      if (!v) continue;
      if (
        v >= dist[i - 1]! &&
        v >= dist[i + 1]! &&
        v >= dist[i - w]! &&
        v >= dist[i + w]! &&
        v >= dist[i - w - 1]! &&
        v >= dist[i - w + 1]! &&
        v >= dist[i + w - 1]! &&
        v >= dist[i + w + 1]!
      ) {
        hist[Math.min(4095, v)]!++;
        ridges++;
      }
    }
  }
  if (!ridges) return done();
  let acc = 0;
  let med = 3;
  for (let v = 0; v < 4096; v++) {
    acc += hist[v]!;
    if (acc >= ridges / 2) {
      med = v;
      break;
    }
  }
  const halfWidth = med / 3;
  const lineMax = long * 0.012;
  // Strokes whose half-width is at most `limit` are drawn as centre lines.
  let limit: number;
  if (params.lineStyle === "center") limit = Infinity;
  else if (params.lineStyle === "contour") limit = 0;
  else if (halfWidth <= lineMax) limit = Math.min(2.2 * halfWidth + 1.5, lineMax * 1.3);
  else limit = Math.max(1.5, long * 0.0025);

  let thinPart: Uint8Array;
  let thick: Uint8Array | null = null;
  if (limit === Infinity) thinPart = mask;
  else {
    const core = new Uint8Array(n);
    let any = false;
    for (let i = 0; i < n; i++)
      if (dist[i]! > limit * 3) {
        core[i] = 1;
        any = true;
      }
    if (!any) thinPart = mask;
    else {
      for (let i = 0; i < n; i++) core[i] = core[i] ? 0 : 1;
      const dCore = chamfer(core, w, h);
      const reach = (limit * 1.5 + 2) * 3;
      thinPart = new Uint8Array(n);
      for (let i = 0; i < n; i++) if (mask[i] && dCore[i]! > reach) thinPart[i] = 1;
      removeSmall(thinPart, w, h, 1, Math.max(6, limit * limit * 1.5), true);
      thick = new Uint8Array(n);
      for (let i = 0; i < n; i++) thick[i] = mask[i] && !thinPart[i] ? 1 : 0;
    }
  }

  /* ---------- 极简轮廓: silhouettes plus real cut-outs ---------- */
  if (mode === "outline") {
    onProgress(55, "正在追踪外轮廓…");
    const sil = fillHoles(mask, w, h);
    const loops = contours(sil, w, h, blur);
    const minHole = areaScale * (30 + 400 * k * k);
    if (thick) {
      for (const lp of contours(thick, w, h, blur))
        if (lp.area > minHole) loops.push(lp);
    }
    onProgress(85, "正在生成矢量路径…");
    for (const lp of loops) {
      if (Math.abs(lp.area) < 2) continue;
      const fit = fitClosed(lp.pts, loopPasses + 1, loopEps * 1.3);
      if (!fit) continue;
      count(fit.pts);
      paths.push({ kind: "stroke", d: fit.d });
    }
    return done();
  }

  /* ---------- 精细结构 / 自动简化 / 反白轮廓 ---------- */
  if (thick) {
    onProgress(48, "正在追踪图形轮廓…");
    for (const lp of contours(thick, w, h, blur)) {
      if (Math.abs(lp.area) < (simple ? 12 * areaScale : 2)) continue;
      const fit = fitClosed(lp.pts, loopPasses, loopEps);
      if (!fit) continue;
      count(fit.pts);
      paths.push({ kind: "stroke", d: fit.d });
    }
  }

  onProgress(62, "正在提取线条中心线…");
  const sk = thinPart === mask ? mask.slice() : thinPart;
  thin(sk, w, h);
  const spur = Math.max(4, (Math.min(halfWidth, lineMax) * 2.5 + 2) * (simple ? 2.5 : 1));
  let chains = traceSkeleton(sk, w);
  let pruned = false;
  for (const c of chains) {
    const isSpur = (c.degA === 1 && c.degB >= 3) || (c.degA >= 3 && c.degB === 1);
    if (!isSpur || c.pix.length >= spur) continue;
    const from = c.degA === 1 ? 0 : 1;
    const to = c.degA === 1 ? c.pix.length - 1 : c.pix.length;
    for (let i = from; i < to; i++) sk[c.pix[i]!] = 0;
    pruned = true;
  }
  if (pruned) chains = traceSkeleton(sk, w);

  onProgress(85, "正在生成矢量路径…");
  const linePasses = 2 + Math.round(s * 6) + (simple ? 3 : 0);
  const lineEps = (0.4 + s * 1.4) * rel * (simple ? 2.2 : 1);
  const minLen = simple ? long * 0.012 : 0;
  for (const c of chains) {
    if (c.pix.length === 1) {
      if (simple) continue;
      const i = c.pix[0]!;
      const x = (i % w) + 0.5;
      const y = ((i / w) | 0) + 0.5;
      paths.push({ kind: "stroke", d: `M${fmt(x)} ${fmt(y)}l0.01 0` });
      nodeCount += 1;
      continue;
    }
    if (!c.closed && c.degA <= 1 && c.degB <= 1 && c.pix.length < minLen) continue;
    const raw: number[] = [];
    const m = c.closed ? c.pix.length - 1 : c.pix.length;
    for (let q = 0; q < m; q++) {
      const i = c.pix[q]!;
      raw.push((i % w) + 0.5, ((i / w) | 0) + 0.5);
    }
    if (c.closed) {
      const fit = fitClosed(raw, linePasses, lineEps);
      if (!fit) continue;
      count(fit.pts);
      paths.push({ kind: "stroke", d: fit.d });
    } else {
      const pts = rdp(smoothPts(raw, false, linePasses), lineEps);
      if (pts.length < 4) continue;
      count(pts);
      paths.push({ kind: "stroke", d: toBezier(pts, false) });
    }
  }
  return done();
}