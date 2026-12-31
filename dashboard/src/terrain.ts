import { palette } from './mapScale'

// Orthographic projection in grid units. Map, markers and picking share this same camera.
export type XY = [number, number]
export interface Camera {
  yaw: number
  pitch: number
  depth: number
  zoom: number
  tx: number
  ty: number
}
export type ViewMode = 'flat' | 'columns' | 'surface'
export interface Display {
  view: ViewMode
  amplitude: number
  floating: boolean
  waves: boolean
  opacity: number
  sigma: number
  threshold: number
  height: number
  smooth: boolean
}
export const initialDisplay = (): Display => ({
  view: 'surface',
  amplitude: 70,
  floating: !matchMedia('(prefers-reduced-motion:reduce)').matches,
  waves: !matchMedia('(prefers-reduced-motion:reduce)').matches,
  opacity: 83,
  sigma: 1.2,
  threshold: 0,
  height: 100,
  smooth: true,
})
export const initialCamera = (): Camera => ({
  yaw: -0.562,
  pitch: 0.576,
  depth: 1,
  zoom: 1,
  tx: 0,
  ty: 0,
})
export const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))
const WIDTH = 71,
  HEIGHT = 65
const count = WIDTH * HEIGHT
const mix = (c: number[], bias: number, alpha: number) =>
  'rgba(' +
  c.map((k) => Math.round(bias > 0 ? k + (255 - k) * bias : k * (1 + bias))).join(',') +
  ',' +
  alpha +
  ')'

function blur(input: Float32Array, sigma: number) {
  if (sigma <= 0) return input
  const radius = Math.ceil(sigma * 3)
  const weights = Array.from({ length: radius + 1 }, (_, n) => Math.exp((-n * n) / (2 * sigma * sigma)))
  let a = input
  for (const stride of [1, WIDTH]) {
    const out = new Float32Array(count)
    for (let i = 0; i < count; i++) {
      const axis = stride === 1 ? i % WIDTH : Math.floor(i / WIDTH)
      const cells = stride === 1 ? WIDTH : HEIGHT
      let sum = 0,
        total = 0
      for (let n = -Math.min(radius, axis); n <= Math.min(cells - 1 - axis, radius); n++) {
        const k = weights[Math.abs(n)]
        sum += k * a[i + n * stride]
        total += k
      }
      out[i] = sum / total
    }
    a = out
  }
  return a
}

// The smoothing kernel only changes the illustration. Event and service values stay intact.
export function makeField(points: Map<number, number>, prob: number[] | undefined, settings: Display) {
  const raw = prob ? Float32Array.from(prob) : new Float32Array(count)
  if (!prob) points.forEach((n, k) => (raw[k] = n))
  const smooth = !prob && settings.smooth && settings.sigma > 0
  const filtered = smooth ? blur(raw, settings.sigma) : raw
  const cap = Math.max(0.01, ...filtered)
  const maxRaw = prob ? 1 : Math.max(5, ...raw)
  const density = new Float32Array(count)
  const levels = new Float32Array(count)
  const values = new Float32Array(count)
  const densityMode = smooth && settings.view !== 'columns'
  // On the glass-prism view only the ground tint is smoothed. The bars, ticks,
  // callouts and their visibility threshold always refer to the raw data.
  const ground = smooth && !densityMode ? new Float32Array(count) : values
  for (let i = 0; i < count; i++) {
    density[i] = filtered[i] / cap
    levels[i] = prob ? raw[i] : Math.sqrt(raw[i] / maxRaw)
    const intensity = densityMode ? density[i] : raw[i] / maxRaw
    const level = densityMode ? Math.cbrt(intensity) : levels[i]
    const min = settings.threshold / 100
    values[i] = intensity + 1e-7 < min ? 0 : level
    if (ground !== values && density[i] >= min) ground[i] = Math.cbrt(density[i])
  }
  return { values, ground, density, levels, maxRaw, densityMode }
}

export function projection(w: number, h: number, c: Camera) {
  const sin = Math.sin(c.yaw),
    cos = Math.cos(c.yaw)
  const sx = 71 * Math.abs(cos) + 65 * Math.abs(sin)
  const sy = (71 * Math.abs(sin) + 65 * Math.abs(cos)) * c.pitch
  const scale = Math.min((w - 120) / sx, (h - 186 - 20 * c.depth) / sy) * c.zoom
  // Reserve the width of the left Y-axis labels in plan view.
  const ox = w * 0.5 + c.tx + 25 * (1 - c.depth) * c.zoom,
    oy = h * 0.5 + c.ty + 8 * c.depth
  const peak = Math.min(h * 0.246, 208) * c.depth * Math.pow(c.zoom, 0.7)
  const u = cos * scale,
    v = -sin * scale,
    r = -sin * scale * c.pitch,
    t = -cos * scale * c.pitch
  function project(x: number, y: number, z = 0): XY {
    return [ox + u * (x - 35) + v * (y - 32), oy + r * (x - 35) + t * (y - 32) - z]
  }
  function inverse(x: number, y: number): XY {
    const a = (x - ox) / scale,
      b = -(y - oy) / (scale * c.pitch)
    return [35 + a * cos + b * sin, 32 - a * sin + b * cos]
  }
  const north = (Math.atan2(v, -t) * 180) / Math.PI
  return { project, inverse, scale, peak, ox, oy, sin, cos, north, u, v, r, t }
}
type Paint = string | CanvasGradient
export type Projection = ReturnType<typeof projection>
export type ColumnHit = { x: number; y: number; z: number; id: number }
// Peak detection uses unmodified observations or published probabilities, not rendered pixels.
export function peakOf(points: Map<number, number>, prob?: number[]) {
  let id = -1,
    value = 0,
    ties = 0
  function consider(n: number, k: number) {
    if (n <= 0 || !Number.isFinite(n)) return
    if (n > value) {
      id = k
      value = n
      ties = 1
    } else if (n === value) {
      ties++
      id = Math.min(id, k)
    }
  }
  if (prob) prob.forEach(consider)
  else points.forEach(consider)
  return id === -1 ? null : { id, value, ties }
}

export function poly(
  ctx: CanvasRenderingContext2D,
  points: XY[],
  fill?: Paint,
  stroke?: string,
  width = 1,
) {
  ctx.beginPath()
  ctx.moveTo(...points[0])
  for (let i = 1; i < points.length; i++) ctx.lineTo(...points[i])
  ctx.closePath()
  if (fill) {
    ctx.fillStyle = fill
    ctx.fill()
  }
  if (stroke) {
    ctx.strokeStyle = stroke
    ctx.lineWidth = width
    ctx.stroke()
  }
}
export function segment(ctx: CanvasRenderingContext2D, a: XY, b: XY, color: string, width = 1) {
  ctx.beginPath()
  ctx.moveTo(...a)
  ctx.lineTo(...b)
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.stroke()
}

export function drawSurface(
  g: CanvasRenderingContext2D,
  p: Projection,
  c: Camera,
  h: number,
  moving: boolean,
) {
  const { project: P, ox, oy, scale } = p
  const corners: XY[] = [
    [-0.5, -0.5],
    [70.5, -0.5],
    [70.5, 64.5],
    [-0.5, 64.5],
  ]
  const edge = corners.map(([x, y]) => P(x, y))
  const slab = Math.min(25, scale * 2.05) * c.depth
  g.save()
  const lower = edge.map(([x, y]): XY => [x, y + slab])
  g.shadowColor = '#0759655c'
  g.shadowBlur = moving ? 0 : 38
  g.shadowOffsetY = 21
  poly(g, lower, '#478884')
  g.shadowColor = 'transparent'
  g.shadowBlur = 0
  g.shadowOffsetY = 0
  if (slab > 0.2) {
    for (let i = 0; i < 4; i++) {
      const a = edge[i],
        k = (i + 1) % 4,
        b = edge[k]
      if (a[0] > b[0]) continue
      const side = g.createLinearGradient(...a, ...b)
      side.addColorStop(0, '#257d83')
      side.addColorStop(0.36, '#65bfbd')
      side.addColorStop(1, '#106975')
      poly(g, [a, b, lower[k], lower[i]], side, '#10515880')
      for (const [depth, tone] of [
        [0.15, '#dafffa'],
        [0.7, '#10546770'],
        [0.82, '#a5fff2'],
      ] as const)
        segment(g, [a[0], a[1] + slab * depth], [b[0], b[1] + slab * depth], tone, 1)
    }
  }
  const plate = g.createLinearGradient(ox, oy - h * 0.36, ox, oy + h * 0.38)
  plate.addColorStop(0, '#e8fafa')
  plate.addColorStop(0.48, '#daefed')
  plate.addColorStop(1, '#b8dedc')
  poly(g, edge, plate, '#127b7c', 2)
  for (const [n, ax] of [
    [71, true],
    [65, false],
  ] as const) {
    for (let i = 1; i < n; i += moving ? 2 : 1) {
      const a = i - 0.5
      segment(
        g,
        ax ? P(a, -0.5) : P(-0.5, a),
        ax ? P(a, 64.5) : P(70.5, a),
        i % 5 === 0 ? '#3d888d8a' : '#5593966c',
        i % 5 === 0 ? 1.05 : 0.75,
      )
    }
  }
  for (let x = 5; x < 71; x += 5)
    for (let y = 5; y < 65; y += 5) {
      const [u, v] = P(x - 0.5, y - 0.5)
      g.fillStyle = '#43898dc4'
      g.fillRect(u - 1, v - 1, 2, 2)
    }
  poly(g, edge, undefined, '#fbffffe6', 1.8)
  g.restore()
}
export function footprint(p: Projection, x: number, y: number, z: number, half: number): XY[] {
  const a = p.u * half,
    b = p.v * half,
    e = p.r * half,
    f = p.t * half
  return [
    [x - a - b, y - e - f - z],
    [x + a - b, y + e - f - z],
    [x + a + b, y + e + f - z],
    [x - a + b, y - e + f - z],
  ]
}
export function drawField(
  g: CanvasRenderingContext2D,
  p: Projection,
  values: Float32Array,
  ground: Float32Array,
  levels: Float32Array,
  opacity: number,
  height: number,
  flat: boolean,
  smooth: boolean,
  moving: boolean,
) {
  const hits: ColumnHit[] = []
  let paint: ((ctx: CanvasRenderingContext2D, time: number | null) => void) | undefined
  const heights = new Float32Array(count)
  const half = 0.443
  const bins = moving ? 42 : 170
  const tiles: ColumnHit[] = []
  for (let i = 0; i < count; i++) {
    const n = values[i]
    if (n < (moving ? 0.01 : 0.0001)) continue
    const [x, y] = p.project(i % 71, Math.floor(i / 71))
    const z = flat ? 0 : ((Math.max(0, Math.round(levels[i] * bins)) / bins) * p.peak * height) / 100
    heights[i] = z
    tiles.push({ x, y, z, id: i })
  }
  g.save()
  g.globalAlpha = opacity / 100
  // The heat layer also colors the footprint at ground level in the 3D view.
  const src = document.createElement('canvas')
  src.width = 71
  src.height = 65
  const sub = src.getContext('2d')!,
    im = sub.createImageData(71, 65)
  for (let id = 0; id < count; id++) {
    if (!ground[id]) continue
    const k = ((64 - Math.floor(id / 71)) * 71 + (id % 71)) * 4
    im.data.set(palette[Math.round(ground[id] * 256)], k)
    im.data[k + 3] = Math.round(Math.min(1, ground[id] * 4) * 255)
  }
  sub.putImageData(im, 0, 0)
  g.save()
  g.globalAlpha *= flat ? 1 : 0.38
  g.imageSmoothingEnabled = smooth
  g.transform(p.u, p.r, -p.v, -p.t, ...p.project(-0.5, 64.5))
  g.drawImage(src, 0, 0)
  g.restore()
  if (flat) {
    hits.push(...tiles)
  } else {
    tiles.sort((a, b) => a.y - b.y)
    // Each distinct glass section is shaded once in an atlas per camera pose.
    // Copies are drawn in depth order. Picking uses the same height as the displayed prism.
    const dpr = moving ? 0.95 : Math.min(1.75, 22 / p.scale)
    const dx = Math.ceil(half * (Math.abs(p.u) + Math.abs(p.v)) + 2)
    const dy = Math.ceil(half * (Math.abs(p.r) + Math.abs(p.t)) + 2)
    const sw = Math.ceil(2 * dx * dpr)
    const sh = Math.ceil((2 * dy + (p.peak * height) / 100) * dpr)
    const columns = Math.ceil(Math.sqrt((bins * sh) / sw))
    const atlas = document.createElement('canvas')
    atlas.width = columns * sw
    atlas.height = Math.ceil(bins / columns) * sh
    const painter = atlas.getContext('2d')!
    painter.lineJoin = 'round'
    const bank = new Set<number>()
    for (const item of tiles) {
      const { id, z } = item
      if (z <= 0) continue
      const i = Math.max(1, Math.round(levels[id] * bins)) - 1
      const sx = (i % columns) * sw,
        sy = Math.floor(i / columns) * sh
      const syBottom = sy + sh - dy * dpr
      if (!bank.has(i)) {
        bank.add(i)
        painter.setTransform(dpr, 0, 0, dpr, sx + dx * dpr, syBottom)
        const density = (i + 1) / bins
        const color = palette[Math.round(density * 256)]
        const alpha = Math.min(1, 0.62 + density * 3.2)
        const top = footprint(p, 0, 0, z, half),
          base = footprint(p, 0, 0, 0, half)
        const outline = 'rgba(245,255,255,' + alpha * 0.89 + ')'
        for (let j = 0; j < 4; j++) {
          const k = (j + 1) % 4
          if (base[j][0] >= base[k][0]) continue
          const bias = base[k][1] < base[j][1] ? -0.05 : -0.34
          const grad = painter.createLinearGradient(0, -z, 0, 1)
          grad.addColorStop(0, mix(color, bias, 0.94 * alpha))
          grad.addColorStop(0.35, mix(color, bias, 0.77 * alpha))
          grad.addColorStop(1, mix(color, -0.35, 0.4 * alpha))
          poly(painter, [base[j], base[k], top[k], top[j]], grad, mix(color, -0.38, alpha * 0.6), 0.65)
          segment(painter, top[k], base[k], outline, 0.62)
        }
        poly(painter, top, mix(color, 0.07, 1), outline, 0.9)
      }
    }
    const { clientWidth, clientHeight } = g.canvas
    // Reuse atlas and sort order. Translate the whole prism along Z; measured length never oscillates.
    const sprites = tiles.flatMap(({ x, y, z, id }) => {
      if (z <= 0 || y - z > clientHeight + dy + 18 || y < -dy || x < -dx || x > clientWidth + dx)
        return []
      const i = Math.max(1, Math.round(levels[id] * bins)) - 1
      const srcH = Math.min(sh, Math.ceil((dy * 2 + z) * dpr))
      const hit = { x, y, z, id }
      hits.push(hit)
      return [
        {
          hit,
          y,
          srcH,
          sx: (i % columns) * sw,
          sy: Math.floor(i / columns) * sh + sh - srcH,
          phase: (id % 71) * 0.39 + Math.floor(id / 71) * 0.29,
          amplitude: Math.min(13, 4 + z * 0.06),
        },
      ]
    })
    paint = (ctx, now) => {
      ctx.save()
      ctx.globalAlpha = opacity / 100
      const t = now == null ? 0 : now * 0.00175
      for (const { hit, y, srcH, sx, sy, phase, amplitude } of sprites) {
        const lift =
          now == null
            ? 0
            : amplitude * (0.63 + 0.49 * Math.sin(t + phase) + 0.13 * Math.cos(t * 1.75 - phase * 0.37))
        hit.y = y - lift
        heights[hit.id] = hit.z + lift
        ctx.drawImage(
          atlas,
          sx,
          sy,
          sw,
          srcH,
          hit.x - dx,
          hit.y + dy - srcH / dpr,
          sw / dpr,
          srcH / dpr,
        )
      }
      ctx.restore()
    }
  }
  g.restore()
  return { heights, hits, paint, rawHeights: heights.slice() }
}
export function pickColumn(p: Projection, hits: ColumnHit[], x: number, y: number, half = 0.45) {
  for (let i = hits.length - 1; i >= 0; i--) {
    const h = hits[i],
      a = x - h.x
    // Intersect the camera ray with the upright square prism.
    if (
      Math.abs(a) > (Math.abs(p.u) + Math.abs(p.v)) * half ||
      y > h.y + p.scale ||
      y < h.y - h.z - p.scale
    )
      continue
    const [cx, cy] = p.inverse(x, y + p.project(h.id % 71, Math.floor(h.id / 71))[1] - h.y)
    const k = h.id % 71,
      r = Math.floor(h.id / 71)
    let low = 0,
      high = h.z
    for (const [delta, rate] of [
      [cx - k, p.sin / (p.t * p.cos + p.r * p.sin)],
      [cy - r, p.cos / (p.t * p.cos + p.r * p.sin)],
    ]) {
      if (Math.abs(rate) < 1e-8) {
        if (Math.abs(delta) > half) high = -1
        continue
      }
      const t0 = (-half - delta) / rate,
        t1 = (half - delta) / rate
      low = Math.max(low, Math.min(t0, t1))
      high = Math.min(high, Math.max(t0, t1))
    }
    if (high >= low) return h.id
  }
}
