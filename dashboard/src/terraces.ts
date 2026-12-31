import { stops, tint } from './mapScale'
import { waveSurface } from './waveSurface'
import {
  clamp,
  footprint,
  pickColumn,
  poly,
  segment,
  type Projection,
  type XY,
  type ColumnHit,
} from './terrain'

const colors = Array.from({ length: 257 }, (_, i) => tint(i / 256, 0.07))
const bucketSize = 14
const rows = 65,
  cols = 71

export function terraces(
  bg: CanvasRenderingContext2D,
  p: Projection,
  levels: Float32Array,
  opacity: number,
  height: number,
  threshold: number,
  probability: boolean,
  smooth: boolean,
  moving: boolean,
  amplitude: number,
) {
  const scale = (p.peak * height) / 100
  const hits: ColumnHit[] = []
  const heights = new Float32Array(levels.length)
  const buckets = new Map<number, ColumnHit[]>()
  const w = bg.canvas.clientWidth,
    h = bg.canvas.clientHeight
  const extent = (Math.abs(p.u) + Math.abs(p.v)) * 0.5
  const depth = (Math.abs(p.r) + Math.abs(p.t)) * 0.5
  const min = probability
    ? threshold / 100
    : smooth
      ? Math.cbrt(threshold / 100)
      : Math.sqrt(threshold / 100)
  for (let id = 0; id < levels.length; id++) {
    if (!levels[id] || levels[id] + 1e-7 < min) continue
    const z = (heights[id] = levels[id] * scale)
    const [x, y] = p.project(id % cols, Math.floor(id / cols))
    if (x + extent < 0 || x - extent > w || y + depth < 0 || y - (smooth ? scale : z) - depth > h)
      continue
    hits.push({ x, y, z, id })
  }
  hits.sort((a, b) => a.y - b.y)
  // Draw soft contact shadows under the occupied portion of the plate.
  bg.save()
  bg.globalAlpha = opacity / 100
  if (smooth && hits.length) {
    const shadow = document.createElement('canvas')
    shadow.width = cols
    shadow.height = rows
    const ctx = shadow.getContext('2d')!
    const tile = ctx.createImageData(cols, rows)
    for (let i = 0; i < levels.length; i++) {
      const j = ((rows - 1 - Math.floor(i / cols)) * cols + (i % cols)) * 4
      tile.data.set([10, 130, 140, heights[i] ? Math.min(175, 248 * levels[i]) : 0], j)
    }
    ctx.putImageData(tile, 0, 0)
    bg.save()
    bg.transform(p.u, p.r, -p.v, -p.t, ...p.project(-0.5, 64.5))
    bg.drawImage(shadow, 0, 0)
    bg.restore()
  }
  const base = footprint(p, 0, 0, 0, 0.5)
  const front = [0, 1, 2, 3].filter((j) => base[j][0] < base[(j + 1) % 4][0] - 1e-6)
  if (!moving)
    for (const { x, y, z } of hits) {
      const shift = Math.min(z * 0.2, p.scale * 1.6)
      poly(bg, footprint(p, x + shift, y + shift * 0.7, 0, 0.58), '#0d4c6329')
    }
  bg.restore()

  if (smooth && hits.length)
    return waveSurface(p, hits, heights, scale, w, h, moving, opacity, amplitude)
  // Paint exposed faces once per camera or data change. Composite the whole
  // solid at the requested opacity so hidden walls cannot bleed through.
  const plate = document.createElement('canvas')
  const ratio = moving ? 0.9 : Math.min(1.65, Math.sqrt(3200000 / (w * h)))
  plate.width = Math.round(w * ratio)
  plate.height = Math.round(h * ratio)
  const ctx = plate.getContext('2d')!
  ctx.scale(ratio, ratio)
  ctx.lineJoin = 'round'
  const axis = (bias: number) => {
    const grad = ctx.createLinearGradient(0, 0, 0, -Math.max(scale, 0.01))
    for (const [q] of stops) grad.addColorStop(q, tint(q, bias))
    return grad
  }
  const shadow = axis(-0.31),
    lit = axis(-0.04)
  for (const hit of hits) {
    const { x, y, id, z } = hit
    for (
      let col = Math.floor((x - extent) / bucketSize);
      col <= Math.floor((x + extent) / bucketSize);
      col++
    ) {
      let row = buckets.get(col)
      if (!row) buckets.set(col, (row = []))
      row.push(hit)
    }
    const a = id % cols,
      b = Math.floor(id / cols)
    const neighbors = [
      b ? id - cols : -1,
      a < cols - 1 ? id + 1 : -1,
      b < rows - 1 ? id + cols : -1,
      a ? id - 1 : -1,
    ]
    ctx.save()
    ctx.translate(x, y)
    const top = footprint(p, 0, 0, z, 0.5)
    for (const j of front) {
      const k = (j + 1) % 4
      const floor = heights[neighbors[j]] ?? 0
      if (floor >= z - 0.01) continue
      const left: XY = [base[j][0], base[j][1] - floor]
      const right: XY = [base[k][0], base[k][1] - floor]
      const shade = left[1] < right[1]
      poly(ctx, [left, right, top[k], top[j]], shade ? shadow : lit, '#045f6f7a', 0.7)
      if (!moving) {
        segment(ctx, top[j], left, '#edffff73', 0.85)
        if (z - floor > 7) segment(ctx, left, right, '#09485866', 1.25)
        // The contour seams are shared absolute heights, not extra cells.
        for (const q of [0.25, 0.5, 0.75]) {
          const at = q * scale
          if (at > floor + 1.5 && at < z - 1.5)
            segment(ctx, [left[0], base[j][1] - at], [right[0], base[k][1] - at], '#fff9cfba', 1.05)
        }
      }
    }
    poly(ctx, top, colors[Math.round(clamp(levels[id], 0, 1) * 256)], '#f1fffeb5', moving ? 0.48 : 0.73)
    ctx.restore()
  }
  function pick(x: number, y: number) {
    return pickColumn(p, buckets.get(Math.floor(x / bucketSize)) ?? [], x, y, 0.5)
  }
  function visible(x: number, y: number, id: number) {
    const at = pick(x, y)
    return at == null || at === id
  }
  function paint(g: CanvasRenderingContext2D) {
    if (!hits.length) return
    g.save()
    g.globalAlpha = opacity / 100
    g.drawImage(plate, 0, 0, w, h)
    g.restore()
  }
  function outline(g: CanvasRenderingContext2D, id: number) {
    const [x, y] = p.project(id % cols, Math.floor(id / cols))
    const z = heights[id]
    const top = footprint(p, x, y, z, 0.5)
    g.save()
    g.lineJoin = 'round'
    if (z > 0) {
      const corners = footprint(p, x, y, 0, 0.5)
      const j = front[0],
        k = (j + 1) % 4
      for (const index of front) {
        const index2 = (index + 1) % 4
        poly(
          g,
          [corners[index], corners[index2], top[index2], top[index]],
          '#12396444',
          '#ffffffeb',
          1.25,
        )
      }
      segment(g, corners[j], corners[k], '#143948', 1)
    }
    poly(g, top, '#fff291', '#063741', 3.4)
    poly(g, top, undefined, 'white', 1.4)
    g.restore()
  }
  return {
    hits,
    heights,
    rawHeights: heights,
    pick,
    visible,
    paint,
    outline,
    advance: undefined,
    heightAt: undefined,
  }
}
