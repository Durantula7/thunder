import { clamp, footprint, poly, segment, type ColumnHit, type Projection, type XY } from './terrain'
import { palette } from './mapScale'

const cols = 71
const rows = 65
const stride = cols + 1
// One small square cap per measured grid cell. The four aprons share their
// outer vertices with adjacent cells, so the mesh has no gaps as the wave travels.
const cap = 0.155
const rgb = Uint8Array.from(palette.flat())
type Vertex = {
  x: number
  y: number
  floor: number
  z: number
  tone: number
  rim: number
  light: number
}
function vertex(x: number, y: number, tone: number, rim: number): Vertex {
  return { x, y, floor: y, z: 0, tone, rim, light: 1 }
}

export function waveSurface(
  p: Projection,
  hits: ColumnHit[],
  heights: Float32Array,
  scale: number,
  viewportWidth: number,
  viewportHeight: number,
  moving: boolean,
  opacity: number,
  amplitude: number,
) {
  const rawHeights = heights.slice()
  // Limit the number of pixels processed on every animation frame, even when
  // expanded. Mouse coordinates continue to use CSS pixels.
  const ratio = moving ? 0.83 : Math.min(1.5, Math.sqrt(1580000 / (viewportWidth * viewportHeight)))
  const w = Math.ceil(viewportWidth * ratio)
  const h = Math.ceil(viewportHeight * ratio)
  const sheet = document.createElement('canvas')
  sheet.width = w
  sheet.height = h
  const ctx = sheet.getContext('2d')!
  const image = ctx.createImageData(w, h)
  const pixels = image.data
  // At a fixed screen point, the higher of two projected surfaces lies closer
  // to the viewer. Retain the winning cell for picking and marker occlusion.
  const depth = new Float32Array(w * h)
  const cells = new Uint16Array(w * h)
  const corners: Vertex[] = []
  const joints: { v: Vertex; a: number; b: number }[] = []
  for (let y = 0; y <= rows; y++)
    for (let x = 0; x <= cols; x++) {
      const [u, v] = p.project(x - 0.5, y - 0.5)
      const a = (y - 1) * cols + x - 1,
        b = a + cols
      const point = vertex(u * ratio, v * ratio, 0, 1)
      corners.push(point)
      if (
        !x ||
        x === cols ||
        !y ||
        y === rows ||
        !heights[a] ||
        !heights[a + 1] ||
        !heights[b] ||
        !heights[b + 1]
      )
        continue
      point.tone = (0.25 * (heights[a] + heights[a + 1] + heights[b] + heights[b + 1])) / scale
      joints.push({ v: point, a, b })
    }
  const capShape = footprint(p, 0, 0, 0, cap)
  const tiles = hits.map(({ id, x, y, z }) => {
    const col = id % cols,
      row = Math.floor(id / cols),
      level = z / scale
    const k = col + row * stride
    const inner = capShape.map(([u, v]) => vertex((x + u) * ratio, (y + v) * ratio, level, 0))
    const outer = [corners[k], corners[k + 1], corners[k + stride + 1], corners[k + stride]]
    return { id, inner, outer }
  })

  // Phases are in grid coordinates. Panning or rotating never redirects the swell.
  const phases = new Float32Array(heights.length)
  const cross = new Float32Array(heights.length)
  const envelope = new Float32Array(heights.length)
  const crests = new Float32Array(heights.length)
  const active: number[] = []
  for (let id = 0; id < heights.length; id++) {
    if (!heights[id]) continue
    const u = (id % cols) - 35,
      v = Math.floor(id / cols) - 32
    const q = heights[id] / scale
    phases[id] = 0.32 * u + 0.19 * v + 0.65 * Math.sin(0.18 * v)
    cross[id] = 0.18 * u - 0.34 * v + 0.45 * Math.cos(0.21 * u)
    // The sea level and the highest density are both pinned. Even at full
    // amplitude every displaced cap remains between those two bounds.
    envelope[id] = (scale * q * (1 - q) * 0.68 * amplitude) / 100
    active.push(id)
  }

  // Barycentric interpolation keeps the colour scale independent of the vertical
  // displacement. Use one shared depth test for both the flat caps and the slopes.
  function triangle(a: Vertex, b: Vertex, c: Vertex, id: number, shade: number) {
    const ux = b.x - a.x,
      uy = b.y - a.y,
      vx = c.x - a.x,
      vy = c.y - a.y
    const det = ux * vy - uy * vx
    if (Math.abs(det) < 0.001) return
    const left = Math.max(0, Math.ceil(Math.min(a.x, b.x, c.x) - 0.5))
    const right = Math.min(w - 1, Math.floor(Math.max(a.x, b.x, c.x) - 0.5))
    const top = Math.max(0, Math.ceil(Math.min(a.y, b.y, c.y) - 0.5))
    const bottom = Math.min(h - 1, Math.floor(Math.max(a.y, b.y, c.y) - 0.5))
    const du = vy / det,
      dv = -uy / det
    const dr1 = b.rim - a.rim,
      dr2 = c.rim - a.rim
    const width = Math.max(0.01, Math.abs(dr1 * du + dr2 * dv) + Math.abs((dr2 * ux - dr1 * vx) / det))
    const feather = Math.max(0.038, Math.min(0.65, width * 0.68 * ratio))
    const su = (left + 0.5 - a.x) * du,
      sv = (left + 0.5 - a.x) * dv
    for (let y = top; y <= bottom; y++) {
      const fy = (y + 0.5 - a.y) / det
      let u = su - fy * vx,
        v = sv + fy * ux
      for (let x = left; x <= right; x++, u += du, v += dv) {
        if (u < -0.00001 || v < -0.00001 || u + v > 1.00001) continue
        const t = 1 - u - v
        const z = a.z * t + b.z * u + c.z * v
        const k = y * w + x
        if (z <= depth[k]) continue
        const tone = a.tone * t + b.tone * u + c.tone * v
        const index = Math.max(0, Math.min(256, Math.round(tone * 256))) * 3
        const brightness = (a.light * t + b.light * u + c.light * v) * shade
        const edge = a.rim * t + b.rim * u + c.rim * v
        const highlight = Math.max(0, 1 - (1 - edge) / feather) * 70
        const i = k * 4
        pixels[i] = rgb[index] * brightness + highlight
        pixels[i + 1] = rgb[index + 1] * brightness + highlight
        pixels[i + 2] = rgb[index + 2] * brightness + highlight
        pixels[i + 3] = Math.min(255, tone * 4700)
        depth[k] = z
        cells[k] = id + 1
      }
    }
  }

  function advance(time: number | null) {
    // Two crossing swells complete two and three cycles respectively.
    const phase = (((time ?? 0) % 7500) * 2 * Math.PI) / 7500
    for (const id of active) {
      const wave =
        time == null
          ? 0
          : 0.76 * Math.sin(phases[id] - 2 * phase) + 0.24 * Math.sin(cross[id] - 3 * phase)
      heights[id] = rawHeights[id] + envelope[id] * wave
      crests[id] = (wave * amplitude) / 100
    }
    for (const { v, a, b } of joints) {
      v.z = (heights[a] + heights[a + 1] + heights[b] + heights[b + 1]) * 0.25
      v.y = v.floor - v.z * ratio
      v.light = 1.0 + (crests[a] + crests[a + 1] + crests[b] + crests[b + 1]) * 0.041
    }
    pixels.fill(0)
    cells.fill(0)
    depth.fill(0)
    for (const { id, inner, outer } of tiles) {
      const z = heights[id]
      const light = 1.015 + crests[id] * 0.21
      for (let i = 0; i < 4; i++) {
        const point = inner[i]
        point.z = z
        point.y = point.floor - z * ratio
        point.light = light
      }
      triangle(inner[0], inner[1], inner[2], id, 1)
      triangle(inner[2], inner[3], inner[0], id, 1)
      for (let i = 0; i < 4; i++) {
        const j = (i + 1) % 4
        const a = outer[i],
          b = outer[j]
        const rise = (z - (a.z + b.z) * 0.5) / (p.scale * (0.5 - cap))
        const facing = (b.floor - a.floor) / (ratio * p.scale)
        const shade = 1 - (0.09 * Math.abs(rise) + 0.22 * rise * facing) / Math.sqrt(1 + rise * rise)
        triangle(a, b, inner[j], id, shade)
        triangle(a, inner[j], inner[i], id, shade)
      }
    }
    ctx.putImageData(image, 0, 0)
  }
  function paint(g: CanvasRenderingContext2D) {
    g.save()
    g.globalAlpha = opacity / 100
    g.drawImage(sheet, 0, 0, w / ratio, h / ratio)
    g.restore()
  }
  function pick(x: number, y: number) {
    const col = Math.floor(x * ratio),
      row = Math.floor(y * ratio)
    if (col < 0 || col >= w || row < 0 || row >= h) return
    const k = cells[row * w + col]
    return k ? k - 1 : undefined
  }
  function visible(x: number, y: number, id: number) {
    const found = pick(x, y)
    return found == null || found === id
  }
  // Match the exact triangles for positions between a grid centre and an edge.
  function heightAt(x: number, y: number, id: number) {
    const z = heights[id]
    if (!z) return 0
    const col = id % cols,
      row = Math.floor(id / cols)
    const u = x - col,
      v = y - row
    const distance = Math.max(Math.abs(u), Math.abs(v))
    if (distance <= cap) return z
    const side = Math.abs(u) > Math.abs(v) ? (u > 0 ? 1 : 3) : v > 0 ? 2 : 0
    const k = col + row * stride
    const i = side === 0 ? k : side === 1 ? k + 1 : side === 2 ? k + stride + 1 : k + stride
    const j = i + (side === 0 ? 1 : side === 1 ? stride : side === 2 ? -1 : -stride)
    const along = side === 0 ? u : side === 1 ? v : side === 2 ? -u : -v
    const outside = clamp((distance - cap) / (0.5 - cap), 0, 1)
    const b = clamp(along + distance - (1 - outside) * 2 * cap, 0, outside)
    return z * (1 - outside) + corners[i].z * (outside - b) + corners[j].z * b
  }
  function outline(g: CanvasRenderingContext2D, id: number) {
    const x = id % cols,
      y = Math.floor(id / cols),
      k = x + y * stride
    const center = p.project(x, y)
    const top = footprint(p, ...center, heights[id], cap)
    const border = [k, k + 1, k + stride + 1, k + stride].map(
      (j): XY => [corners[j].x / ratio, corners[j].y / ratio],
    )
    g.save()
    g.lineJoin = 'round'
    if (heights[id]) {
      for (let i = 0; i < 4; i++) segment(g, border[i], top[i], '#ffffeeac', 1)
      poly(g, top, '#fff291', '#104856', 1.8)
    }
    poly(g, border, undefined, '#0b4756', 3)
    poly(g, border, undefined, '#fffdd8', 1.5)
    g.restore()
  }
  return { hits, heights, rawHeights, advance, paint, pick, visible, outline, heightAt }
}
