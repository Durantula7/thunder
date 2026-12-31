import type { Stroke } from './data'
import { mapPos as pos, mapNeg as neg } from './data'
import { clamp, type XY } from './terrain'

export type Anchor = { x: number; y: number; point: Stroke }
type Flash = Anchor & { floorY: number; bolt: Path2D; branches: Path2D; rise: number }

// Jitter changes only the illustration of the channel. Its end stays on the measured event.
function channel(anchor: Anchor, space: number): Flash {
  const { point } = anchor
  let seed = 1
  for (const c of point.event_id) seed = (Math.imul(seed, 31) + c.charCodeAt(0)) | 0
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed / 4294967296
  }
  const range = clamp(Math.sqrt(Math.abs(point.current_ka)) / 11, 0.18, 1)
  const rise = Math.min(space - 10, 45 + range * 87)
  const path = new Path2D(),
    branches = new Path2D()
  const sections: XY[] = [[0, 0]]
  const sign = anchor.x > 480 ? 1 : -1
  for (let i = 1; i <= 16; i++) {
    const t = i / 16
    const tx = sign * t * rise * 0.33 + Math.sin(t * 10) * rise * 0.08 + rise * 0.16 * (random() - 0.5)
    sections.push([tx, -t * rise])
  }
  function split(start: XY, end: XY, d: number, pen: Path2D) {
    if (!d) {
      pen.lineTo(...end)
      return
    }
    const dx = end[0] - start[0],
      dy = end[1] - start[1],
      shift = (random() - 0.5) * 0.46
    const mid: XY = [(start[0] + end[0]) / 2 + dy * shift, (start[1] + end[1]) / 2 - dx * shift]
    split(start, mid, d - 1, pen)
    split(mid, end, d - 1, pen)
  }
  path.moveTo(0, 0)
  for (let i = 1; i < sections.length; i++) {
    split(sections[i - 1], sections[i], 3, path)
    if (i < 3 || i > 15 || random() < 0.34) continue
    const [x, y] = sections[i]
    const k = random() < 0.5 ? -1 : 1
    const dx = k * (0.08 + random() * 0.23) * rise
    const mid: XY = [x + dx * 0.45, y + rise * 0.08]
    branches.moveTo(x, y)
    split([x, y], mid, 3, branches)
    split(mid, [x + dx, y + rise * (random() * 0.32 + 0.11)], 4, branches)
    branches.moveTo(...mid)
    split(mid, [mid[0] + dx * 0.55, mid[1] - rise * 0.018], 3, branches)
  }
  return { ...anchor, floorY: anchor.y, bolt: path, branches, rise }
}

// A separate transparent canvas paints local pulse effects without rebuilding the map.
export class StormFX {
  private raf = 0
  private last = 0
  private start = 0
  private flashes: Flash[] = []
  private screen?: [number, number, number, number]
  private ctx: CanvasRenderingContext2D
  private query = matchMedia('(prefers-reduced-motion: reduce)')
  private enabled = false
  private solid = true
  private highlighted = ''
  private windowKey = ''
  private activeID = ''
  constructor(
    private canvas: HTMLCanvasElement,
    private current: (point?: Stroke) => void,
  ) {
    this.ctx = canvas.getContext('2d')!
    this.query.addEventListener('change', this.schedule)
    document.addEventListener('visibilitychange', this.schedule)
  }
  set(
    w: number,
    h: number,
    pins: Anchor[],
    solid: boolean,
    enabled: boolean,
    highlighted: string,
    key: string,
    bounds: [number, number, number, number],
    heightAt: (p: Stroke) => number,
  ) {
    this.screen = bounds
    const dpr = Math.min(1.5, window.devicePixelRatio)
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr)
      this.canvas.height = Math.round(h * dpr)
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    }
    if (key !== this.windowKey || highlighted !== this.highlighted || enabled !== this.enabled) {
      this.start = performance.now()
      this.windowKey = key
    }
    this.enabled = enabled
    this.solid = solid
    this.highlighted = highlighted
    this.flashes = pins
      .filter((p) => p.x > 10 && p.x < w - 10 && p.y > 60 && p.y < h - 23)
      .map((p) => ({ ...channel(p, p.y - 22), floorY: p.y + heightAt(p.point) }))
    this.schedule()
  }
  // Keep the flash on the moving surface or column under this event.
  follow(heightAt: (p: Stroke) => number) {
    for (const f of this.flashes) f.y = f.floorY - heightAt(f.point)
  }
  stop() {
    this.enabled = false
    this.schedule()
  }

  private clear() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height)
  }
  private schedule = () => {
    cancelAnimationFrame(this.raf)
    this.clear()
    if (this.enabled && this.flashes.length && !this.query.matches && !document.hidden) {
      this.raf = requestAnimationFrame(this.paint)
    } else if (this.activeID) {
      this.activeID = ''
      this.current()
    }
  }
  private paint = (now: number) => {
    this.raf = requestAnimationFrame(this.paint)
    if (now - this.last < 1000 / 32) return
    this.last = now
    this.clear()
    const t = now - this.start
    const duration = this.highlighted ? 3200 : 2850
    const phase = (t % duration) / duration
    const active = this.highlighted ? 0 : Math.floor(t / duration) % this.flashes.length
    const point = this.flashes[active].point
    if (point.event_id !== this.activeID) {
      this.current(point)
      this.activeID = point.event_id
    }
    const g = this.ctx
    g.save()
    g.globalCompositeOperation = 'lighter'
    if (!this.solid && this.screen) {
      const [left, top, width, height] = this.screen
      const sweep = (now % 5400) / 5400
      const y = top + height * sweep
      g.save()
      g.beginPath()
      g.rect(left, top, width, height)
      g.clip()
      const glow = g.createLinearGradient(0, y - 56, 0, y)
      glow.addColorStop(0, '#37e7ff00')
      glow.addColorStop(1, '#37e7ff1c')
      g.fillStyle = glow
      g.fillRect(left, y - 56, width, 56)
      g.fillStyle = '#92f8ff76'
      g.fillRect(left, y, width, 1)
      g.fillStyle = '#caffff'
      g.fillRect(left, y, 8, 2)
      g.fillRect(left + width - 8, y, 8, 2)
      g.restore()
    }
    this.flashes.forEach((item, i) => {
      const { x, y, point } = item
      const color = point.current_ka >= 0 ? pos : neg
      const local = (t / 1780 + i * 0.34) % 1
      const pulse = i === active ? phase : local
      const strength = clamp(Math.sqrt(Math.abs(point.current_ka)) / 11, 0.17, 1)
      g.save()
      g.translate(x, y)
      g.strokeStyle = color
      g.lineWidth = i === active ? 2 : 1.35
      for (const shift of [0, 0.22]) {
        if (pulse < shift) continue
        const a = (pulse - shift) / (1 - shift)
        const radius = (1 - (1 - a) ** 2) * (19 + strength * 24) + 3
        g.globalAlpha = (1 - a) ** 1.6 * (i === active ? 0.95 : 0.6)
        g.beginPath()
        g.ellipse(0, 0, radius, radius * (this.solid ? 0.49 : 1), 0, 0, Math.PI * 2)
        g.stroke()
      }
      if (i === active) {
        const flare = Math.sin(Math.PI * clamp((phase + 0.03) / 0.56, 0, 1)) ** 1.15
        const power = clamp(0.01 + flare * (0.75 + 0.115 * Math.sin(phase * 19)), 0, 1)
        const aura = g.createRadialGradient(0, 0, 0, 0, 0, 44)
        aura.addColorStop(0, '#ffffff')
        aura.addColorStop(0.25, color)
        aura.addColorStop(1, color + '00')
        g.globalAlpha = 0.65 * power
        g.fillStyle = aura
        g.fillRect(-44, -44, 88, 88)
        g.globalAlpha = power * 0.7
        g.beginPath()
        g.arc(0, 0, 6 + 5 * flare, 0, Math.PI * 2)
        g.strokeStyle = '#d0f5ff'
        g.lineWidth = 1.8
        g.stroke()
        // A short spring oscillation marks the active anchor without displacing the measured coordinate.
        const bounce = 25 + Math.abs(Math.sin(phase * Math.PI * 2)) * 12
        g.globalAlpha = 0.95 * power
        g.beginPath()
        g.moveTo(-6, -bounce - 5)
        g.lineTo(0, -bounce)
        g.lineTo(6, -bounce - 5)
        g.strokeStyle = '#ffffff'
        g.lineWidth = 2
        g.stroke()
        // The plan view uses a pulse only; the elevated view adds an illustrative air channel.
        if (this.solid) {
          g.lineJoin = 'round'
          g.lineCap = 'round'
          const grad = g.createLinearGradient(0, -item.rise, 0, 0)
          grad.addColorStop(0, '#8d9aff00')
          grad.addColorStop(0.28, '#b8caff')
          grad.addColorStop(0.63, '#edfaff')
          grad.addColorStop(1, '#fff')
          g.globalAlpha = 0.8 * power
          g.strokeStyle = grad
          g.lineWidth = 1.1
          g.stroke(item.branches)
          g.shadowColor = point.current_ka > 0 ? '#fa9439' : '#45d4c2'
          g.shadowBlur = 9
          g.lineWidth = 4.5
          g.strokeStyle = color
          g.globalAlpha = 0.36 * power
          g.stroke(item.bolt)
          g.shadowBlur = 7
          g.globalAlpha = power
          g.lineWidth = 2
          g.strokeStyle = grad
          g.stroke(item.bolt)
        }
      }
      g.restore()
    })
    g.restore()
  }
  dispose() {
    cancelAnimationFrame(this.raf)
    this.query.removeEventListener('change', this.schedule)
    document.removeEventListener('visibilitychange', this.schedule)
  }
}
