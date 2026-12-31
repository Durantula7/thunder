<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import {
  Plus,
  Minus,
  LocateFixed,
  Layers,
  Maximize,
  Minimize,
  X,
  Zap,
  Route,
  Move,
  Rotate3d,
  ChevronDown,
} from 'lucide-vue-next'
import { cn, mapNeg as neg, mapPos as pos } from './data'
import { terraces } from './terraces'
import { heightRamp } from './mapScale'
import { StormFX, type Anchor } from './StormFX'
import { drawAxes, locationOf, contours } from './axes'
import { AudioWaveform, Box, Grid2X2, Crosshair, Mountain } from 'lucide-vue-next'
import type { Stroke, Forecast } from './data'
import type { Line, Risk, LineDetail } from './api'
import {
  peakOf,
  projection,
  initialCamera,
  clamp,
  makeField,
  drawSurface,
  drawField,
  pickColumn,
  segment,
  type Projection,
  type XY,
  type Display,
  type ViewMode,
  type Camera,
  type ColumnHit,
} from './terrain'

const props = defineProps<{
  points: Stroke[]
  lines: Line[]
  selected: string
  forecast: Forecast | null
  rank: Risk[]
  lineInfo?: LineDetail
  mode: string
  expanded: boolean
  focus?: Stroke
  frameTitle: string
  peaks: Map<number, number>
  config: Display
  cellFocus?: number
}>()
const emit = defineEmits<{
  line: [id: string]
  expand: []
  toggleView: [mode: ViewMode]
  smoothing: [on: boolean]
  floating: [on: boolean]
  cell: [id: number]
  focus: [p: Stroke]
  clear: []
  clearCell: []
}>()
const solid = computed(() => props.config.view !== 'flat')
const surface = computed(() => props.config.view === 'surface')
const columns = computed(() => props.config.view === 'columns')
const el = ref<HTMLCanvasElement>()
const groundEl = ref<HTMLCanvasElement>()
const peakMarker = ref<HTMLElement>()
const peakLabel = ref<HTMLElement>()
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
const floatEnabled = computed(() => (surface.value ? props.config.waves : props.config.floating))
const peak = computed(() => peakOf(props.peaks, props.forecast?.prob))
const streamIdle = () =>
  !solid.value ||
  !layers[0] ||
  props.config.opacity === 0 ||
  document.hidden ||
  reduced.matches ||
  !floatEnabled.value ||
  (surface.value && (!densityMode.value || props.config.amplitude === 0))

type Surface = ReturnType<typeof terraces>
let relief: Surface | undefined
let mesh: ReturnType<typeof drawField> | Surface | undefined
let bg: CanvasRenderingContext2D
let floatFrame = 0,
  lastFloat = 0

const fxEl = ref<HTMLCanvasElement>()
const motion = ref(!reduced.matches)
let fx: StormFX | undefined
let anchors: Anchor[] = []
const coord = (id: number) => {
  const { x, y } = locationOf(id)
  return 'X ' + x + ' km　Y ' + y + ' km'
}
const pulseEvent = ref<Stroke>()
const axisHeight = ref(150)
const inspected = computed(() => props.focus?.cell_id ?? picked.value)
const densityMode = computed(() => data.value.densityMode)
const elevation = computed(() =>
  props.forecast ? '预测概率 (%)' : densityMode.value ? '相对密度 (%)' : '落雷次数 (次/格)',
)
const scaleTicks = computed(() => {
  if (props.forecast) return [100, 75, 50, 25, 0]
  if (densityMode.value) return [100, 50, 20, 5, 1, 0]
  const m = data.value.maxRaw
  return [...new Set([m, Math.round(m * 0.5625), Math.round(m * 0.25), Math.round(m * 0.0625), 0])]
})
const heightOf = (v: number) =>
  props.forecast
    ? v
    : densityMode.value
      ? Math.cbrt(v / 100) * 100
      : Math.sqrt(v / data.value.maxRaw) * 100
const currentPeak = computed(() => peak.value?.id ?? -1)
const peakMode = computed(() => (props.forecast ? '概率峰值' : '单格峰值'))
const previous3D = initialCamera()
const planCamera: Camera = { yaw: 0, pitch: 1, depth: 0, tx: 0, ty: 0, zoom: 1 }
const panel = ref(false),
  moveTool = ref(false),
  north = ref(0)
const layers = reactive([true, true, true, true, true])
const hasProb = computed(() => !!props.forecast)
// Clear synchronously when a layer is hidden, even while the next terrain paint is busy.
watch(
  () => motion.value && layers[4],
  (enabled) => {
    if (!enabled) fx?.stop()
  },
  { flush: 'sync' },
)
const names = computed(() => [
  props.forecast ? '预测热力' : '实况热力',
  '线路走向',
  '重点线路',
  '风险杆塔',
  '实况落雷',
])
type Tip = { x: number; y: number; point?: Stroke; line?: string; cell?: number }
const tip = ref<Tip>(),
  picked = ref<number>()
const raw = (cell: number) =>
  props.forecast
    ? (props.forecast.prob[cell] * 100).toFixed(2) + '%'
    : cn(props.peaks.get(cell) ?? 0) + ' 次'
const palette: Record<string, string> = {
  red: '#fd5871',
  orange: '#f87928',
  yellow: '#cc9000',
  blue: '#146cf1',
}
const data = computed(() => ({
  ...makeField(props.peaks, props.forecast?.prob, props.config),
  kind: props.mode + '-' + props.config.view + '-' + (props.forecast ? 'forecast' : 'observation'),
  peakKey: props.frameTitle,
}))
// Smoothing is an explicit, independently labelled metric. Do not mix it with
// raw single-cell counts or the forecast probabilities returned by the gateway.
const profile = computed(() =>
  densityMode.value ? data.value.density.map((v) => Math.cbrt(v)) : data.value.levels,
)
const magnitude = (k: number) =>
  densityMode.value
    ? data.value.density[k] * 100
    : props.forecast
      ? props.forecast.prob[k] * 100
      : (props.peaks.get(k) ?? 0)
const measure = (k: number) =>
  densityMode.value
    ? (magnitude(k) > 0 && magnitude(k) < 0.1 ? '<0.1' : magnitude(k).toFixed(1)) + '%'
    : raw(k)
const probe = computed(() => (tip.value?.line ? undefined : tip.value?.cell) ?? inspected.value)
const probeHeight = computed(() => (probe.value == null ? 0 : heightOf(magnitude(probe.value))))

const camera = initialCamera()
const target = initialCamera()
if (!solid.value) {
  Object.assign(camera, { depth: 0, pitch: 1, yaw: 0 })
  Object.assign(target, camera)
}
const mode2 = () => !solid.value
const prefersStill = () => matchMedia('(prefers-reduced-motion:reduce)').matches
let w = 0,
  h = 0,
  g: CanvasRenderingContext2D,
  view: Projection
let hits: ColumnHit[] = [],
  pointHits: [number, number, Stroke][] = [],
  lineHits: [number, number, string][] = []
let lineTags: { x: number; y: number; width: number; name: string }[] = []
let zField = new Float32Array(4615)
type Summit = { id: number; left: number; top: number; label: string; x: number }
const summits = ref<Summit[]>([])
// Keep a few distant local maxima in view for comparison. Nearby cells from
// the same storm compete for a single callout; values come from the Z metric.
function placeSummits(moving: boolean) {
  summits.value = []
  if (moving || !hits.length || !peak.value || (!densityMode.value && peak.value.ties > 24)) return
  const levels = data.value.values
  const candidates = hits.slice().sort((a, b) => levels[b.id] - levels[a.id])
  const ids: number[] = []
  const primary = currentPeak.value
  const [px, py] = atHeight(primary % 71, Math.floor(primary / 71), primary)
  for (const { id, x, y, z } of candidates) {
    const row = Math.floor(id / 71),
      col = id % 71
    if (levels[id] < 0.065 || ids.length >= 4) break
    let higher = false
    for (let r = Math.max(0, row - 1); r <= Math.min(64, row + 1); r++)
      for (let c = Math.max(0, col - 1); c <= Math.min(70, col + 1); c++)
        if (levels[r * 71 + c] > levels[id]) higher = true
    if (higher) continue
    if (ids.some((k) => Math.hypot((k % 71) - col, Math.floor(k / 71) - row) < 7)) continue
    ids.push(id)
    const cap = y - (relief?.heights[id] ?? z)
    if (
      id === primary ||
      (relief && !relief.visible(x, cap, id)) ||
      (columns.value && pickColumn(view, hits, x, cap) !== id) ||
      x < 170 ||
      x > w - 170 ||
      cap < 94 ||
      cap > h - 92
    )
      continue
    if (
      Math.hypot(px - x, py - cap) < (solid.value ? 92 : 56) &&
      !(densityMode.value && magnitude(id) > 99.999)
    )
      continue
    const right = Math.hypot(px - x, py - cap) < 92 ? px > w * 0.49 : x > w * 0.52
    const left = x + (right ? 61 : -61)
    const top = Math.max(84, cap - 34)
    if ((left < 250 && top > h - 200) || (left > w - 220 && top < 278) || (left < 240 && top < 365))
      continue
    if (solid.value && top < 186 && Math.abs(left - (px + (px > w * 0.49 ? -193 : 193))) < 142) continue
    if (summits.value.some((a) => Math.abs(a.left - left) < 108 && Math.abs(a.top - top) < 60)) continue
    if (pins.some((a) => Math.hypot(a.x - left, a.floor - pointHeight(a.p) - 18 - top) < 54)) continue
    const label = densityMode.value
      ? (magnitude(id) < 0.1 ? '<0.1' : +magnitude(id).toFixed(1)) + '%'
      : measure(id)
    summits.value.push({ id, x, left, top, label })
  }
}
function drawSummits() {
  for (const { id, x, left, top } of summits.value) {
    const [, y] = atHeight(id % 71, Math.floor(id / 71), id)
    segment(g, [x, y], [left, top], '#fffffff2', 3)
    segment(g, [x, y], [left, top], '#105e59', 1.45)
    dot(x, y, 3, '#064941', 'white', 1.3)
  }
}

const atHeight = (x: number, y: number, id: number, offset = 0) =>
  view.project(x, y, (relief?.heightAt?.(x, y, id) ?? zField[id]) + offset)
const pointHeight = (p: Stroke) => relief?.heightAt?.(p.x, p.y, p.cell_id) ?? zField[p.cell_id]
const relative = (e: PointerEvent | WheelEvent): XY => {
  const b = el.value!.getBoundingClientRect()
  return [((e.clientX - b.left) * w) / b.width, ((e.clientY - b.top) * h) / b.height]
}
function dot(x: number, y: number, r: number, fill: string, stroke?: string, sw = 1) {
  g.beginPath()
  g.arc(x, y, r, 0, Math.PI * 2)
  g.fillStyle = fill
  g.fill()
  if (stroke) {
    g.strokeStyle = stroke
    g.lineWidth = sw
    g.stroke()
  }
}
function drawLines() {
  const tags: { id: string; xy: XY; col: string; score: number }[] = []
  const sorted = [...props.lines].sort(
    (a, b) => Number(a.line_id === props.selected) - Number(b.line_id === props.selected),
  )
  const inRisk = new Map(props.rank.map((l) => [l.line_id, l]))
  const focusIds = props.lineInfo?.towers.filter((t) => t.exposed).map((t) => t.tower_id)
  for (const l of sorted) {
    if (!l.towers.length) continue
    const r = inRisk.get(l.line_id),
      active = l.line_id === props.selected
    const focus = layers[2] && (active || !!(r && r.risk_level !== 'blue'))
    const color = active ? '#fff18a' : r ? palette[r.risk_level] : '#f1fffe'
    const ids = active && focusIds ? focusIds : r?.exposed_tower_ids
    const visible = layers[1] || focus
    if (visible) {
      // Preserve the line and endpoints but skip sub-pixel backtracking at overview scale.
      let lastX = -1e6,
        lastY = -1e6
      g.beginPath()
      l.towers.forEach((t, i) => {
        const v = view.project(t.x, t.y, 2)
        if (i !== l.towers.length - 1 && Math.abs(v[0] - lastX) + Math.abs(v[1] - lastY) < 3.8) return
        if (i === 0) g.moveTo(...v)
        else g.lineTo(...v)
        lastX = v[0]
        lastY = v[1]
        lineHits.push([...v, l.line_id])
      })
      g.lineJoin = 'round'
      g.lineWidth = focus ? 5 : 3.2
      g.strokeStyle = '#073638aa'
      g.stroke()
      g.lineWidth = focus ? 3 : 1.2
      g.strokeStyle = color
      g.stroke()
      const t = l.towers[Math.floor(l.towers.length * 0.5)]
      const xy = view.project(t.x, t.y, 2)
      if (focus || camera.zoom > 1.3) dot(...xy, focus ? 5 : 3, color, 'white', 1.3)
      tags.push({
        id: l.line_id,
        xy,
        col: color,
        score: active ? 10000 : r ? r.risk_score : (props.peaks.get(t.cell_id) ?? 0),
      })
    }
    if (layers[3] && props.forecast)
      for (const t of l.towers) {
        if (ids ? ids.includes(t.tower_id) : props.forecast.prob[t.cell_id] >= 0.35)
          dot(...view.project(t.x, t.y, 2.2), active ? 2.7 : 1.65, '#ff5666')
      }
  }
  return tags.sort((a, b) => b.score - a.score)
}
// Overview glyphs are centred on the actual middle tower, at the same XY as the leader.
const pylon = new Path2D(
  'M-6 0 L-2 -12 L-1 -22 L0 -27 L1 -22 L2 -12 L6 0 M-5 -2 L2 -10 L-2 -15 L1 -20 M5 -2 L-2 -10 L2 -15 L-1 -20 M-8 -18 L0 -22 L8 -18 Z M-10 -12 L0 -16 L10 -12 Z M-7 -18 V-15 M7 -18 V-15 M-9 -12 V-9 M9 -12 V-9',
)
function markPylon(x: number, y: number, color: string, id: string) {
  g.save()
  g.translate(x, y)
  g.lineCap = 'round'
  g.strokeStyle = '#123839'
  g.lineWidth = 3.8
  g.stroke(pylon)
  g.strokeStyle = color
  g.lineWidth = 1.45
  g.stroke(pylon)
  g.restore()
  for (const dy of [6, 12, 18, 24]) lineHits.unshift([x, y - dy, id])
}
function labelLines(tags: ReturnType<typeof drawLines>) {
  g.textAlign = 'center'
  g.font = 'bold 15px Rajdhani, Arial'
  const limit = camera.zoom > 1.7 ? 10 : 2
  for (const {
    xy: [x, y],
    id,
    col,
  } of tags) {
    if (lineTags.length >= limit || x < 0 || x > w || y < 0 || y > h) continue
    if (lineTags.some((a) => Math.hypot(a.x - x, a.y - y) < 46)) continue
    const right = x > w * 0.54
    const tx = x + (right ? 99 : -104),
      ty = y + (right ? 28 : 32)
    if (tx < 48 || tx > w - 60 || ty < 80 || ty > h - 93) continue
    if (
      pins.some((a) => Math.abs(a.x - tx) < 59 && Math.abs(a.floor - pointHeight(a.p) - 18 - ty) < 31)
    )
      continue
    if (summits.value.some((s) => Math.abs(s.left - tx) < 80 && Math.abs(s.top - ty) < 40)) continue
    if (lineTags.some((t) => Math.abs(t.x - tx) < 84 && Math.abs(t.y - ty) < 30)) continue
    lineTags.push({ x: tx, y: ty, width: 78, name: id })
    segment(g, [x, y], [tx, ty], '#082c34de', 2.4)
    segment(g, [x, y], [tx, ty], col + 'bd', 1.35)
    if (camera.zoom <= 1.55) dot(x, y, 3, '#075359', 'white', 1.25)
    if (props.selected === id || camera.zoom > 1.55) markPylon(x, y, col, id)
    g.beginPath()
    g.roundRect(tx - 38, ty - 13, 76, 26, 6)
    g.fillStyle = id === props.selected ? col : '#11333af2'
    g.fill()
    g.lineWidth = 1
    g.strokeStyle = col + 'ad'
    g.stroke()
    g.fillStyle = id === props.selected ? '#0a1734' : col
    g.fillText(id, tx, ty + 5)
  }
}
const bolt = new Path2D('M 2 -9 L -6 1 L -1 1 L -3 9 L 6 -2 L 1 -2 Z')
// Build the sampling and marker selection only when the data or camera changes.
// This avoids hundreds of dots switching on/off at the edge of a screen bin during a wave.
type PlacedStroke = { x: number; floor: number; p: Stroke; radius: number }
let dots: PlacedStroke[] = []
let pins: PlacedStroke[] = []
function prepareMarks() {
  pointHits = []
  pins = []
  dots = []
  if (!layers[4]) return
  const occupied = new Set<number>()
  const spacing = solid.value ? 22 : 16
  const groups = new Map<number, PlacedStroke>()
  const density = Math.min(1.5, camera.zoom ** 0.5)
  for (const p of props.points) {
    const [x, floor] = view.project(p.x, p.y, 1)
    const y = floor - pointHeight(p)
    if (relief && !relief.visible(x, y + 1, p.cell_id)) continue
    if (x < 1 || x > w - 1 || y < -14 || y > h + 15) continue
    const bin = Math.floor(y / spacing) * 10000 + Math.floor(x / spacing)
    const amp = Math.abs(p.current_ka)
    const rec = { x, floor, p, radius: Math.min(4.2, 1.05 + 0.19 * Math.sqrt(amp)) * density }
    pointHits.push([x, floor, p])
    if (!occupied.has(bin)) {
      occupied.add(bin)
      dots.push(rec)
    }
    const group = Math.floor(y / 65) * 10000 + Math.floor(x / 74)
    if (amp > Math.max(12, Math.abs(groups.get(group)?.p.current_ka ?? 0))) groups.set(group, rec)
  }
  for (const rec of [...groups.values()].sort(
    (a, b) => Math.abs(b.p.current_ka) - Math.abs(a.p.current_ka),
  )) {
    if (pins.length >= 2) break
    const { x, floor, p } = rec
    const y = floor - pointHeight(p)
    if (currentPeak.value >= 0 && (!solid.value || relief?.advance)) {
      const [px, py] = atHeight(
        currentPeak.value % 71,
        Math.floor(currentPeak.value / 71),
        currentPeak.value,
      )
      if (Math.hypot(x - px, y - py - 18) < 53) continue
    }
    if (y < 97 || x < w * 0.1 || x > w * 0.91 || y > h - 100 || p.cell_id === currentPeak.value)
      continue
    if (pins.some((a) => Math.hypot(x - a.x, y - (a.floor - pointHeight(a.p))) < 76)) continue
    pins.push(rec)
    pointHits.push([x, floor - 18, p])
  }
}
function drawStrokes() {
  const paths = [new Path2D(), new Path2D(), new Path2D()]
  for (const { x, floor, p, radius } of dots) {
    const y = floor - pointHeight(p)
    if (relief?.advance && !relief.visible(x, y + 1, p.cell_id)) continue
    const group = paths[p.current_ka > 0 ? 0 : p.current_ka < 0 ? 1 : 2]
    const dotSize = radius * 0.9
    group.moveTo(x + dotSize, y)
    group.arc(x, y, dotSize, 0, Math.PI * 2)
  }
  g.save()
  g.globalAlpha = 0.88
  g.lineWidth = 0.55
  g.strokeStyle = '#12333f'
  paths.forEach((path, i) => {
    g.fillStyle = [pos, neg, '#eef7ff'][i]
    g.fill(path)
    g.stroke(path)
  })
  g.restore()
  for (const { x, floor, p } of pins) {
    const y = floor - pointHeight(p),
      tone = p.current_ka > 0 ? pos : neg
    const top = y - 18
    anchors.push({ x, y, point: p })
    segment(g, [x, y], [x, top], tone, 1.6)
    dot(x, y, 3, tone, '#fff', 0.9)
    g.save()
    g.translate(x, top)
    dot(0, 0, 10.5, '#0b2b34', tone, 1.5)
    g.scale(0.82, 0.82)
    g.fillStyle = tone
    g.fill(bolt)
    g.restore()
  }
}
// Ease new elevations into place without moving the event or grid coordinates.
let animFrom = 0,
  baseField: Float32Array | undefined
let interpolated: Float32Array | undefined
watch(data, (next, old) => {
  // Raw and forecast layers have different units. Never blend across a mode switch.
  if (
    !old ||
    !peak.value ||
    prefersStill() ||
    !solid.value ||
    next.kind !== old.kind ||
    next.peakKey === old.peakKey ||
    props.forecast ||
    !layers[0]
  ) {
    interpolated = undefined
    baseField = undefined
    return
  }
  baseField = interpolated ?? (densityMode.value ? old.density.map((v) => Math.cbrt(v)) : old.levels)
  animFrom = performance.now()
})
function draw(moving: boolean) {
  if (!g || !w) return
  // Shared 3D framing keeps the grid fixed when changing rendering style.
  view = projection(w, h, { ...camera, pitch: Math.max(0.28, camera.pitch - 0.04 * camera.depth) })
  view.peak *= 1.17
  north.value = view.north
  // Fit the active surface or columns at the standard camera, including sparse frames at the north edge.
  if (
    camera.depth > 0.001 &&
    camera.zoom <= 1.001 &&
    Math.abs(camera.tx) < 1 &&
    Math.abs(camera.ty) < 1
  ) {
    const levels = interpolated ?? profile.value
    let height = view.peak
    for (let k = 0; k < levels.length; k++) {
      if (!levels[k]) continue
      const [, y] = view.project(k % 71, Math.floor(k / 71))
      height = Math.min(height, (y - 83) / (levels[k] * Math.max(1, props.config.height / 100)))
    }
    view.peak = Math.max(0, height)
  }
  axisHeight.value = Math.min(196, h * 0.245)
  const dpr = moving ? 0.85 : 1.35
  cancelAnimationFrame(floatFrame)
  for (const ctx of [bg, g]) {
    const element = ctx.canvas
    const resolution =
      ctx === g && !moving && !streamIdle()
        ? surface.value
          ? Math.min(dpr, Math.sqrt(1900000 / (w * h)))
          : Math.min(dpr, 1.1)
        : dpr
    if (element.width !== Math.round(w * resolution) || element.height !== Math.round(h * resolution)) {
      element.width = Math.round(w * resolution)
      element.height = Math.round(h * resolution)
      ctx.setTransform(resolution, 0, 0, resolution, 0, 0)
    }
    ctx.clearRect(0, 0, w, h)
  }
  relief = undefined
  mesh = undefined
  anchors = []
  hits = []
  lineHits = []
  pointHits = []
  lineTags = []
  drawSurface(bg, view, camera, h, moving)
  if (layers[0] && props.config.opacity > 0) {
    if (surface.value && camera.depth > 0.001) {
      relief = terraces(
        bg,
        view,
        interpolated ?? profile.value,
        props.config.opacity,
        props.config.height,
        props.config.threshold,
        hasProb.value,
        densityMode.value,
        moving,
        props.config.amplitude,
      )
      mesh = relief
    } else
      mesh = drawField(
        bg,
        view,
        data.value.values,
        data.value.ground,
        interpolated ?? data.value.levels,
        props.config.opacity,
        props.config.height,
        camera.depth < 0.001,
        densityMode.value || (columns.value && props.config.smooth),
        moving,
      )
    zField = mesh.heights
    hits = mesh.hits
    if (camera.depth < 0.001 && (densityMode.value || hasProb.value)) {
      bg.save()
      bg.globalAlpha = props.config.opacity / 100
      contours(bg, view, data.value.values)
      bg.restore()
    }
  } else zField = new Float32Array(4615)
  drawAxes(bg, view, camera.depth < 0.001, inspected.value)
  const float = !moving && mesh?.paint && mesh.hits.length && !streamIdle()
  const waveTime = !streamIdle() ? performance.now() : null
  relief?.advance?.(waveTime)
  prepareMarks()
  placeSummits(moving)
  drawForeground(float ? waveTime : null)
  if (float) floatFrame = requestAnimationFrame(tickFloat)
  fx?.set(
    w,
    h,
    anchors,
    solid.value,
    motion.value && layers[4] && !moving,
    props.focus?.event_id ?? '',
    props.frameTitle,
    [...view.project(-0.5, 64.5), 71 * view.scale, 65 * view.scale],
    pointHeight,
  )
}
function tickFloat(time: number) {
  if (streamIdle() || !mesh?.paint) return
  floatFrame = requestAnimationFrame(tickFloat)
  if (time - lastFloat < (relief ? 31 : 40)) return
  lastFloat = time
  relief?.advance?.(time)
  drawForeground(time)
  fx?.follow(pointHeight)
}
function drawForeground(time: number | null) {
  g.clearRect(0, 0, w, h)
  lineTags = []
  lineHits = []
  anchors = []
  mesh?.paint?.(g, time)
  const tags = drawLines()
  if (relief && probe.value != null) relief.outline(g, probe.value)
  if (layers[4]) drawStrokes()
  labelLines(tags)
  if (layers[4] && props.points.length && !anchors.length) {
    const point = props.points.reduce((a, b) =>
      Math.abs(a.current_ka) > Math.abs(b.current_ka) ? a : b,
    )
    const [x, y] = atHeight(point.x, point.y, point.cell_id)
    anchors.push({ x, y, point })
  }
  if (props.focus && layers[4]) {
    const [x, y] = atHeight(props.focus.x, props.focus.y, props.focus.cell_id)
    anchors = [{ x, y, point: props.focus }]
  }
  drawSummits()
  pinPeak()
  if (props.focus && layers[4]) {
    const f = props.focus
    const [x, y] = atHeight(f.x, f.y, f.cell_id, 1)
    dot(x, y, 18, '#ffffff35', '#ffe168', 2)
    dot(x, y, 12, '#1e57ff38', '#fff', 2.5)
    dot(x, y, 4, '#ffee42', '#2247cc', 2)
  } else if (picked.value != null) {
    const k = picked.value
    if (!relief) dot(...atHeight(k % 71, Math.floor(k / 71), k), 11, '#145cff4a', '#fbff87', 2)
  }
}
// Keep the locator anchored to the same grid prism during rotation, pan and float.
function pinPeak() {
  const tag = peakLabel.value,
    mark = peakMarker.value
  const id = currentPeak.value
  if (!tag || !mark || id < 0) return
  const [x, y] = atHeight(id % 71, Math.floor(id / 71), id, 1)
  const onScreen =
    layers[0] &&
    props.config.opacity > 0 &&
    data.value.values[id] > 0 &&
    x >= 18 &&
    x <= w - 18 &&
    y >= 56 &&
    y <= h - 30
  mark.style.display = onScreen ? 'block' : 'none'
  mark.style.transform = 'translate3d(' + x + 'px,' + y + 'px,0)'
  // Keep the clickable badge fixed while the pin follows the floating top.
  const fixedY = view.project(id % 71, Math.floor(id / 71), mesh?.rawHeights[id] ?? 0)[1]
  const direction = x > w * 0.49 ? -1 : 1
  const dx = clamp(x + direction * (solid.value ? 193 : 172) - 98, 20, w - 223)
  const dy = clamp(fixedY - (solid.value ? 96 : 158), 72, h - 179)
  const blocked =
    (dx < 187 && dy < 263) ||
    (dy < 287 && dx > w - 355) ||
    (dy > h - 195 && (dx < 247 || dx > w - 281)) ||
    (inspected.value != null && dx < 218 && dy < 325)
  // Keep the entire 2D grid readable at the overview zoom. At larger zoom
  // levels the margin disappears, so use the floating label again.
  const docked = !solid.value && view.project(-0.5, 0)[0] > 280
  const left = docked ? 22 : onScreen && !blocked ? dx : w / 2 - 101
  const top = docked ? (inspected.value != null ? 423 : 259) : onScreen && !blocked ? dy : 70
  tag.style.transform = 'translate3d(' + left + 'px,' + top + 'px,0)'
  if (onScreen && docked) {
    // Project the peak to both measurement axes instead of drawing a
    // diagonal leader across the ticks or the selected-cell details.
    const center = view.project(id % 71, Math.floor(id / 71))
    const foot: XY = [center[0], view.project(0, -0.5)[1]]
    const side: XY = [view.project(-0.5, 0)[0], center[1]]
    g.save()
    g.setLineDash([6, 4])
    for (const end of [foot, side]) {
      segment(g, end, center, '#fff8dfbb', 2.9)
      segment(g, end, center, '#a35419', 1.45)
    }
    g.setLineDash([])
    for (const end of [foot, side]) dot(...end, 4, '#e77825', 'white', 1.5)
    g.restore()
  } else if (onScreen) {
    const join: XY = [x + (x > left + 90 ? -30 : 30), y - 29]
    const end: XY = [x > left + 90 ? left + 195 : left + 1, top + 43]
    if (Math.abs(x - end[0]) < 310) {
      segment(g, [x, y], join, '#543014b0', 3.3)
      segment(g, join, end, '#543014b0', 3.3)
      segment(g, [x, y], join, '#ffe2a0', 1.5)
      segment(g, join, end, '#ffe2a0', 1.5)
    }
  }
}
let raf = 0,
  ro: ResizeObserver,
  previous = 0
const keys = Object.keys(camera) as (keyof Camera)[]
function animate(now: number) {
  raf = 0
  let moving = false
  const factor = prefersStill() ? 1 : 1 - Math.exp(-clamp(now - previous, 10, 180) / 47)
  previous = now
  for (const key of keys) {
    const delta = target[key] - camera[key]
    if (Math.abs(delta) > (key === 'tx' || key === 'ty' ? 0.28 : 0.002) && factor !== 1) {
      moving = true
      camera[key] += delta * factor
    } else camera[key] = target[key]
  }
  if (baseField) {
    const t = clamp((now - animFrom) / 165, 0, 1)
    if (t >= 1) {
      baseField = undefined
      interpolated = undefined
    } else {
      const ease = 1 - (1 - t) ** 3
      interpolated = baseField.map((v, i) => v + (profile.value[i] - v) * ease)
      moving = true
    }
  }
  draw(moving)
  if (moving) refresh()
}
watch(probe, () => {
  if (relief && streamIdle() && !raf) drawForeground(null)
})
function refresh() {
  if (!raf) raf = requestAnimationFrame(animate)
}
function reset() {
  Object.assign(target, initialCamera(), mode2() ? { yaw: 0, pitch: 1, depth: 0 } : {})
  tip.value = undefined
  refresh()
}
function orient() {
  target.yaw = 0
  target.tx = 0
  target.ty = 0
  refresh()
}
function zoomBy(ratio: number, x = w / 2, y = h / 2) {
  const before = target.zoom
  target.zoom = clamp(before * ratio, 0.7, 4.5)
  target.tx = clamp(x - w / 2 - ((x - w / 2 - target.tx) * target.zoom) / before, -w, w)
  target.ty = clamp(y - h / 2 - ((y - h / 2 - target.ty) * target.zoom) / before, -h, h)
  tip.value = undefined
  refresh()
}
function wheel(e: WheelEvent) {
  const [x, y] = relative(e)
  zoomBy(Math.exp(-clamp(e.deltaY, -140, 140) * 0.0017), x, y)
}
onMounted(() => {
  g = el.value!.getContext('2d')!
  bg = groundEl.value!.getContext('2d')!
  document.addEventListener('visibilitychange', refresh)
  reduced.addEventListener('change', motionPreference)
  fx = new StormFX(fxEl.value!, (p) => (pulseEvent.value = p))
  ro = new ResizeObserver(() => {
    const element = el.value!
    w = element.clientWidth
    h = element.clientHeight
    refresh()
  })
  ro.observe(el.value!)
  document.fonts.ready.then(refresh)
  if (!prefersStill() && solid.value) camera.depth = 0.35
})
function motionPreference() {
  motion.value = !reduced.matches
  refresh()
}
onBeforeUnmount(() => {
  cancelAnimationFrame(floatFrame)
  document.removeEventListener('visibilitychange', refresh)
  reduced.removeEventListener('change', motionPreference)
  fx?.dispose()
  ro.disconnect()
  cancelAnimationFrame(raf)
})
watch(
  () => [
    floatEnabled.value,
    motion.value,
    props.points,
    props.lines,
    props.selected,
    props.forecast,
    props.rank,
    props.lineInfo,
    props.focus,
    picked.value,
    data.value,
    props.config.view,
    props.config.amplitude,
    props.config.height,
    props.config.opacity,
    ...layers,
  ],
  refresh,
)
watch(
  () => solid.value,
  (solid) => {
    tip.value = undefined
    moveTool.value = false
    // The two projections share the data and selections but remember their own camera.
    Object.assign(solid ? planCamera : previous3D, target)
    Object.assign(target, solid ? previous3D : planCamera)
    const k = inspected.value
    if (k != null) {
      const pose = projection(w, h, target)
      const [x, y] = pose.project(k % 71, Math.floor(k / 71))
      if (x < 180 || x > w - 130 || y < 135 || y > h - 76) {
        target.tx += w / 2 - x
        target.ty += h / 2 - y
      }
    }
    refresh()
  },
)
watch(
  () => [props.mode, props.frameTitle, props.selected, props.forecast, props.peaks],
  () => {
    tip.value = undefined
    picked.value = undefined
  },
)
watch(
  () => props.focus,
  (p) => {
    if (!p || !view) return
    layers[4] = true
    const [x, y] = atHeight(p.x, p.y, p.cell_id)
    if (x < 225 || x > w - 100 || y < 90 || y > h - 90) {
      target.tx += w / 2 - x
      target.ty += h / 2 - y
    }
    refresh()
  },
)
let drag: XY | undefined,
  changed = false
function down(e: PointerEvent) {
  drag = relative(e)
  changed = false
  panel.value = false
  tip.value = undefined
  el.value!.setPointerCapture(e.pointerId)
}
function move(e: PointerEvent) {
  const [x, y] = relative(e)
  if (drag) {
    const a = x - drag[0],
      b = y - drag[1]
    if (changed || Math.abs(a) + Math.abs(b) > 3) {
      changed = true
      drag = [x, y]
      if (mode2() || moveTool.value || e.shiftKey) {
        target.tx = clamp(target.tx + a, -w, w)
        target.ty = clamp(target.ty + b, -h, h)
      } else {
        target.yaw += a * 0.006
        target.pitch = clamp(target.pitch - b * 0.0025, 0.3, 0.94)
      }
      refresh()
    }
    return
  }
  if (!view) return
  const a = lineTags.find((t) => Math.abs(x - t.x) < t.width / 2 && Math.abs(y - t.y) < 14)
  const l = a?.name ?? lineHits.find(([px, py]) => Math.abs(px - x) + Math.abs(py - y) < 5)?.[2]
  let point: Stroke | undefined,
    dist = 3 * 3
  for (const [px, floor, p] of pointHits) {
    const py = floor - pointHeight(p)
    const d = (x - px) ** 2 + (y - py) ** 2
    if (d < dist) {
      dist = d
      point = p
    }
  }
  const [cx, cy] = view.inverse(x, y)
  const block = columns.value ? pickColumn(view, hits, x, y) : relief?.pick(x, y)
  if (block != null && point?.cell_id !== block) point = undefined
  let cell = block ?? point?.cell_id
  if (cell == null && cx >= -0.5 && cx < 70.5 && cy >= -0.5 && cy < 64.5)
    cell = Math.round(cy) * 71 + Math.round(cx)
  if (l || cell != null)
    tip.value = {
      x: Math.min(w - 245, x + 17),
      y: clamp(y + 16, 12, h - (densityMode.value && point ? 155 : 125)),
      cell,
      point: l ? undefined : point,
      line: l,
    }
  else tip.value = undefined
}
function up(e: PointerEvent) {
  drag = undefined
  if (changed) return
  move(e)
  if (tip.value?.line) {
    emit('line', tip.value.line)
    return
  }
  if (tip.value?.point) emit('focus', tip.value.point)
  else emit('clear')
  picked.value = tip.value?.cell
  if (props.forecast && picked.value != null) emit('cell', picked.value)
}
watch(
  () => props.cellFocus,
  (k) => {
    if (k == null) return
    picked.value = k
    if (!view) return
    const [x, y] = atHeight(k % 71, Math.floor(k / 71), k)
    if (x < 200 || x > w - 100 || y < 85 || y > h - 70) {
      target.tx += w / 2 - x
      target.ty += h / 2 - y
    }
    refresh()
  },
)
function selectPeak(k = currentPeak.value) {
  if (k < 0) return
  if (props.forecast) emit('cell', k)
  emit('clear')
  picked.value = k
  const [x, y] = atHeight(k % 71, Math.floor(k / 71), k)
  if (x < 220 || x > w - 220 || y < 84 || y > h - 85) {
    target.tx += w / 2 - x
    target.ty += h / 2 - y
  }
  refresh()
}
function clear() {
  emit('clearCell')
  emit('clear')
  picked.value = undefined
}
</script>
<template>
  <section class="geo panel" :class="{ wide: expanded, plan: !solid, surface, energised: motion }">
    <canvas ref="groundEl" class="terrain-base" aria-hidden="true" />
    <canvas
      ref="el"
      :aria-label="
        solid
          ? (surface ? '三维阶梯格网' : '三维雷电格网') +
            '。X 轴向东，Y 轴向北，单位公里。Z 轴为' +
            elevation
          : '二维雷电格网。X 轴西向东 142 公里，Y 轴南向北 130 公里'
      "
      :class="{ grab: solid && !moveTool }"
      @pointerdown="down"
      @pointermove="move"
      @pointerup="up"
      @pointerleave="tip = undefined"
      @pointercancel="drag = undefined"
      @wheel.prevent="wheel"
      @dblclick="reset"
    />
    <canvas ref="fxEl" class="strike-layer" aria-hidden="true" />
    <div class="map-caption">
      <h2>
        {{
          surface
            ? hasProb
              ? '风险概率格网'
              : densityMode
                ? '落雷密度地形'
                : '落雷次数格网'
            : solid
              ? hasProb
                ? '雷电风险柱图'
                : '落雷柱状分布'
              : hasProb
                ? '风险概率等值图'
                : densityMode
                  ? '落雷密度热力图'
                  : '单格落雷热力图'
        }}
      </h2>
      <span>{{ frameTitle }}</span>
    </div>
    <div class="maptools">
      <div
        role="group"
        aria-label="地图视图"
        class="view-switch"
        :class="{ isPlan: !solid, isTerrain: surface }"
      >
        <button :aria-pressed="!solid" @click="emit('toggleView', 'flat')"><Grid2X2 />2D 热力</button>
        <button :aria-pressed="solid && !surface" @click="emit('toggleView', 'columns')">
          <Box />3D 柱图
        </button>
        <button :aria-pressed="surface" @click="emit('toggleView', 'surface')">
          <Mountain />3D 地形
        </button>
      </div>
      <button
        @click="motion = !motion"
        aria-label="雷电脉冲"
        :class="{ active: motion }"
        :aria-pressed="motion"
        title="雷电脉冲 · 循环强调实际记录，不代表新增事件"
      >
        <AudioWaveform />闪电
      </button>
      <button title="地图图层" @click="panel = !panel" :class="{ active: panel }">
        <Layers />图层<ChevronDown />
      </button>
      <button aria-label="切换大图" @click="emit('expand')">
        <Minimize v-if="expanded" /><Maximize v-else />
      </button>
    </div>
    <button class="compass" title="指北复位" @click="orient" aria-label="指北复位">
      <div :style="{ transform: 'rotate(' + north + 'deg)' }">
        <small>北</small
        ><svg viewBox="0 0 40 47">
          <path fill="#7deaff" d="M20 1L7 36L20 29Z" />
          <path fill="#6a96fd" d="M20 1L33 36L20 29Z" />
          <path fill="#7696ca" d="M20 33L10 38L20 45L30 38Z" />
        </svg>
      </div>
    </button>
    <div v-if="panel" class="floating options">
      <div class="row">
        <h2>图层管理</h2>
        <button aria-label="关闭图层" @click="panel = false"><X /></button>
      </div>
      <label v-for="(label, i) in names" :key="i"
        >{{ label }}<input type="checkbox" v-model="layers[i]"
      /></label>
    </div>
    <div class="zoom">
      <button
        v-if="solid"
        :title="moveTool ? '改为旋转' : '改为平移'"
        :aria-label="moveTool ? '切换旋转' : '切换平移'"
        :class="{ active: moveTool }"
        @click="moveTool = !moveTool"
      >
        <Move v-if="moveTool" /><Rotate3d v-else />
      </button>
      <button title="放大" @click="zoomBy(1.25)"><Plus /></button>
      <button title="缩小" @click="zoomBy(0.8)"><Minus /></button>
      <button title="复位" aria-label="地图复位" @click="reset"><LocateFixed /></button>
    </div>
    <button
      v-for="s in summits"
      :key="s.id"
      class="summit"
      :data-cell="s.id"
      :style="{ left: s.left + 'px', top: s.top + 'px' }"
      :title="'格点 ' + s.id + ' · ' + elevation + ' ' + s.label + ' · 点击定位'"
      @click="selectPeak(s.id)"
    >
      {{ s.label }}
    </button>
    <div v-if="peak" ref="peakMarker" class="peak-marker" aria-hidden="true"><i></i></div>
    <button
      v-if="peak"
      ref="peakLabel"
      :data-cell="peak.id"
      class="peak-label"
      @click="selectPeak()"
      aria-label="定位当前峰值"
      title="按原始值标记峰值，点击定位"
    >
      <div>
        <span>{{ peakMode }}</span
        ><strong>{{ raw(peak.id) }}</strong>
      </div>
      <div>
        <span
          >格点 {{ peak.id }}<template v-if="peak.ties > 1"> · {{ peak.ties }} 格并列</template></span
        ><Crosshair />
      </div>
      <span class="peak-xy">{{ coord(peak.id) }}</span>
    </button>
    <span class="empty-peak" v-else>{{ hasProb ? '当前概率均为 0' : '当前窗口无落雷' }}</span>
    <button
      v-if="motion && pulseEvent && !focus && picked == null && layers[4]"
      class="pulse-readout"
      :style="{ '--pulse-tone': pulseEvent.current_ka > 0 ? pos : neg }"
      title="定位回看中的落雷记录"
      @click="emit('focus', pulseEvent)"
    >
      <Zap /><span>落雷回看</span>
      <Transition name="jump" mode="out-in"
        ><b :key="pulseEvent.event_id"
          >{{ pulseEvent.time.slice(11, 19) }}　{{ pulseEvent.current_ka > 0 ? '+' : ''
          }}{{ pulseEvent.current_ka.toFixed(1) }} kA</b
        ></Transition
      >
    </button>
    <div
      v-if="layers[0] && config.opacity > 0"
      class="zkey"
      :title="
        hasProb
          ? '方格高度与发布概率成正比'
          : densityMode
            ? '按当前窗口平滑密度的最大值归一化，采用立方根刻度'
            : '按原始次数的平方根绘制高度，刻度标注实际次数'
      "
    >
      <b>{{ solid ? 'Z' : '色阶' }} · {{ elevation }}</b>
      <div class="zline" :style="{ height: axisHeight + 'px', '--spectrum': heightRamp }">
        <i v-if="probe != null" class="scale-probe" :style="{ bottom: probeHeight + '%' }"></i>
        <span v-for="v in scaleTicks" :key="v" :style="{ bottom: heightOf(v) + '%' }">{{ v }}</span>
      </div>
    </div>
    <div class="map-key">
      <div class="marks">
        <span :style="{ color: pos }"><Zap />正闪</span><span :style="{ color: neg }"><Zap />负闪</span
        ><span><Route />线路</span>
      </div>
      <template v-if="layers[0] && config.opacity > 0">
        <div class="step-legend">
          <span><i></i><i></i><i></i></span>
          {{ solid ? '越高' : '颜色越暖' }}，{{
            hasProb ? '概率越大' : densityMode ? '落雷越密' : '落雷越多'
          }}
        </div>
        <div v-if="columns" class="step-select" role="group" aria-label="格柱动态">
          <button :aria-pressed="config.floating" @click="emit('floating', true)">漂浮格柱</button>
          <button :aria-pressed="!config.floating" @click="emit('floating', false)">静止格柱</button>
        </div>
        <div v-else-if="!hasProb" class="step-select" role="group" aria-label="格网显示依据">
          <button :aria-pressed="densityMode" @click="emit('smoothing', true)">平滑密度</button>
          <button :aria-pressed="!densityMode" @click="emit('smoothing', false)">单格次数</button>
        </div>
      </template>
    </div>
    <div class="hints">
      {{ solid && !moveTool ? '拖动旋转 · Shift + 拖动平移' : '拖动平移' }}　/　滚轮缩放
    </div>
    <div class="distance">西南原点 · 每格 2 km</div>
    <div v-if="(focus && layers[4]) || picked != null" class="floating selected-point">
      <div class="row">
        <strong>格点 {{ focus?.cell_id ?? picked }}</strong
        ><button aria-label="取消定位" @click="clear"><X /></button>
      </div>
      <div v-if="inspected != null" class="coords">{{ coord(inspected) }}</div>
      <template v-if="focus && layers[4]">
        <div>{{ focus.time.slice(11) }}</div>
        <b :style="{ color: focus.current_ka > 0 ? pos : neg }"
          >{{ focus.current_ka > 0 ? '正闪' : focus.current_ka < 0 ? '负闪' : '零值' }}　{{
            focus.current_ka
          }}
          kA</b
        >
      </template>
      <div v-if="inspected != null && densityMode">相对密度　{{ measure(inspected) }}</div>
      <div v-if="inspected != null">{{ hasProb ? '原始概率' : '格内落雷' }}　{{ raw(inspected) }}</div>
    </div>
    <div v-if="tip" class="floating hover" :style="{ left: tip.x + 'px', top: tip.y + 'px' }">
      <template v-if="tip.line"
        ><strong>{{ tip.line }}</strong
        >　点击选中</template
      >
      <template v-else-if="tip.cell != null"
        ><strong>格点 {{ tip.cell }}</strong
        >　{{ raw(tip.cell) }}
        <div v-if="densityMode">
          <strong>相对密度　{{ measure(tip.cell) }}</strong>
        </div>
        <div class="coords">{{ coord(tip.cell) }}</div>
        <div v-if="tip.point">
          {{ tip.point.time.slice(11) }}<br />{{
            tip.point.current_ka > 0 ? '正闪' : tip.point.current_ka < 0 ? '负闪' : '零值'
          }}　{{ tip.point.current_ka }} kA
        </div>
      </template>
    </div>
  </section>
</template>
