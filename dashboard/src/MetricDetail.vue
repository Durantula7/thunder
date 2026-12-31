<script setup lang="ts">
import { computed, ref, onMounted, onBeforeUnmount, watch } from 'vue'
import { ChevronLeft, ChevronRight, ArrowUpRight, X, LocateFixed } from 'lucide-vue-next'
import Roll from './Roll.vue'
import type { Stroke, Forecast, Lines } from './data'
import { clock, cn, levels } from './data'
const props = defineProps<{
  index: number
  cards: { name: string; num: number | null; decimal?: number; unit: string; c: string }[]
  points: Stroke[]
  window: string
  date: string
  slot: number
  values: number[][]
  forecastMode: boolean
  forecast?: Forecast | null
  risk?: Lines | null
}>()
const emit = defineEmits<{
  close: []
  switch: [id: number]
  jump: [slot: number]
  point: [p: Stroke]
  line: [id: string]
  cell: [id: number]
}>()
const metric = computed(() => props.cards[props.index])
const gridMetric = computed(() => !!props.forecast && props.index < 2)
const lineMetric = computed(() => !!props.forecast && [2, 3].includes(props.index))
const obsIndex = computed(() => (props.forecastMode ? 0 : props.index))
const unavailable = computed(() => props.forecastMode && !props.forecast && props.index !== 4)
const hover = ref<number | null>(null)
const direction = ref(1)
const scroller = ref<HTMLElement>()
const selected = computed(() => hover.value ?? props.slot)
const values = computed(() => props.values.map((v) => v[obsIndex.value]))
const peak = computed(() => Math.max(2, 2 * Math.ceil(Math.max(...values.value) / 2)))
const description = computed(() => {
  if (unavailable.value)
    return [
      '全域 4,615 个格点中的最大落雷概率。',
      '概率达到该产品发布阈值的格点数量。',
      '风险分达到 0.35 的线路总数。',
      '所在格概率达到 0.35 的杆塔总数。',
    ][props.index]
  if (gridMetric.value) return '当前预报时段内各格点的未平滑概率，按概率从高到低排列。'
  if (lineMetric.value) return '按线路统计。暴露杆塔表示所在格概率达到 0.35，不代表单塔落雷定位。'
  return [
    '所选窗口内落在研究网格的实际记录数。',
    '所选窗口内出现落雷的格点数量，每个格点仅计算一次。',
    '所有入格记录中最大的绝对雷电流。',
    '正闪记录中的最大电流幅值。',
    '负闪记录中的最大电流幅值。',
  ][obsIndex.value]
})
type Row = { name: string; value: string; sub: string; go: () => void }
const rows = computed<Row[]>(() => {
  if (unavailable.value) return []
  if (gridMetric.value) {
    return props
      .forecast!.prob.map((n, i) => ({ n, i }))
      .filter(({ n }) => !props.index || n >= props.forecast!.threshold)
      .sort((a, b) => b.n - a.n)
      .map(({ n, i }) => ({
        name: '格点 ' + i,
        value: (n * 100).toFixed(2) + '%',
        sub: '行 ' + Math.floor(i / 71) + '   列 ' + (i % 71),
        go: () => emit('cell', i),
      }))
  }
  if (lineMetric.value) {
    return props
      .risk!.rank.filter((r) => props.index === 3 || ['red', 'orange'].includes(r.risk_level))
      .map((r) => ({
        name: r.line_id,
        sub: levels[r.risk_level] + '色 · 线路分 ' + r.risk_score.toFixed(4),
        value: r.exposed_towers + ' 基暴露',
        go: () => emit('line', r.line_id),
      }))
  }
  const k = obsIndex.value
  if (k === 1) {
    const cells = new Map<number, { point: Stroke; n: number }>()
    for (const p of props.points) {
      const old = cells.get(p.cell_id)
      if (old) old.n++
      else cells.set(p.cell_id, { point: p, n: 1 })
    }
    return [...cells.values()]
      .sort((a, b) => b.n - a.n)
      .map(({ point, n }) => ({
        name: '格点 ' + point.cell_id,
        sub: '行 ' + Math.floor(point.cell_id / 71) + '   列 ' + (point.cell_id % 71),
        value: cn(n) + ' 次',
        go: () => emit('point', point),
      }))
  }
  const hits = props.points.filter((p) =>
    k === 3 ? p.current_ka > 0 : k === 4 ? p.current_ka < 0 : true,
  )
  if (!k) hits.reverse()
  else hits.sort((x, y) => Math.abs(y.current_ka) - Math.abs(x.current_ka))
  return hits.map((p) => ({
    name: p.time.slice(11),
    sub:
      '格点 ' + p.cell_id + '  ·  ' + (p.current_ka > 0 ? '正闪' : p.current_ka < 0 ? '负闪' : '零值'),
    value: (p.current_ka > 0 ? '+' : '') + p.current_ka.toFixed(1) + ' kA',
    go: () => emit('point', p),
  }))
})
const size = ref(48)
function loadMore() {
  const e = scroller.value
  if (e && e.scrollHeight - e.scrollTop - e.clientHeight < 150) size.value += 48
}
function change(delta: number) {
  direction.value = delta
  emit('switch', (props.index + delta + props.cards.length) % props.cards.length)
}
function key(e: KeyboardEvent) {
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault()
    change(e.key === 'ArrowRight' ? 1 : -1)
  }
}
let x0 = 0
let lastSlide = 0
function trackpad(e: WheelEvent) {
  if (Math.abs(e.deltaX) < Math.max(12, Math.abs(e.deltaY) * 1.4)) return
  e.preventDefault()
  if (performance.now() - lastSlide > 470) change(e.deltaX > 0 ? 1 : -1)
  lastSlide = performance.now()
}
function swipe(x: number) {
  if (Math.abs(x - x0) > 70) change(x < x0 ? 1 : -1)
}
watch(
  () => props.index,
  () => {
    size.value = 48
    hover.value = null
  },
)
onMounted(() => window.addEventListener('keydown', key))
onBeforeUnmount(() => window.removeEventListener('keydown', key))
</script>
<template>
  <div class="shade drillShade" @click.self="emit('close')">
    <section
      class="drill"
      role="dialog"
      aria-modal="true"
      @wheel="trackpad"
      :aria-label="metric.name + '详情'"
      :style="{ '--tone': metric.c }"
      @touchstart="x0 = $event.touches[0].pageX"
      @touchend="swipe($event.changedTouches[0].pageX)"
    >
      <div class="row">
        <h2>指标详情</h2>
        <div class="flex">
          <small>左右切换</small><button title="上一指标" @click="change(-1)"><ChevronLeft /></button
          ><b>{{ index + 1 }} / {{ cards.length }}</b
          ><button title="下一指标" @click="change(1)"><ChevronRight /></button>
          <button aria-label="关闭指标详情" @click="emit('close')"><X /></button>
        </div>
      </div>
      <Transition :name="direction > 0 ? 'nextMetric' : 'prevMetric'" mode="out-in">
        <div :key="index">
          <div class="metricTop">
            <div>
              <h3>{{ metric.name }}</h3>
              <div class="metricValue">
                <Roll :value="metric.num" :decimals="metric.decimal" /><small>{{ metric.unit }}</small>
              </div>
            </div>
            <div>
              <strong>{{
                (gridMetric || lineMetric) && forecast
                  ? forecast.valid_start.slice(0, 16).replace('T', ' ') +
                    ' 至 ' +
                    forecast.valid_end.slice(5, 16).replace('T', ' ')
                  : date + '　' + window
              }}</strong>
              <p>{{ description }}</p>
            </div>
          </div>
          <div class="emptyText" v-if="unavailable">
            当前时段未发布对应预测。切换产品或起报时间后重试。
          </div>
          <template v-else>
            <template v-if="!lineMetric && !gridMetric">
              <div class="row metricSubtitle">
                <span
                  >全天走势　<small
                    >横轴 时间 (15 min)　纵轴 {{ metric.name }} ({{ metric.unit }})</small
                  ></span
                ><strong>{{ clock(selected) }}　{{ cn(values[selected]) }} {{ metric.unit }}</strong>
              </div>
              <div class="metricChart" @mouseleave="hover = null">
                <span class="valueTick" v-for="f in [0, 0.5, 1]" :style="{ bottom: f * 100 + '%' }">{{
                  cn(Math.round(peak * f * 100) / 100)
                }}</span>
                <button
                  v-for="(n, i) in values"
                  :key="i"
                  :class="{ at: selected === i }"
                  @mouseenter="hover = i"
                  @click="emit('jump', i)"
                  :aria-label="'查看 ' + clock(i)"
                >
                  <i :style="{ height: (n ? Math.max(1, (100 * n) / peak) : 0) + '%' }"></i>
                </button>
              </div>
              <div class="row metricTicks">
                <span v-for="t in ['00:00', '04:00', '08:00', '12:00', '16:00', '20:00', '23:45']">{{
                  t
                }}</span>
              </div>
            </template>
            <div class="row metricSubtitle">
              <span
                >{{
                  lineMetric ? '关联线路' : gridMetric || obsIndex === 1 ? '格点分布' : '落雷记录'
                }}　<small>{{ cn(rows.length) }} 条</small></span
              ><small><LocateFixed /> 点击明细在地图中定位</small>
            </div>
            <div class="metricScroll" ref="scroller" @scroll="loadMore">
              <button v-for="(r, i) in rows.slice(0, size)" :key="i" @click="r.go">
                <span>{{ r.name }}</span
                ><span>{{ r.sub }}</span
                ><strong>{{ r.value }}</strong
                ><ArrowUpRight />
              </button>
              <p v-if="!rows.length">当前窗口没有符合条件的记录</p>
            </div>
          </template>
        </div>
      </Transition>
    </section>
  </div>
</template>
