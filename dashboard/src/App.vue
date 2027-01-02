<script setup lang="ts">
import { reactive, ref, computed, onMounted, onBeforeUnmount, watch } from 'vue'
import {
  Zap,
  Radio,
  CloudLightning,
  Sparkles,
  RotateCcw,
  Expand,
  Shrink,
  ChevronRight,
  ChevronLeft,
  ChevronDown,
  Grid2X2,
  Activity,
  Clock3,
  SkipBack,
  SkipForward,
  Play,
  Pause,
  X,
  History,
  Cable,
  Filter,
  CalendarDays,
  CloudOff,
  Repeat2,
  Check as CheckIcon,
  ScanLine,
  Info,
  TriangleAlert,
  Wind,
  SlidersHorizontal,
  ArrowUpRight,
  Database,
  ListOrdered,
  ChartPie,
  Waves,
  ShieldCheck,
  CirclePlus,
  CircleMinus,
  ChartSpline,
} from 'lucide-vue-next'
import MetricDetail from './MetricDetail.vue'
import GridSky from './GridSky.vue'
import { initialDisplay } from './terrain'
import review from './review.json'
import MapView from './Map.vue'
import Roll from './Roll.vue'
import Spark from './Spark.vue'
import Trend from './Trend.vue'
import Assistant from './Assistant.vue'
import { useBoard } from './useBoard'
import { clock, cn, headText, products, heads, levels, mint, pos, neg } from './data'
import type { Stroke } from './data'
const {
  revision,
  reloadVersion,
  applySelection,
  clearTrial,
  trialError,
  health,
  capabilities,
  availability,
  mode,
  offline,
  demo,
  day,
  slot,
  begin,
  until,
  line,
  polarity,
  minKa,
  maxKa,
  expanded,
  spot,
  playing,
  speed,
  repeat,
  done,
  waiting,
  meta,
  loading,
  loadError,
  notice,
  product,
  head,
  forecast,
  risk,
  pending,
  reason,
  cellStats,
  lineInfo,
  trial,
  today,
  forecastMode,
  history,
  time,
  selected,
  title,
  points,
  summaries,
  trend,
  totals,
  ranking,
  say,
  grid,
  verify,
  loadDay,
  pause,
  jump,
  selectLine,
  play,
  changeRange,
  init,
} = useBoard()
const config = reactive(initialDisplay())
const waveView = computed(
  () => config.view === 'surface' && config.smooth && config.sigma > 0 && !forecast.value,
)
const motionAvailable = computed(() => config.view === 'columns' || waveView.value)
const motionActive = computed({
  get: () => (waveView.value ? config.waves : config.view === 'columns' && config.floating),
  set: (on: boolean) => {
    if (waveView.value) config.waves = on
    else if (config.view === 'columns') config.floating = on
  },
})
function setSmoothing(enabled: boolean) {
  config.smooth = enabled
  if (enabled && !config.sigma) config.sigma = initialDisplay().sigma
}
function resetVisuals() {
  const keep = config.view
  Object.assign(config, initialDisplay(), { view: keep })
}
// Old bookmarks enter the same page. Only the local camera state controls the view.
const url = new URL(location.href)
if (url.searchParams.has('view')) {
  config.view =
    url.searchParams.get('view') === '2d'
      ? 'flat'
      : url.searchParams.get('view') === 'columns'
        ? 'columns'
        : 'surface'
  url.searchParams.delete('view')
  if (location.protocol !== 'file:') window.history.replaceState(null, '', url)
}
const metricIndex = ref<number | null>(null)
const activeCell = ref<number>()
const shouldUseRisk = computed(() => forecastMode.value && !!forecast.value && !!risk.value)
function openMetric(i: number) {
  if (loadError.value || loading.value) return
  pause()
  metricIndex.value = i
}
function closeMetric() {
  metricIndex.value = null
}
function drillFrame(n: number) {
  closeMetric()
  if (history.value) changeRange(n, n + 1)
  else jump(n)
}
function drillLine(id: string) {
  closeMetric()
  if (line.value !== id) selectLine(id)
}
function drillCell(id: number) {
  closeMetric()
  activeCell.value = undefined
  requestAnimationFrame(() => {
    activeCell.value = id
    void grid(id)
  })
}
function drillPoint(p: Stroke) {
  closeMetric()
  locatePoint(p)
}
function setTime(e: Event) {
  const n = Number((e.target as HTMLSelectElement).value)
  if (history.value) changeRange(n, Math.min(96, n + until.value - begin.value))
  else jump(n)
}
const scale = ref(1),
  full = ref(false),
  assistant = ref(false),
  about = ref(false),
  kind = ref(0),
  detail = ref(false),
  limit = ref(0.35)
const nav = [
  ['live', '实时监测', Radio],
  ['history', '历史分析', History],
  ['forecast', '风险预测', CloudLightning],
] as const
const style = computed(() => ({
  transform: 'translate(-50%,-50%) scale(' + scale.value + ')',
  '--slide': (playing.value ? Math.min(620, 560 / speed.value) : 620) + 'ms',
}))
function resize() {
  scale.value = Math.min(innerWidth / 1920, innerHeight / 1080)
  full.value = !!document.fullscreenElement
}
function esc(e: KeyboardEvent) {
  if (e.key === 'Escape') {
    if (metricIndex.value !== null) {
      closeMetric()
      return
    }
    expanded.value = false
    about.value = false
    assistant.value = false
    showLevel.value = ''
    showRanking.value = false
    detail.value = false
  }
}
function fullscreen() {
  ;(document.fullscreenElement
    ? document.exitFullscreen()
    : document.documentElement.requestFullscreen()
  ).catch(() => say('当前环境无法使用全屏'))
}
onMounted(() => {
  resize()
  window.addEventListener('resize', resize)
  document.addEventListener('fullscreenchange', resize)
  window.addEventListener('keydown', esc)
})
onBeforeUnmount(() => {
  window.removeEventListener('resize', resize)
  document.removeEventListener('fullscreenchange', resize)
  window.removeEventListener('keydown', esc)
})
const ratio = computed(() =>
  totals.value.count ? (100 * totals.value.positive) / totals.value.count : 0,
)
const intData = computed(() =>
  summaries.value.map((s) => [s.count, s.active, s.peak ?? 0, s.peakPlus ?? 0, s.peakMinus ?? 0]),
)
const cards = computed(() => {
  const t = totals.value,
    f = forecast.value,
    k = risk.value
  const base = [
    { name: '实况落雷次数', num: t.count, unit: '次', icon: Zap, c: mint },
    { name: '活跃格点', num: t.active, unit: '个', icon: Grid2X2, c: '#098898' },
    { name: '最大雷电流', num: t.peak, unit: 'kA', icon: Activity, c: '#647fad', decimal: 1 },
    { name: '正闪峰值', num: t.peakPlus, unit: 'kA', icon: CirclePlus, c: pos, decimal: 1 },
    { name: '负闪峰值', num: t.peakMinus, unit: 'kA', icon: CircleMinus, c: neg, decimal: 1 },
  ]
  if (forecastMode.value)
    return [
      {
        name: '最大格点概率',
        num: f ? Math.max(...f.prob) * 100 : null,
        unit: '%',
        icon: ScanLine,
        c: mint,
        decimal: 1,
      },
      {
        name: '预测热点格',
        num: f ? f.prob.filter((n) => n >= f.threshold).length : null,
        unit: '个',
        icon: Grid2X2,
        c: neg,
      },
      {
        name: '红橙线路',
        num: k ? k.level_distribution.red + k.level_distribution.orange : null,
        unit: '条',
        icon: TriangleAlert,
        c: pos,
      },
      {
        name: '暴露杆塔',
        num: k ? k.rank.reduce((s, r) => s + r.exposed_towers, 0) : null,
        unit: '基',
        icon: Cable,
        c: '#647fad',
      },
      base[0],
    ]
  return base
})
const sparks = computed(() => {
  const start = Math.max(0, Math.min(76, slot.value - 12))
  return cards.value.map((_, i) => intData.value.slice(start, start + 20).map((v) => v[i]))
})
const records = computed(() => points.value.slice().reverse())
const hourlyMax = computed(() => Math.max(1, ...summaries.value.map((s) => s.count)))
const positions = Array.from({ length: 96 }, (_, i) => i)
const ticks = [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96]
const palette: Record<string, string> = {
  red: '#ff716c',
  orange: '#ff974a',
  yellow: '#f3d552',
  blue: '#5aafff',
}
const displayedVerification = computed(() =>
  trialError.value ? null : trial.value ? trial.value.verification : forecast.value?.verification,
)
const riskRow = computed(() => risk.value?.rank.find((r) => r.line_id === line.value))
const rankEl = ref<HTMLDivElement>()
const topRows = computed(() =>
  history.value
    ? [...totals.value.cells]
        .sort((a, b) => b[1] - a[1])
        .map(([k, v]) => ({ id: String(k), value: v, desc: '格点 ' + k }))
    : risk.value
      ? risk.value.rank.map((r) => ({
          id: r.line_id,
          value: r.risk_score,
          desc: r.line_id,
          level: r.risk_level,
        }))
      : ranking.value.map((l) => ({ id: l.line_id, value: l.count, desc: l.line_id })),
)
const currentIndex = computed(() =>
  history.value ? Math.max(begin.value, until.value - 1) : slot.value,
)
const displayTime = computed(() => clock(slot.value) + ':00')
const cursor = ref<number | null>(null)
const evaluation = computed(() =>
  review.items.find((v) => v.product === product.value && v.head === head.value),
)
const navOffset = computed(() => nav.findIndex((n) => n[0] === mode.value))
function locatePoint(p: Stroke) {
  pause()
  spot.value = p
}
const controls = [
  { key: 'threshold', min: 0, max: 100, step: 1, name: '显示阈值', unit: '%' },
  { key: 'opacity', min: 0, max: 100, step: 1, name: '透明度', unit: '%' },
  { key: 'sigma', min: 0, max: 3, step: 0.1, name: '平滑 σ', unit: '' },
  { key: 'height', min: 10, max: 135, step: 5, name: '立体高度', unit: '%' },
] as const
const detailSign = ref(-1)
const eventRows = computed(() =>
  detailSign.value < 0
    ? records.value
    : records.value.filter((p) => (detailSign.value === 0 ? p.current_ka > 0 : p.current_ka < 0)),
)
function polarityDetails(i: number) {
  detailSign.value = i
  detail.value = true
}

const showRanking = ref(false)
const showLevel = ref('')
function openRanking() {
  pause()
  showRanking.value = true
}
function chooseFromRanking(id: string) {
  closeModal()
  pickRow(id)
}
function selectLevelLine(id: string) {
  closeModal()
  drillLine(id)
}
function openLevel(level: string) {
  pause()
  showLevel.value = level
}
const page = ref(0)
watch(detail, (v) => {
  if (v) {
    pause()
    page.value = 0
  }
})
const recordEl = ref<HTMLDivElement>()
function openAssistant() {
  assistant.value = true
}
function closeModal() {
  about.value = false
  showLevel.value = ''
  showRanking.value = false
  detail.value = false
}
function fromList(p: Stroke) {
  locatePoint(p)
  closeModal()
}
function showPoint(p: Stroke) {
  pause()
  spot.value = spot.value?.event_id === p.event_id ? undefined : p
}
function pickRow(id: string) {
  if (history.value) {
    const p = records.value.find((x) => x.cell_id === Number(id))
    if (p) showPoint(p)
  } else selectLine(id)
}
watch([points], () => {
  if (recordEl.value) recordEl.value.scrollTop = 0
})
watch(mode, () => {
  if (rankEl.value) rankEl.value.scrollTop = 0
  filtersOpen.value = false
  detail.value = false
  closeMetric()
})
watch([slot, mode, day, head, product], () => {
  activeCell.value = undefined
})
function chooseProduct(code: string) {
  product.value = code
  head.value = 0
}
const filtersOpen = ref(false)
function focusDate(e: Event) {
  const v = (e.target as HTMLInputElement).value
  if (/^2026-06-\d\d$/.test(v)) loadDay(v)
}
function resetHistory() {
  filtersOpen.value = false
  line.value = ''
  polarity.value = 'all'
  minKa.value = 0
  maxKa.value = undefined
  changeRange(47, 51)
}
function formatRate(n: number | null | undefined) {
  return n == null ? '—' : (n * 100).toFixed(1) + '%'
}
</script>
<template>
  <div id="stage" :style="style">
    <header>
      <GridSky />
      <div class="brand">
        <svg viewBox="0 0 64 64" class="logo" aria-hidden="true">
          <circle cx="32" cy="32" r="29" fill="none" stroke="#fff" stroke-width="2.4" />
          <g fill="none" stroke="#d4fff0" stroke-width="1.7" opacity=".96">
            <path
              d="M32 3C10 10 5 38 24 59M40 5C59 26 49 53 31 61M14 9C33 9 49 18 59 32M5 26C17 42 38 52 53 50"
            />
            <path d="M6 45C9 31 21 19 36 15M28 52Q49 46 58 26" />
          </g>
          <path
            d="M39 6L17 35H29L23 57L48 26H35Z"
            fill="#ffffff"
            stroke="#007b6f"
            stroke-linejoin="round"
            stroke-width="3.7"
            paint-order="stroke"
          />
        </svg>
        <div>
          <h1>配电网雷电监测与研判系统</h1>
          <small>POWER GRID LIGHTNING MONITORING</small>
        </div>
      </div>
      <nav>
        <div class="indicator" :style="{ transform: 'translateX(' + navOffset * 100 + '%)' }"></div>
        <a
          v-for="[code, label, icon] in nav"
          :key="code"
          :href="'#/' + code"
          :class="{ on: mode === code }"
          @click="assistant = false"
          ><component :is="icon" />{{ label }}</a
        >
      </nav>
      <div class="utilities">
        <button
          type="button"
          class="ai"
          :class="{ active: assistant }"
          :aria-pressed="assistant"
          @click="assistant = !assistant"
        >
          <Sparkles />智能研判
        </button>
        <button class="date" @click="about = true" title="数据来源和时间口径">
          <span>{{ day.replaceAll('-', ' / ') }}</span
          ><strong>{{ displayTime }}</strong>
        </button>
        <button class="icon" title="数据说明" aria-label="数据说明" @click="about = true">
          <Info />
        </button>
        <button class="icon" title="全屏" aria-label="全屏" @click="fullscreen">
          <Shrink v-if="full" /><Expand v-else />
        </button>
      </div>
    </header>
    <main>
      <div class="rail row" :class="{ shortRail: mode === 'live' }">
        <div class="flex summary">
          <span class="light" :class="{ warn: waiting || loadError }"></span
          ><strong>{{
            waiting
              ? (waiting === 'frame' ? '等待下一帧' : '断流 · 等待数据')
              : loadError
                ? '数据不可用'
                : loading
                  ? '正在载入'
                  : done
                    ? '回放结束'
                    : forecastMode
                      ? '预测研判'
                      : history
                        ? '历史查询'
                        : playing
                          ? '历史回放中'
                          : '历史回放'
          }}</strong>
          <span class="sep"></span><span>某地区电网</span><b>10 kV</b><span>配电网</span
          ><span class="sep"></span><span>2 km 格网</span>
          <span v-if="forecastMode && forecast" class="valid"
            >有效时段 {{ forecast.valid_start.slice(5, 16).replace('T', ' ') }} 至
            {{ forecast.valid_end.slice(5, 16).replace('T', ' ') }}</span
          >
        </div>
        <div v-if="history" class="flex filters">
          <select
            aria-label="起始时间"
            :value="begin"
            @change="changeRange(+($event.target as HTMLSelectElement).value, until)"
          >
            <option v-for="n in positions" :value="n">{{ clock(n) }}</option>
          </select>
          至<select
            aria-label="结束时间"
            :value="until"
            @change="changeRange(begin, +($event.target as HTMLSelectElement).value)"
          >
            <option v-for="n in 96" :value="n" :disabled="n <= begin">{{ clock(n) }}</option>
          </select>
          <select aria-label="线路筛选" v-model="line">
            <option value="">全部线路</option>
            <option v-for="l in meta?.lines" :value="l.line_id">{{ l.line_id }}</option>
          </select>
          <select aria-label="极性筛选" v-model="polarity">
            <option value="all">全部极性</option>
            <option value="positive">正闪</option>
            <option value="negative">负闪</option>
          </select>
          <button
            :class="{ active: filtersOpen || !!minKa || !!maxKa }"
            @click="filtersOpen = !filtersOpen"
          >
            <Filter />强度</button
          ><button @click="resetHistory" title="重置筛选"><RotateCcw /></button>
          <div v-if="filtersOpen" class="floating intensity">
            <span>电流幅值 (kA)</span><input type="number" min="0" v-model.number="minKa" />至<input
              type="number"
              placeholder="不限"
              min="0"
              v-model.number="maxKa"
            /><button @click="filtersOpen = false"><CheckIcon /></button>
          </div>
        </div>
        <div v-else-if="forecastMode" class="flex filters">
          <span>预测产品</span>
          <div class="tabs">
            <button
              v-for="(label, k) in products"
              :class="{ on: product === k }"
              @click="chooseProduct(String(k))"
            >
              {{ label }}
            </button>
          </div>
          <select aria-label="预报时段" v-model.number="head">
            <option v-for="h in heads[product]" :value="h - 1">
              {{ headText(product, h - 1) }}
            </option>
          </select>
        </div>
        <div v-else class="flex windowText">
          <Clock3 />观测窗口 <b>{{ title }}</b
          ><span class="sep"></span>{{ offline ? '离线快照' : demo ? '本地实况' : '实况数据'
          }}<span class="sep"></span>每帧 15 分钟
        </div>
      </div>
      <section class="kpis">
        <button
          type="button"
          class="metricCard panel"
          v-for="(card, i) in cards"
          :key="card.name"
          :style="{ '--tone': card.c, '--idx': i }"
          :aria-label="'查看' + card.name + '详情'"
          @click="openMetric(i)"
          :disabled="loading || !!loadError"
        >
          <ArrowUpRight class="diag" />
          <div class="k-label"><component :is="card.icon" />{{ card.name }}</div>
          <div class="k-number">
            <Roll
              :value="loading || loadError ? null : card.num"
              :decimals="card.decimal"
            /><span>{{ card.unit }}</span>
          </div>
          <Spark v-if="!forecastMode && !loading" :values="sparks[i]" :color="card.c" />
          <small class="unreleased" v-if="forecastMode && i < 4 && !forecast">{{
            pending ? '加载中' : '未发布'
          }}</small
          ><small class="cell-total" v-if="forecastMode && i === 4">
            / {{ cn(totals.active) }} 格</small
          >
        </button>
      </section>
      <div class="workspace" :class="mode">
        <aside class="stack left">
          <section class="panel curve">
            <div class="row">
              <h2><ChartSpline />态势总览</h2>
              <div class="tabs">
                <button :class="{ on: !kind }" @click="kind = 0">次数</button
                ><button :class="{ on: kind }" @click="kind = 1">强度</button>
              </div>
            </div>
            <div class="row chartNote">
              <span>{{ kind ? '峰值电流 (kA)' : '落雷次数 (次)' }}</span
              ><span v-if="kind"
                ><i :style="{ background: pos }" />正闪　<i
                  :style="{ background: neg }"
                />负闪</span
              ><span v-else>时间 → 每 15 分钟</span>
            </div>
            <Trend
              :values="trend"
              :kind="kind"
              :index="currentIndex"
              :scale="scale"
              @select="jump"
            />
          </section>
          <section class="panel polar">
            <div class="row">
              <h2><ChartPie />{{ risk || forecastMode ? '线路风险等级分布' : '落雷极性分布' }}</h2>
              <span class="minor">{{
                risk ? '共 ' + risk.rank.length + ' 条' : forecastMode ? '分级标准' : '占比'
              }}</span>
            </div>
            <div class="riskDistribution" v-if="risk">
              <button
                @click="openLevel(k)"
                v-for="(n, k) in risk.level_distribution"
                :style="{ '--tone': palette[k] }"
              >
                <i />{{ levels[k] }}色<strong>{{ n }}</strong
                >条
              </button>
            </div>
            <div v-else-if="forecastMode" class="levelKey">
              <div
                v-for="(range, k) in {
                  red: '≥ 0.50',
                  orange: '≥ 0.35',
                  yellow: '≥ 0.20',
                  blue: '< 0.20',
                }"
              >
                <i :style="{ background: palette[k] }" />{{ levels[k] }}色<b>{{ range }}</b>
              </div>
              <small>等级阈值 · 当前无线路风险分</small>
            </div>
            <div class="polar-body" v-else>
              <div
                class="ring"
                :style="{ '--pct': ratio * 3.6 + 'deg' }"
                :class="{
                  onlyPos: totals.positive && totals.positive === totals.count,
                  onlyNeg: totals.negative && totals.negative === totals.count,
                  empty: !totals.count,
                }"
              >
                <button aria-label="查看落雷总数" @click="openMetric(forecastMode ? 4 : 0)">
                  <Roll :value="totals.count" /><span>总次数</span>
                </button>
              </div>
              <div class="polar-legend">
                <div
                  v-for="(v, i) in [totals.positive, totals.negative]"
                  :style="{ '--tone': i ? neg : pos }"
                >
                  <div class="row">
                    <span><i />{{ i ? '负闪' : '正闪' }}</span
                    ><b>{{ totals.count ? ((100 * v) / totals.count).toFixed(1) : '0.0' }}%</b>
                  </div>
                  <button
                    class="polarityCount"
                    @click="polarityDetails(i)"
                    :title="i ? '负闪记录' : '正闪记录'"
                  >
                    <Roll :value="v" /><small> 次</small>
                  </button>
                </div>
              </div>
            </div>
          </section>
          <section class="panel rank">
            <div class="row">
              <h2>
                <ListOrdered />{{
                  risk ? '重点风险线路排行' : history ? '热点格点排行' : '线路落雷排行'
                }}
              </h2>
              <button class="text showRanking" @click="openRanking">
                {{ history ? '前 50 格' : '全部线路' }}<ChevronRight />
              </button>
            </div>
            <div ref="rankEl" class="rank-list" :class="{ compact: !history }">
              <button
                v-for="(l, i) in topRows.slice(0, 50)"
                :key="l.id"
                :class="{ chosen: line === l.id }"
                @click="pickRow(l.id)"
              >
                <span class="order">{{ String(i + 1).padStart(2, '0') }}</span>
                <span class="rname">{{ l.desc }}</span>
                <div class="bar">
                  <div
                    :style="{
                      width: (100 * l.value) / (topRows[0]?.value || 1) + '%',
                      background: 'level' in l ? palette[String(l.level)] : undefined,
                    }"
                  ></div>
                </div>
                <b>{{ risk ? l.value.toFixed(4) : cn(l.value) }}</b>
              </button>
              <div v-if="!topRows.length" class="emptyText">该窗口暂无落雷</div>
            </div>
            <button v-if="line && !history" class="lineSelected" @click="selectLine(line)">
              {{ line }}　{{ selected?.tower_count }} 基<span v-if="riskRow"
                >{{ levels[riskRow.risk_level] }}色 · 暴露 {{ riskRow.exposed_towers }} 基</span
              ><X />
            </button>
          </section>
        </aside>
        <MapView
          :points="points"
          :lines="meta?.lines || []"
          :selected="line"
          :forecast="forecast"
          :rank="risk?.rank || []"
          :line-info="lineInfo"
          :mode="mode"
          :expanded="expanded"
          :focus="spot"
          :frame-title="title"
          :peaks="totals.cells"
          :config="config"
          :cell-focus="activeCell"
          @clear-cell="activeCell = undefined"
          @line="selectLine"
          @cell="grid"
          @focus="locatePoint"
          @clear="spot = undefined"
          @expand="expanded = !expanded"
          @toggle-view="config.view = $event"
          @smoothing="setSmoothing"
          @floating="config.floating = $event"
        />
        <aside class="stack right">
          <section class="panel params">
            <div class="row">
              <h2><SlidersHorizontal />显示参数</h2>
              <button class="text" aria-label="显示参数" @click="resetVisuals">
                <RotateCcw />重置
              </button>
            </div>
            <div class="paramline displayModes">
              <span>{{ config.view === 'surface' ? '波浪起伏' : '格柱漂浮' }}</span>
              <label v-if="config.view === 'surface'" class="swellRange">
                <input
                  type="range"
                  aria-label="波浪幅度"
                  title="控制平滑密度格网的波浪幅度，单格次数和预测概率保持静态"
                  min="0"
                  max="100"
                  step="5"
                  :disabled="!motionActive"
                  v-model.number="config.amplitude"
                  :style="{ '--ratio': config.amplitude + '%' }"
                />
                <b>{{ config.amplitude }}%</b>
              </label>
              <label class="float-switch options" :class="{ dim: !motionAvailable }"
                ><Wind />{{
                  config.view === 'flat'
                    ? '仅限 3D'
                    : motionActive && (config.view !== 'surface' || config.amplitude > 0)
                      ? '动态'
                      : '静止'
                }}<input
                  :disabled="!motionAvailable"
                  type="checkbox"
                  role="switch"
                  :aria-label="config.view === 'surface' ? '波浪起伏' : '格柱漂浮'"
                  v-model="motionActive"
              /></label>
            </div>
            <label class="paramline select-time"
              >{{ forecastMode ? '起报时刻' : '回放时刻'
              }}<select
                aria-label="起报时刻"
                :value="slot"
                :disabled="playing || loading"
                @change="setTime"
              >
                <option v-for="i in positions" :value="i">{{ day }}　{{ clock(i) }}</option>
              </select></label
            >
            <label
              v-for="p in controls"
              :key="p.key"
              class="paramline rangeRow"
              :class="{ dim: p.key === 'height' && config.view === 'flat' }"
            >
              <span>{{
                { height: '格柱高度', sigma: '平滑 σ', threshold: '数值阈值', opacity: '不透明度' }[
                  p.key
                ]
              }}</span>
              <input
                type="range"
                :aria-label="p.name"
                :min="p.min"
                :max="p.max"
                :step="p.step"
                v-model.number="config[p.key]"
                :disabled="
                  (p.key === 'height' && config.view === 'flat') ||
                  (p.key === 'sigma' && (!config.smooth || !!forecast))
                "
                :style="{ '--ratio': ((config[p.key] - p.min) / (p.max - p.min)) * 100 + '%' }"
              />
              <b>{{ config[p.key] }}{{ p.unit }}</b>
            </label>
            <div class="options paramline toggles">
              <label
                >{{ config.view === 'columns' ? '底色平滑' : '高斯平滑'
                }}<input
                  aria-label="高斯平滑"
                  type="checkbox"
                  role="switch"
                  :checked="config.smooth && config.sigma > 0 && !forecast"
                  :disabled="!!forecast"
                  @change="setSmoothing(($event.target as HTMLInputElement).checked)"
              /></label>
              <label
                >自动播放<input
                  aria-label="自动播放"
                  type="checkbox"
                  role="switch"
                  :checked="playing"
                  :disabled="loading || !!loadError"
                  @change="play"
              /></label>
            </div>
          </section>
          <section class="panel events" v-if="!forecastMode">
            <div class="row">
              <h2><Waves />落雷明细</h2>
              <button class="text" @click="polarityDetails(-1)">查看全部<ChevronRight /></button>
            </div>
            <div class="event-head">
              <span>落雷时间</span><span>极性</span><span>电流 (kA)</span><span>格点</span>
            </div>
            <div class="list" ref="recordEl">
              <button
                class="event-row"
                v-for="p in records.slice(0, 60)"
                :key="p.event_id"
                @click="showPoint(p)"
                :class="{ chosen: spot?.event_id === p.event_id }"
              >
                <span
                  >{{ p.time.slice(11, 19) }}<em>{{ p.time.slice(19) }}</em></span
                ><b :style="{ color: p.current_ka > 0 ? pos : neg }"
                  ><Zap />{{ p.current_ka > 0 ? '正' : p.current_ka < 0 ? '负' : '零' }}</b
                >
                <span>{{ p.current_ka > 0 ? '+' : '' }}{{ p.current_ka.toFixed(1) }}</span
                ><span>{{ p.cell_id }}</span>
              </button>
              <div class="emptyText" v-if="!records.length">当前时段无落雷记录</div>
            </div>
          </section>
          <section v-else class="panel verify">
            <h2><ShieldCheck />预测校验</h2>
            <div v-if="!forecast" class="noForecast">
              <p class="missing">
                <CloudOff />{{ pending ? '正在载入预测' : reason || '暂无帧数据' }}
              </p>
              <template v-if="evaluation">
                <div class="row modelTitle">
                  <b>离线测试集表现</b><small>{{ review.version }}</small>
                </div>
                <div
                  class="scores"
                  v-for="(n, k) in {
                    POD: evaluation.pod,
                    FAR: evaluation.far,
                    CSI: evaluation.csi,
                  }"
                  :key="k"
                >
                  <span>{{ k }}</span>
                  <div class="bar"><div :style="{ width: formatRate(n) }"></div></div>
                  <b>{{ formatRate(n) }}</b>
                </div>
                <small>{{ headText(product, head) }} · 测试集 {{ review.testFrames }} 帧</small>
              </template>
            </div>
            <template v-else>
              <p>
                {{ trial ? '试算阈值' : '发布阈值' }}
                {{ formatRate(trial?.threshold ?? forecast.threshold) }}
              </p>
              <div class="metrics" v-if="displayedVerification">
                <div
                  v-for="([k, label], i) in [
                    ['tp', '命中'],
                    ['fp', '空报'],
                    ['fn', '漏报'],
                    ['pod', 'POD'],
                    ['far', 'FAR'],
                    ['csi', 'CSI'],
                  ]"
                >
                  <span>{{ label }}</span
                  ><strong>{{
                    i < 3
                      ? displayedVerification?.[k as 'tp']
                      : formatRate(displayedVerification?.[k as 'pod'])
                  }}</strong>
                </div>
              </div>
              <p v-else>
                {{
                  trialError
                    ? '试算失败 · ' + trialError
                    : (trial ? trial.reason : forecast.verification_reason) ||
                      '标签缺失，暂不可校验'
                }}
              </p>
              <div class="row" v-if="!offline">
                <input type="range" v-model.number="limit" min="0" max="1" step=".01" /><button
                  @click="verify(limit)"
                >
                  试算 {{ formatRate(limit) }}</button
                ><button @click="clearTrial" aria-label="重置试算"><RotateCcw /></button>
              </div>
              <p v-if="riskRow">
                {{ line }}　{{ levels[riskRow.risk_level] }}色　{{
                  riskRow.risk_score.toFixed(4)
                }}　暴露 {{ riskRow.exposed_towers }} 基　按原分定级
              </p>
              <p v-if="cellStats">格点概率 {{ formatRate(cellStats.prob_max) }}</p>
            </template>
          </section>
          <section class="panel source">
            <div class="row">
              <h2><Database />数据口径</h2>
              <button class="text" @click="about = true">说明<ChevronRight /></button>
            </div>
            <div class="sourceCells">
              <div><span>空间分辨率</span><b>2 km</b></div>
              <div><span>帧间隔</span><b>15 min</b></div>
              <div>
                <span>数据版本</span
                ><b class="releaseVersion" :title="meta?.version">{{ meta?.version || '—' }}</b>
              </div>
            </div>
            <div class="sourceNote">
              <i></i>虚拟时间　/　{{
                offline ? '离线快照' : demo ? '历史实况回放' : '脱敏样本'
              }}　/　65 × 71 格点
            </div>
          </section>
        </aside>
      </div>
      <footer class="panel">
        <label class="day-picker" :class="{ locked: offline }"
          ><CalendarDays /><span>{{ day }}</span
          ><ChevronDown v-if="!offline" /><input
            type="date"
            @click="($event.target as HTMLInputElement).showPicker?.()"
            aria-label="回放日期"
            :value="day"
            min="2026-06-01"
            max="2026-06-30"
            @change="focusDate"
            :disabled="offline || loading"
        /></label>
        <div class="controls">
          <button
            title="上一帧"
            aria-label="上一帧"
            @click="jump(slot - 1)"
            :disabled="playing || slot === 0"
          >
            <SkipBack />
          </button>
          <button
            class="play"
            :title="playing ? '暂停' : '播放'"
            :aria-label="playing ? '暂停' : '播放'"
            @click="play"
            :disabled="loading || !!loadError"
          >
            <Pause v-if="playing" /><Play v-else />
          </button>
          <button
            title="下一帧"
            aria-label="下一帧"
            @click="jump(slot + 1)"
            :disabled="playing || (history ? until === 96 : slot === 95)"
          >
            <SkipForward />
          </button>
        </div>
        <div
          class="timeline"
          @pointerleave="cursor = null"
          @pointermove="
            cursor = Math.min(
              95,
              Math.max(
                0,
                Math.round(
                  (95 *
                    ($event.clientX -
                      ($event.currentTarget as HTMLElement).getBoundingClientRect().left)) /
                    ($event.currentTarget as HTMLElement).getBoundingClientRect().width,
                ),
              ),
            )
          "
        >
          <span class="axis-hint">落雷次数 / 15 min</span>
          <div class="histogram">
            <i
              v-for="(s, i) in summaries"
              :class="{ elapsed: i <= slot, interval: history && i >= begin && i < until }"
              :style="{ height: Math.max(2, (32 * s.count) / hourlyMax) + 'px' }"
            />
          </div>
          <div class="track"><div :style="{ width: (slot / 95) * 100 + '%' }"></div></div>
          <div class="marker" :style="{ left: (slot / 95) * 100 + '%' }">
            <span>{{ clock(slot) }}</span>
          </div>
          <div
            class="timeTip"
            v-if="cursor != null && !playing && cursor !== slot"
            :style="{ left: (cursor / 95) * 100 + '%' }"
          >
            {{ clock(cursor) }} · {{ cn(summaries[cursor].count) }} 次
          </div>
          <span
            class="tick"
            v-for="n in ticks"
            :style="{ left: Math.min(1, n / 95) * 100 + '%' }"
            >{{ n === 96 ? '23:45' : clock(n) }}</span
          >
          <input
            type="range"
            aria-label="时间轴"
            min="0"
            max="95"
            step="1"
            :value="slot"
            :disabled="playing || loading"
            @input="jump(+($event.target as HTMLInputElement).value)"
          />
        </div>
        <div class="flex speeds">
          <select v-model.number="speed" aria-label="播放速度">
            <option v-for="n in [0.5, 1, 2, 4]" :value="n">{{ n }}×</option>
          </select>
          <button
            title="循环回放"
            aria-label="循环回放"
            :class="{ active: repeat }"
            @click="repeat = !repeat"
          >
            <Repeat2 />
          </button>
          <span>{{
            playing || done
              ? Math.round(((slot + 1) / 96) * 100) + '%'
              : String(slot + 1).padStart(2, '0') + ' / 96'
          }}</span>
        </div>
      </footer>
    </main>
    <div class="notice" v-if="notice || loading || loadError">
      {{ notice || loadError || '正在读取落雷记录…'
      }}<button v-if="loadError" @click="init(false)">重试</button>
    </div>
    <Transition name="metricReveal">
      <MetricDetail
        v-if="metricIndex !== null"
        :index="metricIndex"
        :cards="cards"
        :date="day"
        :window="title"
        :points="points"
        :slot="slot"
        :values="intData"
        :forecast-mode="forecastMode"
        :forecast="shouldUseRisk ? forecast : null"
        :risk="shouldUseRisk ? risk : null"
        @switch="metricIndex = $event"
        @close="closeMetric"
        @jump="drillFrame"
        @line="drillLine"
        @point="drillPoint"
        @cell="drillCell"
      />
    </Transition>
    <Transition name="metricReveal">
      <div
        class="shade"
        v-if="about || detail || showLevel || showRanking"
        @click.self="closeModal"
      >
        <section class="modal">
          <div class="row">
            <h2>
              {{
                showRanking
                  ? history
                    ? '热点格点排行'
                    : risk
                      ? '重点风险线路排行'
                      : '线路落雷排行'
                  : about
                    ? '数据说明'
                    : showLevel
                      ? levels[showLevel] + '色风险线路'
                      : detailSign === -1
                        ? '落雷明细'
                        : detailSign === 0
                          ? '正闪记录'
                          : '负闪记录'
              }}　{{ about ? '' : title }}
            </h2>
            <button aria-label="关闭" @click="closeModal">
              <X />
            </button>
          </div>
          <div v-if="showRanking" class="ranking-modal">
            <p>
              {{ day }}　{{
                risk ? '按线路风险分排序' : '按入格落雷次数排序'
              }}　·　点击一行在地图中定位
            </p>
            <div class="event-head">
              <span>排名</span><span>{{ history ? '格点编号' : '线路编号' }}</span
              ><span>{{ history ? '格心坐标 (km)' : risk ? '暴露杆塔' : '覆盖格数' }}</span
              ><span>{{ risk ? '风险分' : '落雷次数' }}</span>
            </div>
            <div class="list">
              <button
                class="event-row"
                v-for="(row, i) in topRows.slice(0, 50)"
                :key="row.id"
                @click="chooseFromRanking(row.id)"
              >
                <span class="order">{{ String(i + 1).padStart(2, '0') }}</span>
                <span>{{ row.id }}</span
                ><span>{{
                  history
                    ? 'X ' +
                      ((Number(row.id) % 71) * 2 + 1) +
                      '　Y ' +
                      (Math.floor(Number(row.id) / 71) * 2 + 1)
                    : risk
                      ? risk.rank[i].exposed_towers + ' 基'
                      : ranking[i].covered + ' 格'
                }}</span>
                <strong>{{ risk ? row.value.toFixed(4) : cn(row.value) + ' 次' }}</strong>
              </button>
              <p v-if="!topRows.length" class="emptyText">当前时段无落雷记录</p>
            </div>
          </div>
          <div v-else-if="about" class="info">
            <p>某地区电网 10 kV 线路脱敏样本（2026）</p>
            <p>
              虚拟时间 · {{ day }}　{{
                title
              }}　区间左闭右开。仅统计入格落雷，正负按电流符号区分，峰值为绝对幅值。左侧趋势图的横轴为虚拟时间，每点间隔
              15 分钟。纵轴可切换落雷次数与正负峰值电流。指标旁曲线显示所选帧附近 20 帧的变化。
            </p>
            <p>
              2 km 抽象格网，北向上。线路按主方向投影距离示意。X 从西向东、Y
              从南向北，坐标为格心距研究域西南角的公里数。Z
              柱高按格内实况次数的平方根或预测概率线性绘制。柱图底色可平滑，悬停显示实际值。格柱漂浮只平移柱体，不改变柱长或峰值。3D
              地形保留 2 × 2 km 的方格，平滑模式用斜面连接相邻格顶，右侧色阶表示静态读数。2D 热力与
              3D 地形可选择平滑密度或单格次数。平滑密度按邻格高斯加权，以当前窗口最高密度为
              100%，按立方根缩放，周围格子可能因平滑出现高度。单格次数使用实际落雷次数，零值格不升起。预测地形只显示原始概率。数值阈值取标尺上限的百分比，波浪起伏只在平滑密度模式下演示，颜色和数值按静态密度计算，起伏不代表雷暴移动。单格峰值始终来自原始数据，位置可能与平滑密度峰值不同。雷电脉冲循环标记窗口内代表落雷，光效与分叉路径仅作示意，不表示新增事件或真实闪道。二维视图固定北向上，三维视图可点指北针复位。风险表示线路走廊暴露程度，不能用于单塔定位或作业决策。
            </p>
            <p>
              版本 {{ meta?.version || '未连接' }}　{{
                offline ? '离线快照' : demo ? '本地 CSV' : '查询服务'
              }}。历史回放仅验证历史数据回放与显示链路。
            </p>
            <p v-if="health">查询服务 {{ health.status }}　接口 {{ health.contract_version }}</p>
            <p v-if="availability">
              可用观测 {{ availability.observation_frames.length }} 帧　已发布
              {{ today.length }} 个产品
            </p>
            <p v-if="capabilities">支持能力　{{ capabilities.supported.join('、') }}</p>
          </div>
          <div v-else-if="showLevel" class="details">
            <p>共 {{ risk?.level_distribution[showLevel as 'red'] }} 条　按未舍入线路风险分分级</p>
            <div class="list">
              <button
                class="event-row"
                v-for="r in risk?.rank.filter((r) => r.risk_level === showLevel)"
                @click="selectLevelLine(r.line_id)"
              >
                <span>{{ r.line_id }}</span
                ><span>{{ r.risk_score.toFixed(4) }}</span
                ><span>暴露 {{ r.exposed_towers }} 基</span><ArrowUpRight />
              </button>
            </div>
          </div>
          <div class="details" v-else>
            <div class="row">
              <p>{{ day }}　共 {{ cn(eventRows.length) }} 次</p>
              <div class="flex">
                <button title="上一页" :disabled="!page" @click="page--"><ChevronLeft /></button
                >{{ page + 1 }} / {{ Math.max(1, Math.ceil(eventRows.length / 50))
                }}<button
                  title="下一页"
                  :disabled="(page + 1) * 50 >= eventRows.length"
                  @click="page++"
                >
                  <ChevronRight />
                </button>
              </div>
            </div>
            <div class="event-head">
              <span>事件时间</span><span>极性</span><span>电流 (kA)</span><span>格点</span>
            </div>
            <div class="list" :key="page">
              <button
                v-for="p in eventRows.slice(page * 50, (page + 1) * 50)"
                class="event-row"
                @click="fromList(p)"
              >
                <span>{{ p.time.slice(11) }}</span
                ><span>{{ p.current_ka > 0 ? '正闪' : p.current_ka < 0 ? '负闪' : '零值' }}</span
                ><span>{{ p.current_ka }}</span
                ><span>{{ p.cell_id }}</span>
              </button>
            </div>
          </div>
        </section>
      </div>
    </Transition>
    <Assistant
      :open="assistant"
      :meta="meta"
      :offline="offline"
      :line="line"
      :time="time"
      :product="product"
      :head="head"
      :can-report="!!forecast && !pending && !history"
      :available="!loading && !loadError"
      :history="history"
      :revision="revision"
      :playing="playing"
      @locate="applySelection"
      @stale="reloadVersion"
      @close="assistant = false"
    />
  </div>
</template>
