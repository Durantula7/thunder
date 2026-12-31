import { ref, computed, shallowRef, onBeforeUnmount, onMounted, watch } from 'vue'
import { api, clock, fetchDay, iso, query, readMeta, slotOf, stats, ApiError } from './data'
import type { Bundle, Stroke, Meta, Snapshot, Forecast, Lines, LineDetail } from './data'
import type {
  GridStats,
  VerificationResult,
  ReplayFrame,
  Availability,
  Health,
  Capabilities,
} from './api'

export function useBoard() {
  const route = () =>
    location.hash === '#/forecast' ? 'forecast' : location.hash === '#/history' ? 'history' : 'live'
  const mode = ref(route()),
    offline = ref(false),
    demo = ref(false)
  const day = ref('2026-06-15'),
    slot = ref(new URLSearchParams(location.search).get('live') === '1' ? 0 : 51)
  const begin = ref(47),
    until = ref(51),
    line = ref(''),
    polarity = ref('all'),
    minKa = ref(0),
    maxKa = ref<number | undefined>()
  const expanded = ref(false),
    spot = shallowRef<Stroke>(),
    playing = ref(false),
    speed = ref(1),
    repeat = ref(false),
    done = ref(false)
  const bundle = shallowRef<Bundle>(),
    meta = shallowRef<Meta>(),
    loading = ref(true),
    loadError = ref(''),
    notice = ref('')
  const product = ref('near'),
    head = ref(1),
    forecast = shallowRef<Forecast | null>(null),
    risk = shallowRef<Lines | null>(null),
    pending = ref(false),
    reason = ref('')
  const cellStats = shallowRef<GridStats>(),
    lineInfo = shallowRef<LineDetail>(),
    trial = shallowRef<VerificationResult>()
  const availability = shallowRef<Availability>(),
    health = shallowRef<Health>(),
    capabilities = shallowRef<Capabilities>()
  const today = computed(
    () => availability.value?.products ?? meta.value?.products.filter((p) => p.date === day.value) ?? [],
  )
  const forecastMode = computed(() => mode.value === 'forecast')
  const history = computed(() => mode.value === 'history')
  const time = computed(() => iso(day.value, slot.value))
  const selected = computed(() => meta.value?.lines.find((l) => l.line_id === line.value))
  const locationKey = computed(() => ({
    time: time.value,
    product: product.value,
    head: head.value,
    expected_version: meta.value?.version,
  }))
  const title = computed(
    () =>
      clock(history.value ? begin.value : slot.value) +
      ' – ' +
      clock(history.value ? until.value : slot.value + 1),
  )
  const all = computed(() => bundle.value?.points ?? [])
  const dayFiltered = computed(() => {
    if (!history.value) return all.value
    const ids = selected.value ? new Set(selected.value.towers.map((t) => t.cell_id)) : null
    return all.value.filter((p) => {
      const k = p.current_ka
      return (
        (!ids || ids.has(p.cell_id)) &&
        Math.abs(k) >= (minKa.value || 0) &&
        (maxKa.value == null || String(maxKa.value) === '' || Math.abs(k) <= maxKa.value) &&
        (polarity.value === 'all' || (polarity.value === 'positive' ? k > 0 : k < 0))
      )
    })
  })
  const buckets = computed(() => {
    const a: Stroke[][] = Array.from({ length: 96 }, () => [])
    dayFiltered.value.forEach((p) => a[slotOf(p.time)].push(p))
    return a
  })
  const points = computed(() =>
    history.value
      ? buckets.value.slice(begin.value, until.value).flat()
      : (buckets.value[slot.value] ?? []),
  )
  const summaries = computed(() => buckets.value.map(stats))
  const trend = computed(() => summaries.value.map((v) => [v.count, v.peakPlus ?? 0, v.peakMinus ?? 0]))
  const totals = computed(() => stats(points.value))
  const ranking = computed(() =>
    (meta.value?.lines ?? [])
      .map((l) => {
        const ids = new Set(l.towers.map((t) => t.cell_id))
        let count = 0
        ids.forEach((k) => (count += totals.value.cells.get(k) || 0))
        return { ...l, count, covered: ids.size }
      })
      .sort((a, b) => b.count - a.count || a.line_id.localeCompare(b.line_id)),
  )
  let controller: AbortController | undefined,
    request = 0,
    toastId = 0
  function say(msg: string) {
    notice.value = msg
    clearTimeout(toastId)
    toastId = window.setTimeout(() => (notice.value = ''), 3900)
  }
  async function refresh() {
    const q = ++request
    const params = locationKey.value
    spot.value = undefined
    cellStats.value = undefined
    trial.value = undefined
    lineInfo.value = undefined
    forecast.value = null
    risk.value = null
    pending.value = false
    reason.value = ''
    if (history.value || !meta.value || !bundle.value) return
    const fid = (Number(day.value.slice(8)) - 1) * 96 + slot.value
    if (!today.value.some((p) => p.product === product.value && p.frame_ids.includes(fid))) {
      reason.value = '暂无该时段预测，仅展示实况'
      return
    }
    pending.value = true
    try {
      let shot = bundle.value.snapshots[slot.value + '-' + product.value + '-' + head.value]
      if (!shot && !offline.value) {
        const res = await api<Snapshot>(
          'frame',
          { ...params, points: 0 },
          { signal: AbortSignal.timeout(8500) },
        )
        if (
          res.version !== params.expected_version ||
          res.frame_id !== fid ||
          res.product !== params.product ||
          res.head !== params.head
        )
          throw new Error('服务返回的帧或版本不一致')
        shot = res
      }
      if (q !== request) return
      if (!shot?.forecast || !shot.lines) throw new Error('尚无对应产品，当前仅展示实况')
      for (const r of [shot.forecast, shot.lines]) {
        if (
          r.frame_id !== fid ||
          r.product !== params.product ||
          r.head !== params.head ||
          r.version !== params.expected_version ||
          r.model_version !== shot.forecast.model_version
        )
          throw new Error('模型或数据版本不一致')
      }
      if (
        shot.forecast.prob.length !== 4615 ||
        shot.forecast.prob.some((v) => !Number.isFinite(v) || v < 0 || v > 1)
      )
        throw new Error('预测数据不完整')
      forecast.value = shot.forecast
      risk.value = shot.lines
      if (line.value) void detail(line.value)
    } catch (err) {
      if (q === request) {
        const stale = err instanceof ApiError && err.status === 409
        reason.value = stale ? '数据已切版，请刷新页面' : (err as Error).message
        if (stale || mode.value === 'live') {
          pause()
          say(reason.value)
        }
      }
    } finally {
      if (q === request) pending.value = false
    }
  }
  async function detail(id: string) {
    const q = request
    if (!forecast.value || !id || offline.value) return
    try {
      const d = await api<LineDetail>('lines/' + encodeURIComponent(id), locationKey.value)
      if (
        q === request &&
        line.value === id &&
        d.version === meta.value?.version &&
        d.frame_id === forecast.value?.frame_id &&
        d.product === product.value &&
        d.head === head.value
      )
        lineInfo.value = d
    } catch {
      if (q === request) say('线路明细不可用，保留当前帧排行')
    }
  }
  async function grid(id: number) {
    if (offline.value || !forecast.value) return
    const q = request
    try {
      const d = await api<GridStats>('forecast/grid', { ...locationKey.value, cell_id: id })
      if (q === request && d.version === meta.value?.version) cellStats.value = d
    } catch {
      say('格点详情暂不可用')
    }
  }
  async function verify(threshold: number) {
    if (offline.value || !forecast.value) return
    const q = request
    try {
      const d = await api<VerificationResult>('forecast/verification', {
        ...locationKey.value,
        threshold,
      })
      if (q === request && d.version === meta.value?.version) trial.value = d
    } catch {
      say('阈值试算不可用')
    }
  }
  async function loadDay(d: string) {
    pause()
    done.value = false
    loading.value = true
    loadError.value = ''
    bundle.value = undefined
    day.value = d
    request++
    forecast.value = null
    risk.value = null
    spot.value = undefined
    lineInfo.value = undefined
    controller?.abort()
    const ctrl = (controller = new AbortController())
    try {
      availability.value = undefined
      const m = meta.value!
      const [data, available] = await Promise.all([
        fetchDay(d, m, ctrl.signal),
        m.features?.includes('getAvailability')
          ? api<Availability>(
              'availability',
              { date: d, expected_version: m.version },
              { signal: ctrl.signal },
            )
          : undefined,
      ])
      if (ctrl.signal.aborted) return
      if (available?.version && available.version !== m.version) throw new Error('数据已切版，请刷新')
      availability.value = available
      if (data.date !== d) throw new Error('快照日期不一致')
      bundle.value = data
      await refresh()
    } catch (e) {
      if (!ctrl.signal.aborted) loadError.value = '数据不可用 · ' + (e as Error).message
    } finally {
      if (!ctrl.signal.aborted) loading.value = false
    }
  }
  let timer = 0,
    stream: EventSource | null = null,
    retry = 0,
    cursor = 0,
    start = 0,
    monitor = 0,
    epoch = 0
  const waiting = ref(false)
  function closeSource() {
    stream?.close()
    stream = null
    clearTimeout(timer)
    clearTimeout(monitor)
    epoch++
  }
  function pause() {
    closeSource()
    playing.value = false
    waiting.value = false
    retry = 0
  }
  function finish() {
    pause()
    done.value = true
    say('回放已结束')
  }
  function setSlot(n: number) {
    spot.value = undefined
    const i = Math.min(95, Math.max(0, n))
    if (history.value) {
      const width = until.value - begin.value
      begin.value = Math.min(96 - width, i)
      until.value = begin.value + width
      slot.value = begin.value
    } else slot.value = i
    done.value = false
  }
  function jump(n: number) {
    pause()
    setSlot(n)
  }
  function selectLine(id: string) {
    line.value = id === line.value ? '' : id
    lineInfo.value = undefined
    spot.value = undefined
    void detail(line.value)
  }
  function frameTimer() {
    if (!playing.value) return
    timer = window.setTimeout(() => {
      if (pending.value) {
        frameTimer()
        return
      }
      const last = history.value ? until.value === 96 : slot.value === 95
      if (last && !repeat.value) {
        finish()
        return
      }
      setSlot(last ? 0 : slot.value + 1)
      frameTimer()
    }, 800 / speed.value)
  }
  function lostNetwork() {
    if (playing.value && mode.value === 'live' && !offline.value && meta.value?.replay_available) {
      closeSource()
      waiting.value = true
    }
  }
  function online() {
    if (playing.value && waiting.value) connect()
  }
  function connect() {
    closeSource()
    if (!navigator.onLine) {
      lostNetwork()
      return
    }
    const id = epoch
    const src = (stream = new EventSource(
      '/api/replay?' +
        query({
          date: day.value,
          start,
          after_id: cursor,
          speed: speed.value,
          loop: repeat.value ? 1 : 0,
          product: product.value,
          head: head.value,
          expected_version: meta.value?.version,
        }),
    ))
    function error() {
      if (epoch !== id) return
      closeSource()
      waiting.value = true
      timer = window.setTimeout(connect, Math.min(12000, 1800 * 2 ** retry++))
    }
    function watchdog() {
      clearTimeout(monitor)
      monitor = window.setTimeout(error, 30000)
    }
    watchdog()
    src.onerror = error
    src.addEventListener('heartbeat', watchdog)
    src.addEventListener('stream_error', (e) => {
      if (id !== epoch) return
      const err = JSON.parse((e as MessageEvent).data)
      if (err.retryable) error()
      else {
        pause()
        say(err.error)
      }
    })
    src.addEventListener('frame', (e) => {
      if (epoch !== id) return
      const m = e as MessageEvent
      const f: ReplayFrame = JSON.parse(m.data)
      watchdog()
      if (f.version && f.version !== meta.value?.version) {
        pause()
        say('数据已切版，请刷新')
        return
      }
      if (Number(m.lastEventId) <= cursor) return
      if (Number(m.lastEventId) !== cursor + 1 || f.frame_time.slice(0, 10) !== day.value) {
        error()
        return
      }
      if (pending.value) {
        closeSource()
        const resume = () => {
          if (playing.value) {
            if (pending.value) timer = window.setTimeout(resume, 100)
            else connect()
          }
        }
        timer = window.setTimeout(resume, 100)
        return
      }
      cursor = Number(m.lastEventId)
      waiting.value = false
      retry = 0
      setSlot(f.frame_id % 96)
    })
    src.addEventListener('end', () => {
      if (epoch === id) finish()
    })
  }
  function play() {
    if (playing.value) {
      pause()
      return
    }
    if (!bundle.value) return
    if (mode.value === 'live' && !offline.value && !meta.value?.replay_available) {
      say('服务暂未开启历史回放')
      return
    }
    if (done.value) setSlot(0)
    playing.value = true
    done.value = false
    if (mode.value === 'live' && !offline.value && meta.value?.replay_available) {
      cursor = 0
      start = slot.value
      connect()
    } else frameTimer()
  }
  function routeChanged() {
    pause()
    mode.value = route()
    expanded.value = false
    line.value = ''
    spot.value = undefined
    slot.value = history.value ? begin.value : 51
    done.value = false
  }
  function changeRange(a: number, b: number) {
    pause()
    begin.value = Math.min(95, Math.max(0, a))
    until.value = Math.min(96, Math.max(b, begin.value + 1))
    slot.value = begin.value
    spot.value = undefined
  }
  watch([speed, repeat], () => {
    if (playing.value) {
      pause()
      play()
    }
  })
  watch([mode, slot, product, head], () => {
    if (!loading.value) void refresh()
  })
  watch([polarity, minKa, maxKa, line], () => (spot.value = undefined))
  async function init() {
    try {
      loading.value = true
      loadError.value = ''
      const m = await readMeta()
      meta.value = m
      offline.value = !!window.THUNDER_SNAPSHOT
      demo.value = !!m.features?.includes('previewDay')
      if (!offline.value) {
        if (m.features?.includes('getHealth'))
          void api<Health>('health')
            .then((h) => (health.value = h))
            .catch(() => {})
        if (m.features?.includes('getCapabilities'))
          void api<Capabilities>('capabilities')
            .then((c) => (capabilities.value = c))
            .catch(() => {})
      }
      const q = new URLSearchParams(location.search)
      if (q.get('live') === '1') {
        mode.value = 'live'
        repeat.value = q.get('loop') === '1'
        speed.value = [0.5, 1, 2, 4].includes(Number(q.get('speed'))) ? Number(q.get('speed')) : 1
        slot.value = Math.floor(Math.min(95, Math.max(0, Number(q.get('start')) || 0)))
      }
      await loadDay(window.THUNDER_SNAPSHOT?.date || day.value)
      if (q.get('live') === '1' && bundle.value) play()
    } catch (e) {
      loadError.value = (e as Error).message
      loading.value = false
    }
  }
  onMounted(() => {
    window.addEventListener('hashchange', routeChanged)
    window.addEventListener('offline', lostNetwork)
    window.addEventListener('online', online)
    void init()
  })
  onBeforeUnmount(() => {
    window.removeEventListener('hashchange', routeChanged)
    window.removeEventListener('offline', lostNetwork)
    window.removeEventListener('online', online)
    controller?.abort()
    pause()
    clearTimeout(toastId)
  })
  return {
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
  }
}
