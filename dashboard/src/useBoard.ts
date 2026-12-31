import { ref, computed, shallowRef, onBeforeUnmount, onMounted, watch, nextTick } from 'vue'
import { api, clock, fetchDay, iso, explain, readMeta, slotOf, stats, ApiError } from './data'
import { createReplay } from './replay'
import type { Selection, Bundle, Stroke, Meta, Snapshot, Forecast, Lines, LineDetail } from './data'
import type { GridStats, VerificationResult, Availability, Health, Capabilities } from './api'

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
    () =>
      availability.value?.products ??
      meta.value?.products.filter((p) => p.date === day.value) ??
      [],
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
  const trend = computed(() =>
    summaries.value.map((v) => [v.count, v.peakPlus ?? 0, v.peakMinus ?? 0]),
  )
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
  const revision = ref(0)
  const trialError = ref('')
  let trialSerial = 0
  let gridSerial = 0
  watch(
    [
      mode,
      day,
      slot,
      product,
      head,
      line,
      begin,
      until,
      polarity,
      minKa,
      maxKa,
      playing,
      () => meta.value?.version,
    ],
    () => {
      revision.value++
    },
    { flush: 'sync' },
  )

  function invalidateDetail() {
    spot.value = undefined
    cellStats.value = undefined
    clearTrial()
    lineInfo.value = undefined
  }
  function clearTrial() {
    trialSerial++
    trial.value = undefined
    trialError.value = ''
  }
  function checkVersion(version: string | undefined, expected: string) {
    if (version !== expected) throw new ApiError(409, '数据已切版，请刷新', 'VERSION_CHANGED')
  }
  async function getDay(d: string, m: Meta, signal: AbortSignal) {
    const [data, available] = await Promise.all([
      fetchDay(d, m, signal),
      m.features?.includes('getAvailability')
        ? api<Availability>('availability', { date: d, expected_version: m.version }, { signal })
        : undefined,
    ])
    if (available) checkVersion(available.version, m.version)
    if (data.date !== d || (available && available.date !== d)) throw new Error('快照日期不一致')
    return { data, available }
  }
  async function getShot(
    data: Bundle,
    available: Availability | undefined,
    n: number,
    p: string,
    h: number,
    signal?: AbortSignal,
  ) {
    const date = data.date
    const fid = (Number(date.slice(8)) - 1) * 96 + n
    const entries = available?.products ?? data.meta.products.filter((entry) => entry.date === date)
    if (!entries.some((entry) => entry.product === p && entry.frame_ids.includes(fid))) return null
    let shot = data.snapshots[n + '-' + p + '-' + h]
    const expected = data.meta.version
    if (!shot && !offline.value) {
      const res = await api<Snapshot>(
        'frame',
        { time: iso(date, n), product: p, head: h, points: 0, expected_version: expected },
        { signal },
        8500,
      )
      checkVersion(res.version, expected)
      if (res.frame_id !== fid || res.product !== p || res.head !== h)
        throw new Error('服务返回的帧不一致')
      shot = res
    }
    if (!shot?.forecast || !shot.lines) return null
    for (const row of [shot.forecast, shot.lines]) {
      checkVersion(row.version, expected)
      if (
        row.frame_id !== fid ||
        row.frame_time !== iso(date, n) ||
        row.product !== p ||
        row.head !== h ||
        row.model_version !== shot.forecast.model_version
      )
        throw new Error('模型或预测时段不一致')
    }
    if (
      shot.forecast.prob.length !== 4615 ||
      shot.forecast.prob.some((v) => !Number.isFinite(v) || v < 0 || v > 1)
    )
      throw new Error('预测数据不完整')
    return shot
  }
  function showShot(shot: Bundle['snapshots'][string] | null) {
    invalidateDetail()
    forecast.value = shot?.forecast ?? null
    risk.value = shot?.lines ?? null
    reason.value = shot ? '' : '暂无该时段预测，仅展示实况'
    if (line.value) void detail(line.value)
  }
  let swapping = false
  async function refresh() {
    const q = ++request
    invalidateDetail()
    forecast.value = null
    risk.value = null
    pending.value = false
    reason.value = ''
    if (history.value || !meta.value || !bundle.value) return
    pending.value = true
    try {
      const shot = await getShot(
        bundle.value,
        availability.value,
        slot.value,
        product.value,
        head.value,
      )
      if (q === request) showShot(shot)
    } catch (error) {
      if (q !== request) return
      reason.value = explain(error)
      if (error instanceof ApiError && error.versionChanged) void reloadVersion()
      else if (mode.value === 'live') {
        pause()
        say(reason.value)
      }
    } finally {
      if (q === request) pending.value = false
    }
  }

  // Prepare both the target day and frame before changing the visible selection.
  async function applySelection(target: Selection, signal: AbortSignal) {
    const m = meta.value
    if (!m || target.version !== m.version || offline.value || signal.aborted)
      return say('回答不属于当前版本，请重新查询')
    const d = target.frame_time.slice(0, 10),
      n = slotOf(target.frame_time)
    if (
      target.frame_id !== (Number(d.slice(-2)) - 1) * 96 + n ||
      target.frame_time !== iso(d, n) ||
      (target.line_id && !m.lines.some((item) => item.line_id === target.line_id))
    )
      return say('缺少有效定位条件')
    pause()
    const rev = ++revision.value
    const unchanged = () => !signal.aborted && revision.value === rev && meta.value === m
    try {
      const { data, available } =
        d === day.value && bundle.value
          ? { data: bundle.value, available: availability.value }
          : await getDay(d, m, signal)
      if (!unchanged()) return
      const shot = await getShot(data, available, n, target.product, target.head, signal)
      if (!unchanged()) return
      if (!shot?.forecast || shot.forecast.model_version !== target.model_version)
        return say('回答对应的预测帧不可用')
      controller?.abort()
      request++
      replay.reset()
      swapping = true
      const url = new URL(location.href)
      url.searchParams.delete('live')
      url.hash = '#/forecast'
      window.history.replaceState(null, '', url)
      mode.value = 'forecast'
      expanded.value = false
      day.value = d
      availability.value = available
      bundle.value = data
      product.value = target.product
      head.value = target.head
      slot.value = n
      line.value = target.line_id ?? ''
      pending.value = loading.value = done.value = false
      loadError.value = ''
      showShot(shot)
      await nextTick()
    } catch (e) {
      if (unchanged()) handleError(e, '无法定位至本次回答')
    } finally {
      swapping = false
    }
  }
  function handleError(error: unknown, fallback: string) {
    if (error instanceof ApiError && error.versionChanged) void reloadVersion()
    else say(fallback + ' · ' + explain(error))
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
        d.head === head.value &&
        d.model_version === forecast.value?.model_version
      )
        lineInfo.value = d
    } catch (e) {
      if (q === request) handleError(e, '线路明细不可用，保留当前帧排行')
    }
  }
  function sameFrame(item: GridStats | VerificationResult) {
    const f = forecast.value
    return (
      f &&
      item.version === f.version &&
      item.frame_id === f.frame_id &&
      item.product === f.product &&
      item.head === f.head &&
      item.model_version === f.model_version
    )
  }
  async function grid(id: number) {
    if (offline.value || !forecast.value) return
    const q = request,
      serial = ++gridSerial
    try {
      const d = await api<GridStats>('forecast/grid', { ...locationKey.value, cell_id: id })
      if (q === request && serial === gridSerial && sameFrame(d)) cellStats.value = d
    } catch (e) {
      if (q === request && serial === gridSerial) handleError(e, '格点详情暂不可用')
    }
  }
  async function verify(threshold: number) {
    if (offline.value || !forecast.value) return
    clearTrial()
    const q = request,
      serial = trialSerial
    try {
      const result = await api<VerificationResult>('forecast/verification', {
        ...locationKey.value,
        threshold,
      })
      if (q !== request || serial !== trialSerial) return
      if (sameFrame(result) && result.mode === 'trial') trial.value = result
      else trialError.value = '返回时段或模式不符，请重试'
    } catch (e) {
      if (q !== request || serial !== trialSerial) return
      trialError.value = explain(e)
      if (e instanceof ApiError && e.versionChanged) void reloadVersion()
    }
  }
  async function loadDay(d: string) {
    pause()
    replay.reset()
    done.value = false
    loading.value = true
    loadError.value = ''
    bundle.value = undefined
    availability.value = undefined
    day.value = d
    request++
    forecast.value = null
    risk.value = null
    invalidateDetail()
    controller?.abort()
    const ctrl = (controller = new AbortController())
    try {
      const { data, available } = await getDay(d, meta.value!, ctrl.signal)
      if (ctrl.signal.aborted) return
      availability.value = available
      bundle.value = data
      await refresh()
    } catch (e) {
      if (!ctrl.signal.aborted) {
        if (e instanceof ApiError && e.versionChanged && !reloading) void reloadVersion()
        else loadError.value = '数据不可用 · ' + explain(e)
      }
    } finally {
      if (!ctrl.signal.aborted) loading.value = false
    }
  }

  let timer = 0
  const waiting = ref<'network' | 'frame' | ''>('')
  const replay = createReplay({
    wait: (state) => {
      waiting.value = state
    },
    finish,
    fail(message, changed) {
      pause()
      if (changed) void reloadVersion()
      else say(message)
    },
    async render(frame, signal) {
      if (!bundle.value || frame.frame_time !== iso(day.value, frame.frame_id % 96))
        throw new Error('回放时间不匹配')
      const n = frame.frame_id % 96
      const shot = await getShot(
        bundle.value,
        availability.value,
        n,
        frame.product,
        frame.head,
        signal,
      )
      if (signal.aborted) return
      request++
      pending.value = false
      swapping = true
      setSlot(n)
      showShot(shot)
      await nextTick()
      swapping = false
      await new Promise<void>((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
      )
    },
  })
  function pause() {
    replay.pause()
    clearTimeout(timer)
    playing.value = false
  }
  function finish() {
    pause()
    replay.reset()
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
    replay.reset()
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
    if (playing.value && mode.value === 'live' && !offline.value) replay.resumeWithStatus()
  }
  function online() {
    if (playing.value && waiting.value === 'network') replay.resumeWithStatus()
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
      replay.play(
        {
          date: day.value,
          product: product.value,
          head: head.value,
          speed: speed.value,
          loop: repeat.value ? 1 : 0,
          expected_version: meta.value.version,
        },
        slot.value,
      )
    } else frameTimer()
  }
  function routeChanged() {
    pause()
    replay.reset()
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
    if (!loading.value && !swapping) void refresh()
  })
  watch([polarity, minKa, maxKa, line], () => (spot.value = undefined))
  let reloading = false
  async function reloadVersion() {
    if (reloading || offline.value) return
    reloading = true
    pause()
    replay.reset()
    controller?.abort()
    request++
    notice.value = ''
    try {
      await init(false)
      say('数据已切版，已停止回放。请确认新时段后再查询')
    } finally {
      reloading = false
    }
  }
  async function init(first = true) {
    try {
      loading.value = true
      loadError.value = ''
      health.value = undefined
      capabilities.value = undefined
      const m = await readMeta(!meta.value || offline.value)
      meta.value = m
      if (line.value && !m.lines.some((l) => l.line_id === line.value)) line.value = ''
      offline.value = !!window.THUNDER_SNAPSHOT
      demo.value = !!m.features?.includes('previewDay')
      if (!offline.value) {
        if (m.features?.includes('getHealth'))
          void api<Health>('health')
            .then((h) => {
              if (h.version === meta.value?.version) health.value = h
            })
            .catch(() => {})
        if (m.features?.includes('getCapabilities'))
          void api<Capabilities>('capabilities', { expected_version: m.version })
            .then((c) => {
              if (c.version === meta.value?.version) capabilities.value = c
            })
            .catch(() => {})
      }
      const q = new URLSearchParams(location.search)
      const autoplay = first && q.get('live') === '1'
      if (autoplay) {
        mode.value = 'live'
        repeat.value = q.get('loop') === '1'
        speed.value = [0.5, 1, 2, 4].includes(Number(q.get('speed'))) ? Number(q.get('speed')) : 1
        slot.value = Math.floor(Math.min(95, Math.max(0, Number(q.get('start')) || 0)))
      }
      await loadDay(window.THUNDER_SNAPSHOT?.date || day.value)
      if (autoplay && bundle.value && !reloading) play()
    } catch (e) {
      loadError.value = explain(e)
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
    revision,
    applySelection,
    reloadVersion,
    trialError,
    clearTrial,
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
