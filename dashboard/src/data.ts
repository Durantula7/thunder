import type {
  Event as Stroke,
  Meta,
  Snapshot,
  Forecast,
  Lines,
  EventPage,
  LineDetail,
  Chat,
  Error as ApiProblem,
} from './api'

export type Selection = NonNullable<Chat['selection']> & { version: string }

export type { Stroke, Meta, Snapshot, Forecast, Lines, LineDetail }
export type Bundle = {
  date: string
  meta: Meta
  points: Stroke[]
  snapshots: Record<string, Pick<Snapshot, 'forecast' | 'lines' | 'kpi'>>
}
declare global {
  interface Window {
    THUNDER_SNAPSHOT?: Bundle
  }
}
export const pos = '#d37e26',
  neg = '#2a7396',
  mint = '#008678'
export const mapPos = '#ffb033',
  mapNeg = '#8edffd'
export const pad = (n: number) => String(n).padStart(2, '0')
export const clock = (slot: number) => pad(Math.floor(slot / 4)) + ':' + pad((slot % 4) * 15)
export const iso = (day: string, n: number) =>
  n === 96
    ? new Date(Date.parse(day + 'T00:00:00Z') + 86400000).toISOString().slice(0, 19)
    : day + 'T' + clock(n) + ':00'
export const slotOf = (t: string) =>
  Number(t.slice(11, 13)) * 4 + Math.floor(Number(t.slice(14, 16)) / 15)
export const cn = (v: number) => v.toLocaleString('en-US')
export const levels: Record<string, string> = { red: '红', orange: '橙', yellow: '黄', blue: '蓝' }
export const products: Record<string, string> = {
  near: '短临双头',
  h1x24: '逐小时',
  h3x8: '每三小时',
}
export const heads: Record<string, number> = { near: 2, h1x24: 24, h3x8: 8 }
export const headText = (p: string, h: number) =>
  p === 'near'
    ? '未来 ' + (h === 0 ? 1 : 3) + ' 小时'
    : (p === 'h1x24' ? h : h * 3) + ' – ' + (p === 'h1x24' ? h + 1 : h * 3 + 3) + ' 小时'
export function stats(points: Stroke[]) {
  const cells = new Map<number, number>()
  let positive = 0,
    negative = 0,
    peakPlus = 0,
    peakMinus = 0
  for (const { current_ka: k, cell_id: id } of points) {
    cells.set(id, (cells.get(id) || 0) + 1)
    if (k > 0) {
      positive++
      peakPlus = Math.max(peakPlus, k)
    }
    if (k < 0) {
      negative++
      peakMinus = Math.max(peakMinus, -k)
    }
  }
  return {
    count: points.length,
    cells,
    active: cells.size,
    positive,
    negative,
    peakPlus: positive ? peakPlus : null,
    peakMinus: negative ? peakMinus : null,
    peak: points.length ? Math.max(peakPlus, peakMinus) : null,
  }
}
export function query(obj: Record<string, unknown>) {
  const u = new URLSearchParams()
  Object.entries(obj).forEach(([k, v]) => {
    if (v != null) u.set(k, String(v))
  })
  return u.toString()
}
export class ApiError extends Error {
  constructor(
    public status: number,
    msg: string,
    public code?: string,
    public requestId?: string,
    public retryable?: boolean,
    public currentVersion?: string,
  ) {
    super(msg)
  }
  get versionChanged() {
    return this.status === 409 && this.code === 'VERSION_CHANGED'
  }
}
export function explain(error: unknown) {
  if (error instanceof ApiError)
    return error.message + (error.requestId ? '（请求号 ' + error.requestId + '）' : '')
  if (error instanceof DOMException && error.name === 'TimeoutError') return '请求超时，请重试'
  if (error instanceof TypeError) return '连接中断，请检查网络后重试'
  return error instanceof Error ? error.message : '请求未完成'
}
export async function api<T>(
  path: string,
  q: Record<string, unknown> = {},
  opts: RequestInit = {},
  timeout = 15000,
): Promise<T> {
  const deadline = AbortSignal.timeout(timeout)
  const res = await fetch('/api/' + path + '?' + query(q), {
    cache: 'no-store',
    ...opts,
    signal: opts.signal ? AbortSignal.any([opts.signal, deadline]) : deadline,
  })
  if (!res.ok) {
    const data: Partial<ApiProblem> = await res.json().catch(() => ({}))
    throw new ApiError(
      res.status,
      data.error || '本次请求失败',
      data.code,
      data.request_id,
      data.retryable,
      data.current_version,
    )
  }
  return res.json()
}
export async function readMeta(allowOffline = true) {
  if (location.protocol !== 'file:') {
    try {
      const m = await api<Meta>('meta', {}, {}, 4000)
      if (m.shape?.join() === '65,71' && Array.isArray(m.products) && m.version) return m
      throw new Error('数据目录不符合大屏接口约定')
    } catch (error) {
      if (!allowOffline) throw error
    }
  }
  if (!window.THUNDER_SNAPSHOT)
    await new Promise<void>((resolve, reject) => {
      const s = document.createElement('script')
      s.src = './local/snapshot.js'
      s.onload = () => resolve()
      s.onerror = () =>
        reject(
          new Error(
            '未找到实况快照。请运行 python dashboard/build_dashboard_data.py 或连接正式服务。',
          ),
        )
      document.head.append(s)
    })
  const snap = window.THUNDER_SNAPSHOT!
  return { ...snap.meta, replay_available: false, planner: 'unavailable' as const, features: [] }
}
export async function fetchDay(day: string, m: Meta, signal: AbortSignal): Promise<Bundle> {
  if (window.THUNDER_SNAPSHOT) {
    if (day !== window.THUNDER_SNAPSHOT.date) throw new Error('离线快照仅覆盖演示日')
    return window.THUNDER_SNAPSHOT
  }
  if (m.features?.includes('previewDay')) {
    const res = await fetch('/preview/day?date=' + day, { signal })
    if (!res.ok) throw new Error('本地原始数据不可用')
    return await res.json()
  }
  const points: Stroke[] = []
  let offset: number | null = 0
  while (offset !== null) {
    const page: EventPage = await api(
      'observations/events',
      { start: iso(day, 0), end: iso(day, 96), offset, limit: 500, expected_version: m.version },
      { signal },
    )
    if (page.version !== m.version) throw new ApiError(409, '数据已切版，请刷新', 'VERSION_CHANGED')
    if (page.next_offset != null && page.next_offset <= offset) throw new Error('落雷分页游标异常')
    points.push(...page.items)
    offset = page.next_offset
    if (offset === null && points.length !== page.total) throw new Error('落雷明细未收全')
  }
  return { meta: m, date: day, points, snapshots: {} }
}
