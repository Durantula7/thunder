import { computed, ref, nextTick, onBeforeUnmount, watch } from 'vue'
import type {
  Chat,
  ChatInput,
  Meta,
  Report,
  ReportPage,
  ReportRef,
  History,
  Turn,
  ReportRequest,
  Error as ApiProblem,
} from './api'
import { api, ApiError, explain, headText, products, query, type Selection } from './data'

export type SuggestionChip = {
  label: string
  message: string
  attach_context?: boolean
}

export type MemoryItem = {
  memory_id: string
  kind: 'watchlist' | 'preference' | 'domain_note'
  topic_key: string
  content: string
  line_ids: string[]
  importance: number
  updated_at: string
}

export type EpisodeItem = {
  episode_id: string
  session_id: string
  turn_start: number
  turn_end: number
  data_version: string
  time_anchor: string | null
  line_ids: string[]
  summary_text: string
  created_at: string
}

export type MemoryCenter = {
  version: string
  request_id: string
  items: MemoryItem[]
  episodes: EpisodeItem[]
}

export type DeletedMemory = {
  version?: string
  request_id?: string
  memory_id: string
  deleted: boolean
}

export type SessionSummary = {
  session_id: string
  title: string
  preview_text: string
  turn_count: number
  report_count: number
  latest_report_id?: string | null
  pinned: boolean
  context_version: string
  created_at: string
  updated_at: string
}

export type SessionPage = {
  version: string
  request_id: string
  items: SessionSummary[]
  total: number
  next_offset: number | null
}

export type SessionUpdate = {
  title?: string | null
  pinned?: boolean | null
}

export type DeletedSession = {
  version?: string
  request_id?: string
  session_id: string
  deleted: boolean
}

export type ThreadNodeEvent = {
  id?: string
  node_type:
    | 'memory_plan'
    | 'plan_ready'
    | 'dataset_using'
    | 'specialist_step'
    | 'tool_step'
    | 'peer_fork'
    | 'audit_pass'
    | 'audit_verified'
    | string
  agent?: string
  target?: string
  title?: string
  rationale?: string
  summary?: string
  query_summary?: string
  tool?: string
  sources?: string[]
  memories_used?: string[]
  elapsed_ms?: number
  deduplicated?: boolean
  ok?: boolean
}

export type ReportChunkEvent = {
  section?: string
  index?: number
  total?: number
  delta: string
  meta?: Partial<Report> & { top_n?: number }
}

export type StreamingReportState = {
  markdown: string
  section: string
  index: number
  total: number
  meta: Partial<Report> & { top_n?: number }
}

export type BoardHint = {
  time?: string
  product?: 'near' | 'h1x24' | 'h3x8'
  head?: number
  line_id?: string
}

export type ExtendedChat = Chat & {
  suggestions?: SuggestionChip[] | null
  agents_invoked?: string[] | null
  memories_used?: string[] | null
}

export type ExtendedChatInput = ChatInput & {
  board_hint?: BoardHint | null
}

export type LiveAgentStatus = {
  agent: string
  phase: string
  target?: string
  rationale?: string
  message?: string
}

export type LiveToolStep = {
  iteration: number
  agent: string
  tool: string
  query_summary: string
  ok: boolean
  summary: string
  elapsed_ms: number
  sources: string[]
  error?: string | null
  deduplicated?: boolean
}

type HydratedTurn = Turn & {
  trace_steps?: LiveToolStep[] | null
}

export interface AssistantProps {
  open: boolean
  meta?: Meta
  offline: boolean
  line: string
  time: string
  product: string
  head: number
  canReport: boolean
  available: boolean
  revision: number
  playing: boolean
  history: boolean
}

type FrozenRequest = {
  session: string
  id: string
  version: string
  revision: number
  path: 'chat' | 'reports'
  stream?: boolean
  body: string
  playing: boolean
}

export type AssistantTurn = {
  question: string
  createdAt?: string
  request?: FrozenRequest
  answer?: ExtendedChat
  streamingText?: string
  traceSteps?: LiveToolStep[]
  threadNodes?: ThreadNodeEvent[]
  thinkingCollapsed?: boolean
  report?: Report
  reportMeta?: Partial<Report> & { top_n?: number }
  error?: string
  retry?: boolean
}

const sessionKey = 'thunder.assistant.session'

function uid() {
  return (
    crypto.randomUUID?.() ??
    Array.from(crypto.getRandomValues(new Uint8Array(16)), (x) =>
      x.toString(16).padStart(2, '0'),
    ).join('')
  )
}

function previousSession() {
  try {
    return sessionStorage.getItem(sessionKey)
  } catch {
    return null
  }
}

function deriveLocalTitle(turns: AssistantTurn[], fallbackTime: string): string {
  const first = turns[0]
  if (!first) return '当前新研判'
  const raw = first.question.replace(/\s+/g, ' ').trim()
  if (raw.startsWith('按当前页面生成全域预警报告') || raw.startsWith('按本次回答生成全域预警报告')) {
    const t = first.report?.frame_time ?? fallbackTime
    return '预警报告 ' + t.replace('T', ' ').slice(5, 16)
  }
  const clause = raw.split(/[？?。！!\n]/)[0]?.trim() || raw
  return clause.length > 22 ? clause.slice(0, 22) + '…' : clause
}

export function describe(time: string, p: string, h: number, line?: string | null) {
  if (!time) return line || '全域'
  return [
    time.replace('T', ' ').slice(0, 16),
    products[p] ?? p,
    headText(p, h),
    line || '全域',
  ].join(' · ')
}

export function parseSseBlock(block: string): { event: string; data: string } | null {
  const lines = block.split('\n')
  let event = 'message'
  const dataLines: string[] = []
  for (const raw of lines) {
    if (!raw || raw.startsWith(':')) continue
    if (raw.startsWith('event:')) {
      event = raw.slice(6).trim() || 'message'
    } else if (raw.startsWith('data:')) {
      const rest = raw.slice(5)
      dataLines.push(rest.startsWith(' ') ? rest.slice(1) : rest)
    }
  }
  if (!dataLines.length) return null
  return { event, data: dataLines.join('\n') }
}

export function useAssistant(
  props: AssistantProps,
  locate: (target: Selection, signal: AbortSignal) => void,
  stale: () => void,
) {
  const previous = previousSession()
  const sid = ref(previous || uid())
  const turns = ref<AssistantTurn[]>([])
  const pending = ref(false),
    input = ref(''),
    context = ref(false),
    topN = ref(5)
  const list = ref<HTMLElement>()
  const reports = ref<ReportPage>()
  const memories = ref<MemoryCenter>()
  const memoryOpen = ref(false)
  const memoryBusy = ref(false)
  const memoryDeleting = ref('')
  const liveStatus = ref<LiveAgentStatus | null>(null)
  const liveTimeline = ref<LiveAgentStatus[]>([])
  const liveSteps = ref<LiveToolStep[]>([])
  const liveThreadNodes = ref<ThreadNodeEvent[]>([])
  const notice = ref('')
  const sessionUsed = ref(!!previous)

  // Left-column Session History Rail state
  const sidebarCollapsed = ref(false)
  const sessions = ref<SessionSummary[]>([])
  const sessionSearch = ref('')
  const sessionsLoading = ref(false)
  const sessionActionBusy = ref('')
  const localOverrides = ref<Record<string, { title?: string; pinned?: boolean; deleted?: boolean }>>({})

  // Right-column Dispatch Report Previewer state (CRITICAL: default collapsed!)
  const reportPaneOpen = ref(false)
  const reportViewMode = ref<'dossier' | 'source'>('dossier')
  const activeReport = ref<Report | null>(null)
  const streamingReport = ref<StreamingReportState | null>(null)
  const sessionReports = ref<ReportRef[]>([])

  let controller = new AbortController()
  let sessionListController = new AbortController()
  let searchDebounceTimer: ReturnType<typeof setTimeout> | undefined

  const online = computed(() => !!props.meta && !props.offline)
  const has = (feature: string): boolean =>
    Boolean(
      online.value && (!props.meta?.contract_version || props.meta.features?.includes(feature)),
    )
  const hasExplicit = (feature: string): boolean =>
    Boolean(online.value && props.meta?.features?.includes(feature))

  const enabled = computed(() => has('chat') && props.meta!.planner !== 'unavailable')
  const canStream = computed(() => props.meta?.planner === 'llm' && hasExplicit('chatStream'))
  const canStreamReport = computed(
    () => props.meta?.planner === 'llm' && hasExplicit('createReportStream'),
  )
  const canCreate = computed(() => has('createReport') && props.available)
  const canList = computed(() => hasExplicit('listReports'))
  const canRead = computed(() => hasExplicit('listMessages'))
  const canMemories = computed(() => hasExplicit('listMemories'))
  const canSessions = computed(() => hasExplicit('listSessions'))
  const canUpdateSession = computed(() => hasExplicit('updateSession'))
  const canDeleteSession = computed(() => hasExplicit('deleteSession'))
  const canShare = computed(() => props.available && (!props.history || !!props.line))
  const pageTitle = computed(() => describe(props.time, props.product, props.head, props.line))
  const current = computed(() => props.meta?.version)

  const displayedSessions = computed<SessionSummary[]>(() => {
    const q = sessionSearch.value.trim().toLowerCase()
    const map = new Map<string, SessionSummary>()

    for (const item of sessions.value) {
      const ov = localOverrides.value[item.session_id]
      if (ov?.deleted) continue
      map.set(item.session_id, {
        ...item,
        title: ov?.title ?? item.title,
        pinned: ov?.pinned ?? item.pinned,
      })
    }

    // Ensure current active session appears smoothly if it has turns/activity locally
    const curOv = localOverrides.value[sid.value]
    if (!curOv?.deleted && (turns.value.length > 0 || sessionUsed.value) && !map.has(sid.value)) {
      const repCount =
        sessionReports.value.length ||
        turns.value.filter((t) => Boolean(t.report || t.answer?.report_id)).length
      const lastTurn = turns.value[turns.value.length - 1]
      const nowIso = props.time || '2026-06-15T12:45:00'
      map.set(sid.value, {
        session_id: sid.value,
        title: curOv?.title ?? deriveLocalTitle(turns.value, props.time),
        preview_text: lastTurn?.question.slice(0, 60) ?? '当前活动研判会话',
        turn_count: turns.value.filter((t) => Boolean(t.answer || t.streamingText || t.request?.path === 'chat')).length,
        report_count: repCount,
        latest_report_id: activeReport.value?.report_id ?? lastTurn?.answer?.report_id ?? null,
        pinned: curOv?.pinned ?? false,
        context_version: current.value ?? '',
        created_at: nowIso,
        updated_at: nowIso,
      })
    }

    let items = Array.from(map.values())
    if (q) {
      items = items.filter(
        (s) =>
          s.title.toLowerCase().includes(q) ||
          s.preview_text.toLowerCase().includes(q) ||
          s.session_id.toLowerCase().includes(q),
      )
    }
    return items.sort((a, b) => {
      if (a.pinned !== b.pinned) return a.pinned ? -1 : 1
      return b.updated_at.localeCompare(a.updated_at)
    })
  })

  const hasAnyReport = computed(
    () =>
      Boolean(streamingReport.value || activeReport.value) ||
      sessionReports.value.length > 0 ||
      turns.value.some((t) => Boolean(t.report || t.answer?.report_id)),
  )

  watch([current, () => props.history], ([v], [old]) => {
    context.value = false
    if (old && v !== old) notice.value = '数据已更新，请确认新版本和时段后再查询。旧报告仍可查看。'
  })
  watch(canShare, (v) => {
    if (!v) context.value = false
  })
  watch(sessionSearch, (q) => {
    if (!canSessions.value) return
    clearTimeout(searchDebounceTimer)
    searchDebounceTimer = setTimeout(() => {
      void loadSessions(q)
    }, 180)
  })
  onBeforeUnmount(() => {
    clearTimeout(searchDebounceTimer)
    controller.abort()
    sessionListController.abort()
  })

  function scroll() {
    nextTick(() => {
      if (list.value) list.value.scrollTop = list.value.scrollHeight
    })
  }
  function scrollToTop() {
    nextTick(() => {
      if (list.value) list.value.scrollTop = 0
    })
  }
  watch(
    () => props.open,
    (show) => {
      if (show) {
        scroll()
        if (canSessions.value) void loadSessions()
      }
    },
  )
  watch(canSessions, (ok) => {
    if (ok && props.open) void loadSessions()
  })

  function clearLiveState() {
    liveStatus.value = null
    liveTimeline.value = []
    liveSteps.value = []
    liveThreadNodes.value = []
  }

  function upsertSessionReportRef(report: Report) {
    if (!report.report_id) return
    const entry: ReportRef = {
      version: report.version,
      report_id: report.report_id,
      created_at: report.created_at ?? report.frame_time,
      frame_time: report.frame_time,
      frame_id: report.frame_id,
      product: report.product,
      head: report.head,
      model_version: report.model_version,
    }
    const existingIdx = sessionReports.value.findIndex((r) => r.report_id === entry.report_id)
    if (existingIdx >= 0) {
      const copy = [...sessionReports.value]
      copy[existingIdx] = entry
      sessionReports.value = copy
    } else {
      sessionReports.value = [entry, ...sessionReports.value]
    }
  }

  function showReportInPane(report: Report) {
    activeReport.value = report
    streamingReport.value = null
    upsertSessionReportRef(report)
    reportPaneOpen.value = true
  }

  function closeReportPane() {
    reportPaneOpen.value = false
  }

  function toggleReportPane() {
    if (reportPaneOpen.value) {
      reportPaneOpen.value = false
      return
    }
    if (activeReport.value || streamingReport.value) {
      reportPaneOpen.value = true
      return
    }
    const turnWithReport = [...turns.value]
      .reverse()
      .find((t) => Boolean(t.report || t.answer?.report_id))
    if (turnWithReport?.report) {
      showReportInPane(turnWithReport.report)
    } else if (turnWithReport?.answer?.report_id) {
      void openReport(
        turnWithReport.answer.report_id,
        turnWithReport.answer.version,
        turnWithReport,
      )
    } else if (sessionReports.value.length) {
      const first = sessionReports.value[0]
      void openReport(first.report_id, first.version)
    }
  }

  function reset() {
    controller.abort()
    controller = new AbortController()
    sid.value = uid()
    try {
      sessionStorage.removeItem(sessionKey)
    } catch {}
    sessionUsed.value = false
    turns.value = []
    reports.value = undefined
    memories.value = undefined
    memoryOpen.value = false
    memoryBusy.value = false
    memoryDeleting.value = ''
    activeReport.value = null
    streamingReport.value = null
    sessionReports.value = []
    reportPaneOpen.value = false
    reportViewMode.value = 'dossier'
    clearLiveState()
    pending.value = context.value = false
    input.value = notice.value = ''
    topN.value = 5
  }

  function locateAnswer(chat: Chat) {
    if (chat.selection && chat.version === current.value)
      locate({ ...chat.selection, version: chat.version }, controller.signal)
  }

  function read<T>(path: string, q: Record<string, unknown> = {}, customSid = sid.value) {
    return api<T>(path, q, { headers: { 'X-Session-Id': customSid }, signal: controller.signal })
  }

  async function loadSessions(q = sessionSearch.value) {
    if (!canSessions.value) return
    sessionListController.abort()
    sessionListController = new AbortController()
    const { signal } = sessionListController
    sessionsLoading.value = true
    try {
      const params: Record<string, unknown> = { offset: 0, limit: 50 }
      if (q.trim()) params.q = q.trim()
      const page = await api<SessionPage>('sessions', params, {
        headers: { 'X-Session-Id': sid.value },
        signal,
      })
      if (!signal.aborted && Array.isArray(page.items)) {
        sessions.value = page.items
      }
    } catch {
      // Non-fatal background directory refresh; keep existing list or local fallback.
    } finally {
      if (!signal.aborted) sessionsLoading.value = false
    }
  }

  async function selectSession(targetSid: string, openPreview = false) {
    if (!targetSid || pending.value) return
    if (targetSid === sid.value && turns.value.length > 0) {
      if (openPreview) toggleReportPane()
      return
    }
    controller.abort()
    controller = new AbortController()
    const { signal } = controller

    sid.value = targetSid
    try {
      sessionStorage.setItem(sessionKey, targetSid)
    } catch {}
    sessionUsed.value = true
    turns.value = []
    reports.value = undefined
    memoryOpen.value = false
    notice.value = ''
    activeReport.value = null
    streamingReport.value = null
    sessionReports.value = []
    reportPaneOpen.value = false
    clearLiveState()

    const summary = displayedSessions.value.find((s) => s.session_id === targetSid)

    if (!canRead.value && !canList.value) return
    pending.value = true
    try {
      const hydrated: AssistantTurn[] = []
      if (canRead.value) {
        let next: number | null = 0
        while (next != null) {
          const page: History = await read<History>(
            'sessions/' + encodeURIComponent(targetSid) + '/messages',
            {
              offset: next,
              limit: 100,
            },
            targetSid,
          )
          if (signal.aborted) return
          if (
            page.session_id !== targetSid ||
            (page.next_offset != null && page.next_offset <= next)
          )
            throw new Error('历史记录不一致')
          for (const rawRow of page.items as HydratedTurn[]) {
            hydrated.push({
              question: rawRow.message,
              createdAt: rawRow.created_at,
              answer: rawRow.response as ExtendedChat,
              traceSteps: Array.isArray(rawRow.trace_steps) ? rawRow.trace_steps : undefined,
            })
          }
          next = page.next_offset
        }
      }

      if (canList.value && !signal.aborted) {
        try {
          const repPage = await read<ReportPage>('reports', { offset: 0, limit: 20 }, targetSid)
          if (!signal.aborted) sessionReports.value = repPage.items
        } catch {
          // Optional report directory prefetch
        }
      }

      if (signal.aborted) return
      turns.value = hydrated

      // Hydrate latest report if the session created or referenced one
      const latestReportId =
        summary?.latest_report_id ||
        [...hydrated].reverse().find((t) => t.answer?.report_id)?.answer?.report_id ||
        sessionReports.value[0]?.report_id

      if (latestReportId && has('getReport')) {
        try {
          const rep = await read<Report>(
            'reports/' + encodeURIComponent(latestReportId),
            {},
            targetSid,
          )
          if (!signal.aborted && rep && rep.markdown) {
            upsertSessionReportRef(rep)
            activeReport.value = rep
            const matchingTurn = [...turns.value]
              .reverse()
              .find((t) => t.answer?.report_id === rep.report_id)
            if (matchingTurn) {
              matchingTurn.report = rep
            } else if (!turns.value.length) {
              turns.value.push({
                question:
                  '生成全域预警报告 · ' + describe(rep.frame_time, rep.product, rep.head),
                report: rep,
              })
            }
            if (openPreview || !hydrated.length) {
              reportPaneOpen.value = true
            }
          }
        } catch {
          // Keep chat history intact even if an older report cannot be prefetched
        }
      }

      scrollToTop()
    } catch (e) {
      if (!signal.aborted) notice.value = explain(e)
    } finally {
      if (!signal.aborted) pending.value = false
    }
  }

  async function renameSession(targetSid: string, rawTitle: string) {
    const title = rawTitle.trim()
    if (!targetSid || !title || sessionActionBusy.value) return
    const onServer = sessions.value.some((s) => s.session_id === targetSid)
    if (!canUpdateSession.value || !onServer) {
      localOverrides.value = {
        ...localOverrides.value,
        [targetSid]: { ...localOverrides.value[targetSid], title },
      }
      return
    }
    sessionActionBusy.value = targetSid
    notice.value = ''
    try {
      const updated = await api<SessionSummary>(
        'sessions/' + encodeURIComponent(targetSid),
        {},
        {
          method: 'PATCH',
          headers: {
            'X-Session-Id': sid.value,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({ title } satisfies SessionUpdate),
        },
      )
      sessions.value = sessions.value.map((s) => (s.session_id === targetSid ? updated : s))
    } catch (e) {
      notice.value = explain(e)
    } finally {
      sessionActionBusy.value = ''
    }
  }

  async function togglePinSession(targetSid: string) {
    if (!targetSid || sessionActionBusy.value) return
    const cur = displayedSessions.value.find((s) => s.session_id === targetSid)
    if (!cur) return
    const pinned = !cur.pinned
    const onServer = sessions.value.some((s) => s.session_id === targetSid)
    if (!canUpdateSession.value || !onServer) {
      localOverrides.value = {
        ...localOverrides.value,
        [targetSid]: { ...localOverrides.value[targetSid], pinned },
      }
      return
    }
    sessionActionBusy.value = targetSid
    notice.value = ''
    try {
      const updated = await api<SessionSummary>(
        'sessions/' + encodeURIComponent(targetSid),
        {},
        {
          method: 'PATCH',
          headers: {
            'X-Session-Id': sid.value,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({ pinned } satisfies SessionUpdate),
        },
      )
      sessions.value = sessions.value.map((s) => (s.session_id === targetSid ? updated : s))
    } catch (e) {
      notice.value = explain(e)
    } finally {
      sessionActionBusy.value = ''
    }
  }

  async function deleteSession(targetSid: string) {
    if (!targetSid || sessionActionBusy.value) return
    const onServer = sessions.value.some((s) => s.session_id === targetSid)
    if (!canDeleteSession.value || !onServer) {
      localOverrides.value = {
        ...localOverrides.value,
        [targetSid]: { ...localOverrides.value[targetSid], deleted: true },
      }
      if (targetSid === sid.value) reset()
      return
    }
    sessionActionBusy.value = targetSid
    notice.value = ''
    try {
      const res = await api<DeletedSession>(
        'sessions/' + encodeURIComponent(targetSid),
        {},
        {
          method: 'DELETE',
          headers: { 'X-Session-Id': sid.value },
        },
      )
      if (res.deleted !== false) {
        sessions.value = sessions.value.filter((s) => s.session_id !== targetSid)
        if (targetSid === sid.value) reset()
      }
    } catch (e) {
      notice.value = explain(e)
    } finally {
      sessionActionBusy.value = ''
    }
  }

  async function openMemories() {
    if (pending.value || memoryBusy.value || !canMemories.value) return
    reports.value = undefined
    memoryOpen.value = true
    notice.value = ''
    memoryBusy.value = true
    const { signal } = controller
    try {
      const data = await read<MemoryCenter>('memories')
      if (!signal.aborted) memories.value = data
    } catch (e) {
      if (!signal.aborted) notice.value = explain(e)
    } finally {
      if (!signal.aborted) memoryBusy.value = false
    }
  }

  function closeMemories() {
    memoryOpen.value = false
  }

  async function removeMemory(memoryId: string) {
    if (!memoryId || memoryDeleting.value) return
    notice.value = ''
    memoryDeleting.value = memoryId
    const { signal } = controller
    try {
      const res = await api<DeletedMemory>(
        'memories/' + encodeURIComponent(memoryId),
        {},
        {
          method: 'DELETE',
          headers: { 'X-Session-Id': sid.value },
          signal,
        },
      )
      if (!signal.aborted && memories.value && res.deleted !== false) {
        memories.value = {
          ...memories.value,
          items: memories.value.items.filter((m) => m.memory_id !== memoryId),
        }
      }
    } catch (e) {
      if (!signal.aborted) notice.value = explain(e)
    } finally {
      if (!signal.aborted) memoryDeleting.value = ''
    }
  }

  async function fetchReport(id: string, version?: string) {
    const data = await read<Report>('reports/' + encodeURIComponent(id))
    if ((version && data.version !== version) || (data.report_id && data.report_id !== id))
      throw new Error('报告与所选版本不一致')
    return data
  }

  async function historyPage(kind: 'reports' | 'messages', offset = 0) {
    if (pending.value) return
    const { signal } = controller
    memoryOpen.value = false
    notice.value = ''
    pending.value = true
    try {
      if (kind === 'reports') {
        const page = await read<ReportPage>('reports', { offset, limit: 5 })
        if (!signal.aborted) {
          reports.value = page
          if (offset === 0) sessionReports.value = page.items
        }
      } else {
        const history: AssistantTurn[] = []
        let next: number | null = 0
        while (next != null) {
          const page: History = await read<History>(
            'sessions/' + encodeURIComponent(sid.value) + '/messages',
            { offset: next, limit: 100 },
          )
          if (signal.aborted) return
          if (
            page.session_id !== sid.value ||
            (page.next_offset != null && page.next_offset <= next)
          )
            throw new Error('历史记录不一致')
          history.push(
            ...(page.items as HydratedTurn[]).map((row) => ({
              question: row.message,
              createdAt: row.created_at,
              answer: row.response as ExtendedChat,
              traceSteps: Array.isArray(row.trace_steps) ? row.trace_steps : undefined,
            })),
          )
          next = page.next_offset
        }
        if (!history.length) notice.value = '本会话暂无历史问答。'
        turns.value = history
        scroll()
      }
    } catch (e) {
      if (!signal.aborted) notice.value = explain(e)
    } finally {
      if (!signal.aborted) pending.value = false
    }
  }

  async function openReport(id: string, version?: string, turn?: AssistantTurn) {
    if (pending.value) return
    const existing =
      turn?.report?.report_id === id
        ? turn.report
        : activeReport.value?.report_id === id
          ? activeReport.value
          : turns.value.find((t) => t.report?.report_id === id)?.report
    if (existing && (!version || existing.version === version)) {
      if (turn) turn.report = existing
      reports.value = undefined
      showReportInPane(existing)
      return
    }

    const { signal } = controller
    pending.value = true
    memoryOpen.value = false
    notice.value = ''
    try {
      const report = await fetchReport(id, version)
      if (signal.aborted) return
      if (turn) {
        turn.report = report
      } else {
        const refTurn = [...turns.value]
          .reverse()
          .find((t) => t.answer?.report_id === id || t.report?.report_id === id)
        if (refTurn) {
          refTurn.report = report
        } else {
          turns.value.push({ question: '查看历史报告', report })
        }
      }
      reports.value = undefined
      showReportInPane(report)
      scroll()
    } catch (e) {
      if (!signal.aborted) notice.value = explain(e)
    } finally {
      if (!signal.aborted) pending.value = false
    }
  }

  async function finalizeChatAnswer(
    turn: AssistantTurn,
    req: FrozenRequest,
    data: ExtendedChat,
    signal: AbortSignal,
  ) {
    if (data.version && data.version !== req.version) throw new Error('返回版本与原请求不一致')
    if (data.session_id && data.session_id !== req.session) throw new Error('会话已变化')
    if (liveSteps.value.length && !turn.traceSteps?.length) {
      turn.traceSteps = [...liveSteps.value]
    }
    if (liveThreadNodes.value.length && !turn.threadNodes?.length) {
      turn.threadNodes = [...liveThreadNodes.value]
    }
    turn.answer = data
    turn.streamingText = undefined
    if (
      data.selection &&
      (!data.status || data.status === 'answered') &&
      props.open &&
      props.available &&
      !props.playing &&
      !req.playing &&
      props.revision === req.revision
    )
      locateAnswer(data)
    if (data.report_id && !signal.aborted) {
      const rep = await fetchReport(data.report_id, data.version)
      if (!signal.aborted) {
        turn.report = rep
        showReportInPane(rep)
      }
    } else if (!data.report_id) {
      streamingReport.value = null
    }
    if (canSessions.value && !signal.aborted) {
      void loadSessions()
    }
  }

  function recordLiveStatus(raw: Record<string, unknown>) {
    const listField = Array.isArray(raw.specialists)
      ? raw.specialists.map(String).join(',')
      : undefined
    const rawAgent = String(raw.agent ?? raw.specialist ?? raw.role ?? listField ?? 'orchestrator')
    const hasArrow = rawAgent.includes('->')
    const [fromAgent, arrowTarget] = hasArrow ? rawAgent.split('->', 2) : [rawAgent, undefined]
    const target =
      typeof raw.target === 'string'
        ? raw.target
        : typeof raw.target_specialist === 'string'
          ? raw.target_specialist
          : typeof raw.peer === 'string'
            ? raw.peer
            : arrowTarget
    const phase = String(
      raw.phase ?? raw.stage ?? (hasArrow || target ? 'peer_consultation' : 'running'),
    )
    const rationale =
      typeof raw.rationale === 'string' && raw.rationale.trim()
        ? raw.rationale.trim()
        : typeof raw.reason === 'string' && raw.reason.trim()
          ? raw.reason.trim()
          : typeof raw.goal === 'string' && raw.goal.trim()
            ? raw.goal.trim()
            : undefined
    const message =
      typeof raw.message === 'string' && raw.message.trim()
        ? raw.message.trim()
        : typeof raw.detail === 'string' && raw.detail.trim()
          ? raw.detail.trim()
          : undefined

    const entry: LiveAgentStatus = {
      agent: hasArrow && phase === 'peer_consultation' ? fromAgent : rawAgent,
      phase,
      target,
      rationale,
      message,
    }
    liveStatus.value = entry
    const prev = liveTimeline.value[liveTimeline.value.length - 1]
    if (
      !prev ||
      prev.agent !== entry.agent ||
      prev.phase !== entry.phase ||
      prev.target !== entry.target ||
      prev.rationale !== entry.rationale
    ) {
      liveTimeline.value = [...liveTimeline.value.slice(-11), entry]
    }
  }

  function recordLiveStep(raw: Record<string, unknown>) {
    const src = (raw.step && typeof raw.step === 'object' ? raw.step : raw) as Record<
      string,
      unknown
    >
    const step: LiveToolStep = {
      iteration: Number(src.iteration ?? liveSteps.value.length + 1),
      agent: String(src.agent ?? 'orchestrator'),
      tool: String(src.tool ?? ''),
      query_summary: String(src.query_summary ?? ''),
      ok: src.ok !== false,
      summary: String(src.summary ?? ''),
      elapsed_ms: Number(src.elapsed_ms ?? 0),
      sources: Array.isArray(src.sources) ? src.sources.map(String) : [],
      error: typeof src.error === 'string' ? src.error : null,
      deduplicated: Boolean(src.deduplicated),
    }
    liveSteps.value = [...liveSteps.value, step]
  }

  function recordLiveThreadNode(raw: Record<string, unknown>) {
    const nodeType = String(raw.node_type ?? raw.type ?? 'specialist_step')
    const rawSources = [
      ...(Array.isArray(raw.sources) ? raw.sources.map(String) : []),
      ...(Array.isArray(raw.all_sources) ? raw.all_sources.map(String) : []),
      ...(Array.isArray(raw.datasets) ? raw.datasets.map(String) : []),
    ]
    const sources = rawSources.length ? Array.from(new Set(rawSources)) : undefined
    const memoriesUsed = Array.isArray(raw.memories_used)
      ? raw.memories_used.map(String)
      : Array.isArray(raw.memories)
        ? raw.memories
            .map((m) =>
              m && typeof m === 'object' && 'memory_id' in m
                ? String((m as { memory_id: unknown }).memory_id)
                : '',
            )
            .filter(Boolean)
        : undefined
    const caller = typeof raw.caller === 'string' ? raw.caller : undefined
    const target = typeof raw.target === 'string' ? raw.target : undefined
    const agent =
      caller && target
        ? `${caller}->${target}`
        : typeof raw.agent === 'string'
          ? raw.agent
          : caller
    const node: ThreadNodeEvent = {
      id: typeof raw.id === 'string' ? raw.id : `${nodeType}-${liveThreadNodes.value.length + 1}`,
      node_type: nodeType,
      agent,
      target,
      title: typeof raw.title === 'string' ? raw.title : undefined,
      rationale:
        typeof raw.rationale === 'string'
          ? raw.rationale
          : typeof raw.reason === 'string'
            ? raw.reason
            : undefined,
      summary:
        typeof raw.summary === 'string'
          ? raw.summary
          : typeof raw.detail === 'string'
            ? raw.detail
            : undefined,
      query_summary:
        typeof raw.query_summary === 'string'
          ? raw.query_summary
          : typeof raw.question === 'string'
            ? raw.question
            : undefined,
      tool: typeof raw.tool === 'string' ? raw.tool : undefined,
      sources,
      memories_used: memoriesUsed,
      elapsed_ms: typeof raw.elapsed_ms === 'number' ? raw.elapsed_ms : undefined,
      deduplicated: Boolean(raw.deduplicated),
      ok: raw.ok !== false,
    }
    liveThreadNodes.value = [...liveThreadNodes.value, node]

    if (node.rationale || nodeType === 'peer_fork' || nodeType === 'memory_plan') {
      recordLiveStatus({
        agent: caller ?? node.agent ?? 'orchestrator',
        target: node.target,
        phase: nodeType === 'peer_fork' || raw.is_peer ? 'peer_consultation' : 'dispatch',
        rationale: node.rationale,
        message: node.summary ?? node.title,
      })
    }
  }

  function applyReportStreamChunk(turn: AssistantTurn, raw: Record<string, unknown>, isMetaOnly = false) {
    const incomingMeta =
      raw.meta && typeof raw.meta === 'object'
        ? (raw.meta as Partial<Report> & { top_n?: number })
        : isMetaOnly
          ? (raw as Partial<Report> & { top_n?: number })
          : undefined

    const cur = streamingReport.value ?? {
      markdown: '',
      section: '概况',
      index: 1,
      total: 5,
      meta: turn.reportMeta ?? { version: current.value },
    }

    if (incomingMeta) {
      cur.meta = { ...cur.meta, ...incomingMeta }
      turn.reportMeta = cur.meta
    }

    if (!isMetaOnly) {
      const delta =
        typeof raw.delta === 'string'
          ? raw.delta
          : typeof raw.chunk === 'string'
            ? raw.chunk
            : typeof raw.markdown === 'string'
              ? raw.markdown
              : ''
      if (typeof raw.section === 'string' && raw.section) cur.section = raw.section
      if (typeof raw.index === 'number') cur.index = raw.index
      if (typeof raw.total === 'number') cur.total = raw.total
      if (delta) cur.markdown += delta
    }

    streamingReport.value = { ...cur }
    reportPaneOpen.value = true
  }

  async function executeChatStream(
    turn: AssistantTurn,
    req: FrozenRequest,
    signal: AbortSignal,
  ) {
    liveStatus.value = {
      agent: 'orchestrator',
      phase: 'orchestrating',
      message: '正在装载持久化记忆并编排多智能体任务…',
    }
    liveTimeline.value = []
    liveSteps.value = []
    liveThreadNodes.value = []
    turn.streamingText = ''

    const deadline = AbortSignal.timeout(90000)
    const res = await fetch('/api/chat/stream?' + query({ expected_version: req.version }), {
      method: 'POST',
      cache: 'no-store',
      headers: {
        'X-Session-Id': req.session,
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
        'Idempotency-Key': req.id,
      },
      body: req.body,
      signal: AbortSignal.any([signal, deadline]),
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

    const contentType = res.headers.get('content-type') || ''
    if (contentType.includes('application/json')) {
      const chat = (await res.json()) as ExtendedChat
      if (!signal.aborted) await finalizeChatAnswer(turn, req, chat, signal)
      return
    }

    if (!res.body) throw new Error('流式响应不可读')
    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let finalChat: ExtendedChat | undefined

    const handleFrame = (frameText: string) => {
      const parsed = parseSseBlock(frameText)
      if (!parsed) return
      const payload = JSON.parse(parsed.data)
      if (parsed.event === 'agent_status') {
        if (payload && typeof payload === 'object') recordLiveStatus(payload)
        scroll()
      } else if (parsed.event === 'tool_step') {
        if (payload && typeof payload === 'object') recordLiveStep(payload)
        scroll()
      } else if (parsed.event === 'thread_node') {
        if (payload && typeof payload === 'object') recordLiveThreadNode(payload)
        scroll()
      } else if (parsed.event === 'report_open' || parsed.event === 'report_meta') {
        if (payload && typeof payload === 'object') applyReportStreamChunk(turn, payload, true)
      } else if (parsed.event === 'report_chunk') {
        if (payload && typeof payload === 'object') applyReportStreamChunk(turn, payload, false)
      } else if (parsed.event === 'answer_chunk') {
        const delta =
          typeof payload === 'string'
            ? payload
            : String(payload?.delta ?? payload?.chunk ?? payload?.text ?? payload?.content ?? '')
        if (delta) {
          turn.streamingText = (turn.streamingText ?? '') + delta
          scroll()
        }
      } else if (parsed.event === 'done') {
        finalChat = (payload?.chat ?? payload?.response ?? payload) as ExtendedChat
      } else if (parsed.event === 'error' || parsed.event === 'stream_error') {
        const status =
          typeof payload?.status === 'number'
            ? payload.status
            : payload?.code === 'VERSION_CHANGED'
              ? 409
              : 503
        throw new ApiError(
          status,
          payload?.error || '流式研判中断',
          payload?.code,
          payload?.request_id,
          payload?.retryable ?? true,
          payload?.current_version,
        )
      }
    }

    try {
      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n?/g, '\n')
        let boundary = buffer.indexOf('\n\n')
        while (boundary !== -1) {
          const block = buffer.slice(0, boundary)
          buffer = buffer.slice(boundary + 2)
          if (block.trim()) handleFrame(block)
          boundary = buffer.indexOf('\n\n')
        }
      }
      buffer += decoder.decode().replace(/\r\n?/g, '\n')
      if (buffer.trim()) {
        for (const rest of buffer.split('\n\n')) {
          if (rest.trim()) handleFrame(rest)
        }
      }
    } finally {
      reader.releaseLock()
    }

    if (signal.aborted) return
    if (!finalChat) throw new Error('流式连接提前中断，请重试')
    await finalizeChatAnswer(turn, req, finalChat, signal)
  }

  async function executeReportStream(
    turn: AssistantTurn,
    req: FrozenRequest,
    signal: AbortSignal,
  ) {
    const parsedReq = JSON.parse(req.body) as ReportRequest
    const initMeta: Partial<Report> & { top_n?: number } = {
      version: req.version,
      frame_time: parsedReq.time,
      product: parsedReq.product,
      head: parsedReq.head,
      top_n: parsedReq.top_n,
    }
    turn.reportMeta = initMeta
    reportViewMode.value = 'dossier'
    streamingReport.value = {
      markdown: '',
      section: '概况',
      index: 1,
      total: 5,
      meta: initMeta,
    }
    reportPaneOpen.value = true

    const deadline = AbortSignal.timeout(90000)
    const res = await fetch('/api/reports/stream?' + query({ expected_version: req.version }), {
      method: 'POST',
      cache: 'no-store',
      headers: {
        'X-Session-Id': req.session,
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
        'Idempotency-Key': req.id,
      },
      body: req.body,
      signal: AbortSignal.any([signal, deadline]),
    })

    if (!res.ok) {
      const data: Partial<ApiProblem> = await res.json().catch(() => ({}))
      throw new ApiError(
        res.status,
        data.error || '报告生成失败',
        data.code,
        data.request_id,
        data.retryable,
        data.current_version,
      )
    }

    const contentType = res.headers.get('content-type') || ''
    if (contentType.includes('application/json')) {
      const rep = (await res.json()) as Report
      if (!signal.aborted) {
        if (rep.version && rep.version !== req.version) throw new Error('返回版本与原请求不一致')
        turn.report = rep
        showReportInPane(rep)
        if (canSessions.value) void loadSessions()
      }
      return
    }

    if (!res.body) throw new Error('报告流式响应不可读')
    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let finalReport: Report | undefined

    const handleFrame = (frameText: string) => {
      const parsed = parseSseBlock(frameText)
      if (!parsed) return
      const payload = JSON.parse(parsed.data)
      if (parsed.event === 'report_meta' || parsed.event === 'report_open') {
        if (payload && typeof payload === 'object') applyReportStreamChunk(turn, payload, true)
      } else if (parsed.event === 'report_chunk') {
        if (payload && typeof payload === 'object') applyReportStreamChunk(turn, payload, false)
      } else if (parsed.event === 'done') {
        finalReport = (payload?.report ?? payload) as Report
      } else if (parsed.event === 'error' || parsed.event === 'stream_error') {
        const status =
          typeof payload?.status === 'number'
            ? payload.status
            : payload?.code === 'VERSION_CHANGED'
              ? 409
              : 503
        throw new ApiError(
          status,
          payload?.error || '报告流式生成中断',
          payload?.code,
          payload?.request_id,
          payload?.retryable ?? true,
          payload?.current_version,
        )
      }
    }

    try {
      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n?/g, '\n')
        let boundary = buffer.indexOf('\n\n')
        while (boundary !== -1) {
          const block = buffer.slice(0, boundary)
          buffer = buffer.slice(boundary + 2)
          if (block.trim()) handleFrame(block)
          boundary = buffer.indexOf('\n\n')
        }
      }
      buffer += decoder.decode().replace(/\r\n?/g, '\n')
      if (buffer.trim()) {
        for (const rest of buffer.split('\n\n')) {
          if (rest.trim()) handleFrame(rest)
        }
      }
    } finally {
      reader.releaseLock()
    }

    if (signal.aborted) return
    if (!finalReport) throw new Error('报告流式连接提前中断，请重试')
    if (finalReport.version && finalReport.version !== req.version)
      throw new Error('返回版本与原请求不一致')
    turn.report = finalReport
    showReportInPane(finalReport)
    if (canSessions.value) void loadSessions()
  }

  // One user action owns one immutable wire body and key, even if the map changes.
  async function execute(turn: AssistantTurn) {
    const req = turn.request
    if (!req || pending.value || req.session !== sid.value) return
    const { signal } = controller
    pending.value = true
    turn.error = undefined
    turn.retry = false
    reports.value = undefined
    memoryOpen.value = false
    notice.value = ''
    sessionUsed.value = true
    try {
      sessionStorage.setItem(sessionKey, sid.value)
    } catch {}
    try {
      if (req.path === 'chat' && req.stream) {
        await executeChatStream(turn, req, signal)
      } else if (req.path === 'reports' && req.stream) {
        await executeReportStream(turn, req, signal)
      } else {
        const data = await api<ExtendedChat | Report>(
          req.path,
          { expected_version: req.version },
          {
            method: 'POST',
            headers: {
              'X-Session-Id': req.session,
              'Content-Type': 'application/json',
              'Idempotency-Key': req.id,
            },
            body: req.body,
            signal,
          },
          60000,
        )
        if (signal.aborted) return
        if ('answer' in data) {
          await finalizeChatAnswer(turn, req, data, signal)
        } else {
          if (data.version && data.version !== req.version)
            throw new Error('返回版本与原请求不一致')
          turn.report = data
          showReportInPane(data)
          if (canSessions.value) void loadSessions()
        }
      }
    } catch (e) {
      if (signal.aborted) return
      turn.streamingText = undefined
      streamingReport.value = null
      if (e instanceof ApiError && e.versionChanged) {
        turn.error = '数据已切版，请核对当前页面条件后重新提交。'
        if (current.value === req.version) stale()
      } else {
        turn.error = (turn.answer ? '读取报告失败 · ' : '请求未完成 · ') + explain(e)
        turn.retry =
          !turn.answer &&
          (!(e instanceof ApiError) || (e.retryable ?? (e.status >= 500 || e.status === 429)))
      }
    } finally {
      if (!signal.aborted) {
        clearLiveState()
        pending.value = false
        scroll()
      }
    }
  }

  function submit(
    question: string,
    path: FrozenRequest['path'],
    id: string,
    body: ExtendedChatInput | ReportRequest,
    stream = false,
  ) {
    if (pending.value || !current.value) return
    const request = Object.freeze({
      id,
      path,
      stream,
      session: sid.value,
      version: current.value,
      revision: props.revision,
      playing: props.playing,
      body: JSON.stringify(body),
    })
    const turn = ref<AssistantTurn>({ question, request })
    turns.value.push(turn.value)
    scroll()
    void execute(turn.value)
  }

  function currentBoardCondition(): BoardHint {
    return props.history
      ? { line_id: props.line }
      : {
          time: props.time,
          product: props.product as ReportRequest['product'],
          head: props.head,
          line_id: props.line || undefined,
        }
  }

  function dispatchQuestion(rawMessage: string, forceContext = false) {
    const question = rawMessage.trim()
    if (!question || !enabled.value || pending.value) return false
    const id = uid()
    const useStream = canStream.value
    const body: ExtendedChatInput = {
      message: question,
      session_id: sid.value,
      client_message_id: id,
    }
    const attachContext = (context.value || forceContext) && canShare.value
    if (attachContext) {
      body.context = currentBoardCondition()
    } else if (hasExplicit('chatStream') && canShare.value) {
      body.board_hint = currentBoardCondition()
    }
    submit(question, 'chat', id, body, useStream)
    return true
  }

  function send() {
    if (dispatchQuestion(input.value, false)) {
      input.value = ''
    }
  }

  function applySuggestion(chip: SuggestionChip) {
    if (!chip?.message) return
    dispatchQuestion(chip.message, Boolean(chip.attach_context))
  }

  function createReport(chat?: Chat) {
    if (
      !canCreate.value ||
      (chat ? !chat.selection || chat.version !== current.value : !props.canReport)
    )
      return
    const target = chat?.selection
    const body: ReportRequest = {
      time: target?.frame_time ?? props.time,
      product: target?.product ?? (props.product as ReportRequest['product']),
      head: target?.head ?? props.head,
      top_n: topN.value,
    }
    submit(
      (target ? '按本次回答' : '按当前页面') +
        '生成全域预警报告（前 ' +
        body.top_n +
        ' 条线路）\n' +
        describe(body.time, body.product, body.head),
      'reports',
      uid(),
      body,
      canStreamReport.value,
    )
  }

  return {
    sid,
    turns,
    input,
    pending,
    context,
    topN,
    list,
    notice,
    reports,
    memories,
    memoryOpen,
    memoryBusy,
    memoryDeleting,
    liveStatus,
    liveTimeline,
    liveSteps,
    liveThreadNodes,
    sessionUsed,
    sidebarCollapsed,
    sessions,
    displayedSessions,
    sessionSearch,
    sessionsLoading,
    sessionActionBusy,
    reportPaneOpen,
    reportViewMode,
    activeReport,
    streamingReport,
    sessionReports,
    hasAnyReport,
    enabled,
    canStream,
    canStreamReport,
    canCreate,
    canList,
    canRead,
    canMemories,
    canSessions,
    canUpdateSession,
    canDeleteSession,
    canShare,
    pageTitle,
    reset,
    send,
    applySuggestion,
    loadSessions,
    selectSession,
    renameSession,
    togglePinSession,
    deleteSession,
    showReportInPane,
    closeReportPane,
    toggleReportPane,
    openMemories,
    closeMemories,
    removeMemory,
    execute,
    locateAnswer,
    createReport,
    historyPage,
    openReport,
  }
}
