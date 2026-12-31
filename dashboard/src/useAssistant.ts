import { computed, ref, nextTick, onBeforeUnmount, watch } from 'vue'
import type { Chat, ChatInput, Meta, Report, ReportPage, History, ReportRequest } from './api'
import { api, ApiError, explain, headText, products, type Selection } from './data'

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
  body: string
  playing: boolean
}
type Turn = {
  question: string
  request?: FrozenRequest
  answer?: Chat
  report?: Report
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
export function describe(time: string, p: string, h: number, line?: string | null) {
  return [time.replace('T', ' ').slice(0, 16), products[p], headText(p, h), line || '全域'].join(
    ' · ',
  )
}

export function useAssistant(
  props: AssistantProps,
  locate: (target: Selection, signal: AbortSignal) => void,
  stale: () => void,
) {
  const previous = previousSession()
  const sid = ref(previous || uid())
  const turns = ref<Turn[]>([])
  const pending = ref(false),
    input = ref(''),
    context = ref(false),
    topN = ref(5)
  const list = ref<HTMLElement>()
  const reports = ref<ReportPage>()
  const notice = ref('')
  const sessionUsed = ref(!!previous)
  let controller = new AbortController()
  const online = computed(() => !!props.meta && !props.offline)
  const has = (feature: string) =>
    online.value && (!props.meta?.contract_version || props.meta.features?.includes(feature))
  const enabled = computed(() => has('chat') && props.meta!.planner !== 'unavailable')
  const canCreate = computed(() => has('createReport') && props.available)
  const canList = computed(() => online.value && props.meta?.features?.includes('listReports'))
  const canRead = computed(() => online.value && props.meta?.features?.includes('listMessages'))
  const canShare = computed(() => props.available && (!props.history || !!props.line))
  const pageTitle = computed(() => describe(props.time, props.product, props.head, props.line))
  const current = computed(() => props.meta?.version)
  watch([current, () => props.history], ([v], [old]) => {
    context.value = false
    if (old && v !== old) notice.value = '数据已更新，请确认新版本和时段后再查询。旧报告仍可查看。'
  })
  watch(canShare, (v) => {
    if (!v) context.value = false
  })
  onBeforeUnmount(() => controller.abort())
  function scroll() {
    nextTick(() => {
      if (list.value) list.value.scrollTop = list.value.scrollHeight
    })
  }
  watch(
    () => props.open,
    (show) => {
      if (show) scroll()
    },
  )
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
    pending.value = context.value = false
    input.value = notice.value = ''
    topN.value = 5
  }

  function locateAnswer(chat: Chat) {
    if (chat.selection && chat.version === current.value)
      locate({ ...chat.selection, version: chat.version }, controller.signal)
  }
  function read<T>(path: string, q: Record<string, unknown> = {}) {
    return api<T>(path, q, { headers: { 'X-Session-Id': sid.value }, signal: controller.signal })
  }
  async function fetchReport(id: string, version: string) {
    const data = await read<Report>('reports/' + encodeURIComponent(id))
    if (data.version !== version || (data.report_id && data.report_id !== id))
      throw new Error('报告与所选版本不一致')
    return data
  }
  async function historyPage(kind: 'reports' | 'messages', offset = 0) {
    if (pending.value) return
    const { signal } = controller
    notice.value = ''
    pending.value = true
    try {
      if (kind === 'reports') {
        const page = await read<ReportPage>('reports', { offset, limit: 5 })
        if (!signal.aborted) reports.value = page
      } else {
        const history: Turn[] = []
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
            ...page.items.map((row) => ({ question: row.message, answer: row.response })),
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
  async function openReport(id: string, version: string, turn?: Turn) {
    if (pending.value) return
    const { signal } = controller
    pending.value = true
    notice.value = ''
    try {
      const report = await fetchReport(id, version)
      if (signal.aborted) return
      if (turn) turn.report = report
      else turns.value.push({ question: '查看历史报告', report })
      reports.value = undefined
      scroll()
    } catch (e) {
      if (!signal.aborted) notice.value = explain(e)
    } finally {
      if (!signal.aborted) pending.value = false
    }
  }

  // One user action owns one immutable wire body and key, even if the map changes.
  async function execute(turn: Turn) {
    const req = turn.request
    if (!req || pending.value || req.session !== sid.value) return
    const { signal } = controller
    pending.value = true
    turn.error = undefined
    turn.retry = false
    reports.value = undefined
    notice.value = ''
    sessionUsed.value = true
    try {
      sessionStorage.setItem(sessionKey, sid.value)
    } catch {}
    try {
      const data = await api<Chat | Report>(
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
      if (data.version && data.version !== req.version) throw new Error('返回版本与原请求不一致')
      if ('answer' in data) {
        if (data.session_id && data.session_id !== req.session) throw new Error('会话已变化')
        turn.answer = data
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
        if (data.report_id) turn.report = await fetchReport(data.report_id, data.version)
      } else turn.report = data
    } catch (e) {
      if (signal.aborted) return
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
        pending.value = false
        scroll()
      }
    }
  }
  function submit(
    question: string,
    path: FrozenRequest['path'],
    id: string,
    body: ChatInput | ReportRequest,
  ) {
    if (pending.value || !current.value) return
    const request = Object.freeze({
      id,
      path,
      session: sid.value,
      version: current.value,
      revision: props.revision,
      playing: props.playing,
      body: JSON.stringify(body),
    })
    const turn = ref<Turn>({ question, request })
    turns.value.push(turn.value)
    scroll()
    void execute(turn.value)
  }
  function send() {
    const question = input.value.trim()
    if (!question || !enabled.value || pending.value) return
    const id = uid()
    const body: ChatInput = { message: question, session_id: sid.value, client_message_id: id }
    if (context.value && canShare.value) {
      body.context = props.history
        ? { line_id: props.line }
        : {
            time: props.time,
            product: props.product as ReportRequest['product'],
            head: props.head,
            line_id: props.line || undefined,
          }
    }
    input.value = ''
    submit(question, 'chat', id, body)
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
    sessionUsed,
    enabled,
    canCreate,
    canList,
    canRead,
    canShare,
    pageTitle,
    reset,
    send,
    execute,
    locateAnswer,
    createReport,
    historyPage,
    openReport,
  }
}
