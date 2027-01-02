<script setup lang="ts">
import { computed, ref } from 'vue'
import {
  Send,
  RotateCcw,
  Sparkles,
  FileText,
  ShieldCheck,
  MapPin,
  History,
  Database,
  Table2,
  Zap,
  ChevronDown,
  ChevronUp,
  Download,
  ArrowUpRight,
} from 'lucide-vue-next'
import type { Chat, Meta, Report, ReportPage } from './api'
import {
  describe,
  type AssistantTurn,
  type LiveAgentStatus,
  type LiveToolStep,
  type MemoryCenter,
  type MemoryItem,
  type StreamingReportState,
  type SuggestionChip,
  type ThreadNodeEvent,
} from './useAssistant'
import {
  describeDatasetSource,
  formatAgentRole,
  isPeerAgent,
  renderSafeMarkdown,
  type DatasetDescriptor,
} from './markdown'
import ToolEvidence from './ToolEvidence.vue'

const props = defineProps<{
  sid: string
  meta?: Meta
  offline: boolean
  history: boolean
  line: string
  available: boolean
  canReport: boolean
  enabled: boolean
  canCreate: boolean
  canList: boolean
  canRead: boolean
  canMemories: boolean
  canShare: boolean
  sessionUsed: boolean
  pageTitle: string
  turns: AssistantTurn[]
  pending: boolean
  input: string
  context: boolean
  topN: number
  notice: string
  reports?: ReportPage
  memories?: MemoryCenter
  memoryOpen: boolean
  memoryBusy: boolean
  memoryDeleting: string
  liveStatus: LiveAgentStatus | null
  liveTimeline: LiveAgentStatus[]
  liveSteps: LiveToolStep[]
  liveThreadNodes: ThreadNodeEvent[]
  reportPaneOpen: boolean
  hasAnyReport: boolean
  activeReport: Report | null
  streamingReport: StreamingReportState | null
}>()

const emit = defineEmits<{
  close: []
  reset: []
  send: []
  'update:input': [value: string]
  'update:context': [value: boolean]
  'update:topN': [value: number]
  applySuggestion: [chip: SuggestionChip]
  openMemories: []
  closeMemories: []
  removeMemory: [memoryId: string]
  toggleReports: []
  historyPage: [kind: 'reports' | 'messages', offset?: number]
  openReport: [id: string, version?: string, turn?: AssistantTurn]
  previewReport: [turn: AssistantTurn]
  downloadReport: [report: Report]
  toggleReportPane: []
  createReport: [chat?: Chat]
  locate: [chat: Chat]
  retry: [turn: AssistantTurn]
  stale: []
  listRef: [el: HTMLElement | undefined]
}>()

const activeCite = ref<{ turn: number; cite: string; seq: number } | null>(null)
let citeSeq = 0

// Smart Collapse State: auto-open while live/streaming, default collapsed once completed.
const chainOverrides = ref<Record<string, boolean>>({})

function bindListEl(el: unknown) {
  emit('listRef', (el as HTMLElement | null) ?? undefined)
}

function onMarkdownClick(event: MouseEvent, turnIndex: number) {
  const btn = (event.target as HTMLElement | null)?.closest?.('.cite-pill') as HTMLElement | null
  const cite = btn?.dataset?.cite
  if (!cite) return
  event.preventDefault()
  activeCite.value = { turn: turnIndex, cite, seq: ++citeSeq }
}

const MEMORY_KIND_LABELS: Record<MemoryItem['kind'], string> = {
  watchlist: '重点关注',
  preference: '汇报偏好',
  domain_note: '运维备注',
}

function memoryKindLabel(kind: MemoryItem['kind']): string {
  return MEMORY_KIND_LABELS[kind] ?? kind
}

function formatStatusHeading(item: LiveAgentStatus): string {
  if (item.phase === 'peer_consultation' || item.target || isPeerAgent(item.agent)) {
    if (isPeerAgent(item.agent)) return formatAgentRole(item.agent)
    const from = formatAgentRole(item.agent)
    const to = item.target ? formatAgentRole(item.target) : '协同专家'
    return `🤝 跨智能体单向协查（${from} → ${to}）`
  }
  const role = formatAgentRole(item.agent)
  const phaseMap: Record<string, string> = {
    orchestrating: '装载记忆与任务编排',
    memory_recall: '召回四层持久记忆',
    planning: '解析时空指代与边界',
    dispatch: '按需派发专家子图',
    running: '正在检索与推演',
    specialist: '领域工具核查中',
    synthesizing: '汇总多维证据成文',
    verifying: '事实账本零幻觉核验',
    auditing: '事实账本零幻觉核验',
  }
  const label = phaseMap[item.phase]
  return label ? `${role} · ${label}` : role
}

function isTurnLive(index: number): boolean {
  return (
    props.pending &&
    index === props.turns.length - 1 &&
    Boolean(
      props.liveStatus ||
        props.liveTimeline.length ||
        props.liveSteps.length ||
        props.liveThreadNodes.length,
    )
  )
}

function turnChainKey(index: number): string {
  return `${props.sid}::${index}::${isTurnLive(index) ? 'live' : 'done'}`
}

function isChainOpen(_turn: AssistantTurn, index: number): boolean {
  const key = turnChainKey(index)
  if (key in chainOverrides.value) {
    return chainOverrides.value[key]
  }
  return isTurnLive(index)
}

function toggleChain(turn: AssistantTurn, index: number) {
  const key = turnChainKey(index)
  const current = isChainOpen(turn, index)
  chainOverrides.value = {
    ...chainOverrides.value,
    [key]: !current,
  }
}

function displayAnswerAgents(agents?: string[] | null): string[] {
  if (!agents?.length) return []
  return agents.filter((ag) => ag && ag !== 'orchestrator' && ag !== 'synthesizer')
}

const hasActiveLiveChain = computed(() =>
  props.turns.some((_, idx) => isTurnLive(idx)),
)

const liveDatasets = computed<DatasetDescriptor[]>(() => {
  const seen = new Set<string>()
  const out: DatasetDescriptor[] = []
  const pushRaw = (raw: string) => {
    if (!raw) return
    const ds = describeDatasetSource(raw)
    if (!seen.has(ds.code)) {
      seen.add(ds.code)
      out.push(ds)
    }
  }
  for (const node of props.liveThreadNodes) {
    for (const s of node.sources ?? []) pushRaw(s)
    if (node.node_type === 'dataset_using' && node.title) pushRaw(node.title)
  }
  for (const step of props.liveSteps) {
    for (const s of step.sources) pushRaw(s)
    if (!step.sources.length && step.tool) pushRaw(step.tool)
  }
  return out
})

type NormalizedStep = {
  key: string
  agent: string
  tool: string
  query_summary: string
  summary: string
  elapsed_ms?: number
  deduplicated?: boolean
  isPeer: boolean
}

function completedSteps(turn: AssistantTurn): NormalizedStep[] {
  if (turn.traceSteps?.length) {
    return turn.traceSteps.map((s, idx) => ({
      key: `${s.iteration}-${idx}-${s.tool}`,
      agent: s.agent || 'orchestrator',
      tool: s.tool,
      query_summary: s.query_summary,
      summary: s.summary,
      elapsed_ms: s.elapsed_ms,
      deduplicated: s.deduplicated,
      isPeer: isPeerAgent(s.agent) || s.tool === 'consult_peer_specialist',
    }))
  }
  const nodeSteps = (turn.threadNodes ?? []).filter(
    (n) =>
      n.node_type === 'specialist_step' ||
      n.node_type === 'tool_step' ||
      n.node_type === 'peer_fork',
  )
  if (nodeSteps.length) {
    return nodeSteps.map((n, idx) => ({
      key: `${n.id ?? idx}`,
      agent: n.target && n.agent ? `${n.agent}->${n.target}` : (n.agent ?? 'orchestrator'),
      tool: n.tool ?? n.title ?? 'specialist',
      query_summary: n.query_summary ?? n.rationale ?? '',
      summary: n.summary ?? '',
      elapsed_ms: n.elapsed_ms,
      deduplicated: n.deduplicated,
      isPeer: n.node_type === 'peer_fork' || Boolean(n.target) || isPeerAgent(n.agent),
    }))
  }
  if (turn.answer?.steps?.length) {
    const invoked = turn.answer.agents_invoked ?? []
    return turn.answer.steps.map((raw, idx) => ({
      key: `step-${idx}-${raw}`,
      agent: invoked[idx] ?? turn.answer?.planner ?? 'orchestrator',
      tool: raw,
      query_summary: '',
      summary: '',
      isPeer: isPeerAgent(invoked[idx]),
    }))
  }
  return []
}

function completedDatasets(turn: AssistantTurn): DatasetDescriptor[] {
  const seen = new Set<string>()
  const out: DatasetDescriptor[] = []
  const pushRaw = (raw: string) => {
    if (!raw) return
    const ds = describeDatasetSource(raw)
    if (!seen.has(ds.code)) {
      seen.add(ds.code)
      out.push(ds)
    }
  }
  for (const node of turn.threadNodes ?? []) {
    for (const s of node.sources ?? []) pushRaw(s)
  }
  for (const step of turn.traceSteps ?? []) {
    for (const s of step.sources) pushRaw(s)
    if (!step.sources.length && step.tool) pushRaw(step.tool)
  }
  for (const s of turn.answer?.sources ?? []) {
    pushRaw(s)
  }
  if (!out.length && turn.report?.evidence?.length) {
    for (const ev of turn.report.evidence) pushRaw(ev.source)
  }
  return out
}

function planLines(turn: AssistantTurn): string[] {
  const lines: string[] = []
  for (const node of turn.threadNodes ?? []) {
    if (node.node_type === 'memory_plan' || node.node_type === 'plan_ready') {
      if (node.rationale && !lines.includes(node.rationale)) lines.push(node.rationale)
      else if (node.summary && !lines.includes(node.summary)) lines.push(node.summary)
    }
  }
  for (const p of turn.answer?.plan ?? []) {
    if (p && !lines.includes(p)) lines.push(p)
  }
  return lines
}

function hasCompletedChain(turn: AssistantTurn, index: number): boolean {
  if (isTurnLive(index)) return false
  return Boolean(
    completedSteps(turn).length ||
      completedDatasets(turn).length ||
      planLines(turn).length ||
      turn.answer?.memories_used?.length,
  )
}

function isTurnReportStreaming(turn: AssistantTurn, index: number): boolean {
  return (
    Boolean(props.streamingReport) &&
    props.pending &&
    index === props.turns.length - 1 &&
    Boolean(turn.reportMeta || turn.request?.path === 'reports' || !turn.report)
  )
}

function hasTurnReportCard(turn: AssistantTurn, index: number): boolean {
  return Boolean(turn.report || turn.answer?.report_id || isTurnReportStreaming(turn, index))
}

function hasAiRow(turn: AssistantTurn, index: number): boolean {
  return Boolean(
    isTurnLive(index) ||
      hasCompletedChain(turn, index) ||
      turn.answer ||
      turn.streamingText ||
      hasTurnReportCard(turn, index) ||
      turn.error,
  )
}

function reportCardFrameId(turn: AssistantTurn, index: number): number | string | null {
  if (turn.report?.frame_id != null) return turn.report.frame_id
  if (turn.reportMeta?.frame_id != null) return turn.reportMeta.frame_id
  if (isTurnReportStreaming(turn, index) && props.streamingReport?.meta?.frame_id != null) {
    return props.streamingReport.meta.frame_id
  }
  if (turn.answer?.selection?.frame_id != null) return turn.answer.selection.frame_id
  return null
}

function reportCardSubtitle(turn: AssistantTurn, index: number): string {
  const rep =
    turn.report ??
    (isTurnReportStreaming(turn, index) ? props.streamingReport?.meta : undefined) ??
    turn.reportMeta
  if (rep?.frame_time && rep.product != null && rep.head != null) {
    return describe(rep.frame_time, rep.product, rep.head)
  }
  if (turn.answer?.selection) {
    return describe(
      turn.answer.selection.frame_time,
      turn.answer.selection.product,
      turn.answer.selection.head,
    )
  }
  return '五段式配网防雷调度预警公文 · 含 [E1]~[E5] 溯源证据链'
}

function isReportCurrentlyActive(turn: AssistantTurn): boolean {
  if (!props.reportPaneOpen || !props.activeReport) return false
  const id = turn.report?.report_id ?? turn.answer?.report_id
  return Boolean(id && props.activeReport.report_id === id)
}
</script>

<template>
  <div class="wb-center">
    <!-- Top Translucent Anchor Sub-Bar -->
    <div class="wb-anchor-bar">
      <div class="wb-anchor-context">
        <span class="wb-anchor-dot" :class="{ offline }"></span>
        <span class="wb-anchor-tag">态势锚点</span>
        <strong class="wb-anchor-value">{{
          offline ? '离线快照视图' : pageTitle
        }}</strong>
        <span v-if="meta?.version" class="wb-version-chip">{{ meta.version }}</span>
      </div>

      <div class="wb-anchor-actions">
        <button type="button" class="wb-anchor-btn" @click="emit('close')">
          <MapPin aria-hidden="true" />
          <span>切回态势地图</span>
        </button>

        <button
          v-if="canMemories"
          type="button"
          class="wb-anchor-btn mem-toggle"
          :class="{ active: memoryOpen }"
          :aria-pressed="memoryOpen"
          :disabled="pending"
          @click="memoryOpen ? emit('closeMemories') : emit('openMemories')"
        >
          <Database aria-hidden="true" />
          <span>记忆库</span>
        </button>

        <button
          v-if="canList && sessionUsed"
          type="button"
          class="wb-anchor-btn"
          :class="{ active: Boolean(reports) }"
          :disabled="pending"
          @click="emit('toggleReports')"
        >
          <History aria-hidden="true" />
          <span>{{ reports ? '返回问答' : '历史报告' }}</span>
        </button>

        <button type="button" class="wb-anchor-btn" @click="emit('reset')">
          <RotateCcw aria-hidden="true" />
          <span>新会话</span>
        </button>

        <button
          v-if="hasAnyReport"
          type="button"
          class="wb-anchor-btn is-report-toggle"
          :class="{ active: reportPaneOpen }"
          :aria-expanded="reportPaneOpen"
          @click="emit('toggleReportPane')"
        >
          <FileText aria-hidden="true" />
          <span>{{ reportPaneOpen ? '收起报告预览舱' : '打开报告预览舱' }}</span>
        </button>
      </div>
    </div>

    <!-- Persistent Memory Center Drawer -->
    <div v-if="memoryOpen" class="messages memory-drawer wb-scroll-stage">
      <div class="wb-inner-measure">
        <div class="memory-head row">
          <div>
            <strong>持久化记忆中心</strong>
            <small>跨会话保留关注线路、偏好与运维备注；实时风险分永不入库</small>
          </div>
          <button type="button" class="mem-back" @click="emit('closeMemories')">返回问答</button>
        </div>

        <p v-if="memoryBusy" role="status">正在读取记忆库…</p>

        <section class="memory-section">
          <h3>长期工作记忆（L4）</h3>
          <div v-if="memories?.items?.length" class="memory-list">
            <div
              v-for="item in memories.items"
              :key="item.memory_id"
              class="memory-card"
              :data-memory-id="item.memory_id"
            >
              <div class="memory-card-top row">
                <div class="memory-tags">
                  <span class="mem-kind" :class="'kind-' + item.kind">
                    {{ memoryKindLabel(item.kind) }}
                  </span>
                  <span v-for="lid in item.line_ids" :key="lid" class="mem-line">{{ lid }}</span>
                </div>
                <button
                  type="button"
                  class="forget-btn"
                  :disabled="memoryDeleting === item.memory_id"
                  @click="emit('removeMemory', item.memory_id)"
                >
                  遗忘
                </button>
              </div>
              <p class="memory-content">{{ item.content }}</p>
              <small>{{ item.updated_at.replace('T', ' ').slice(0, 16) }}</small>
            </div>
          </div>
          <p v-else-if="!memoryBusy" class="memory-empty">
            暂无长期记忆。可在对话中说明“我重点关注 FDR-05”或“优先用表格对比”。
          </p>
        </section>

        <section class="memory-section">
          <h3>近期研判情景摘要（L3）</h3>
          <div v-if="memories?.episodes?.length" class="episode-list">
            <div v-for="ep in memories.episodes" :key="ep.episode_id" class="episode-card">
              <div class="episode-meta">
                <span>{{ ep.data_version }}</span>
                <span v-if="ep.time_anchor">
                  · {{ ep.time_anchor.replace('T', ' ').slice(0, 16) }}
                </span>
                <span> · 第 {{ ep.turn_start }}–{{ ep.turn_end }} 轮</span>
                <span v-for="lid in ep.line_ids" :key="lid" class="mem-line">{{ lid }}</span>
              </div>
              <p class="memory-content">{{ ep.summary_text }}</p>
            </div>
          </div>
          <p v-else-if="!memoryBusy" class="memory-empty">
            暂无历史情景摘要。长对话与跨会话研判脉络将自动归档至此。
          </p>
        </section>
      </div>
    </div>

    <!-- Session Reports Directory View -->
    <div v-else-if="reports" class="messages report-list wb-scroll-stage">
      <div class="wb-inner-measure">
        <p class="wb-report-list-head">本会话的报告 · 共 {{ reports.total }} 份</p>
        <button
          v-for="item in reports.items"
          :key="item.report_id"
          type="button"
          class="wb-report-dir-item"
          :disabled="pending"
          @click="emit('openReport', item.report_id, item.version)"
        >
          <div>
            <b>{{ describe(item.frame_time, item.product, item.head) }}</b>
            <small>
              帧 #{{ item.frame_id }} · {{ item.created_at }} · {{ item.version
              }}{{ item.version !== meta?.version ? ' · 历史版本' : '' }}
            </small>
          </div>
          <span class="wb-open-pill">右侧预览 <ArrowUpRight aria-hidden="true" /></span>
        </button>
        <div class="row wb-report-pager" v-if="reports.total > 5">
          <button
            type="button"
            :disabled="
              pending || reports.total - reports.items.length === 0 || reports.next_offset === 5
            "
            @click="
              emit(
                'historyPage',
                'reports',
                (reports.next_offset ?? reports.total) - reports.items.length - 5,
              )
            "
          >
            上一页
          </button>
          <button
            type="button"
            :disabled="pending || reports.next_offset == null"
            @click="emit('historyPage', 'reports', reports.next_offset ?? 0)"
          >
            下一页
          </button>
        </div>
      </div>
    </div>

    <!-- Gemini-Style Centered Conversation Stream -->
    <div v-else :ref="bindListEl" class="messages wb-thread-stage">
      <div class="wb-inner-measure">
        <div v-if="!turns.length" class="welcome wb-welcome">
          <div class="wb-welcome-badge">
            <Sparkles class="heroicon" aria-hidden="true" />
          </div>
          <h3>配电网雷电智能研判工作台</h3>
          <p class="wb-welcome-status">
            {{
              enabled
                ? meta!.planner === 'llm'
                  ? '已连接模型与研判工具 · 多智能体证据核验就绪'
                  : '已连接规则规划器 · 确定性工具验证就绪'
                : '当前未连接智能体服务'
            }}
          </p>
          <p v-if="!enabled" class="wb-welcome-sub">
            {{
              canCreate && canReport ? '仍可按当前页面生成报告。' : '实况数据仍可在地图中查看。'
            }}
          </p>

          <div class="wb-welcome-prompts">
            <button
              v-if="canRead && sessionUsed"
              type="button"
              class="wb-restore-btn"
              :disabled="pending"
              @click="emit('historyPage', 'messages')"
            >
              查看本会话的历史问答
            </button>
            <template v-if="enabled">
              <button
                v-for="prompt in [
                  '查询起报前一小时的落雷情况',
                  '哪些线路需要重点值守？',
                  '有哪些防雷措施建议？',
                ]"
                :key="prompt"
                type="button"
                class="wb-starter-card"
                @click="emit('update:input', prompt)"
              >
                <Zap class="wb-starter-icon" aria-hidden="true" />
                <span>{{ prompt }}</span>
              </button>
            </template>
          </div>
        </div>

        <!-- ONLY chat/report turns use <article> -->
        <article
          v-for="(t, i) in turns"
          :key="sid + '-' + i"
          class="thread-turn gemini-turn"
          :data-thread-index="i + 1"
        >
          <!-- ① User Message — Right-Aligned Compact Bubble -->
          <div class="user-row node-user">
            <div class="question">{{ t.question }}</div>
          </div>

          <!-- ② AI Response Row — Left-Aligned with ✦ Avatar Badge -->
          <div v-if="hasAiRow(t, i)" class="ai-row">
            <div class="ai-avatar-col" aria-hidden="true">
              <span
                class="ai-avatar-badge"
                :class="{ 'is-live': isTurnLive(i) || Boolean(t.streamingText) }"
              >
                ✦
              </span>
            </div>

            <div class="ai-content-col">
              <!-- Part A (Live): Self-Contained Gemini Thinking Card while pending/streaming -->
              <section
                v-if="isTurnLive(i)"
                class="thinking-card thread-chain is-live collab-live"
                :class="{ 'is-open': isChainOpen(t, i) }"
                role="status"
                aria-live="polite"
              >
                <button
                  type="button"
                  class="thinking-toggle chain-summary-pill"
                  :aria-expanded="isChainOpen(t, i)"
                  @click="toggleChain(t, i)"
                >
                  <span class="thinking-toggle-lead">
                    <span class="thinking-pulse" aria-hidden="true">✦</span>
                    <span class="chain-pill-stats">正在协同推理与取证…</span>
                  </span>
                  <span class="chain-pill-toggle">
                    {{ isChainOpen(t, i) ? '收起思路' : '展开思路' }}
                    <ChevronUp v-if="isChainOpen(t, i)" aria-hidden="true" />
                    <ChevronDown v-else aria-hidden="true" />
                  </span>
                </button>

                <div v-if="isChainOpen(t, i)" class="thinking-body">
                  <div class="thinking-timeline">
                    <div
                      v-if="liveStatus"
                      class="thinking-step node-plan collab-active"
                      :class="{
                        'is-peer':
                          liveStatus.phase === 'peer_consultation' || Boolean(liveStatus.target),
                      }"
                    >
                      <span class="thinking-dot is-plan" aria-hidden="true"></span>
                      <div class="spine-card card-plan">
                        <div class="spine-card-head">
                          <span class="collab-dot"></span>
                          <span
                            class="agent-badge"
                            :class="{
                              peer:
                                liveStatus.phase === 'peer_consultation' ||
                                Boolean(liveStatus.target),
                            }"
                          >
                            {{ formatStatusHeading(liveStatus) }}
                          </span>
                        </div>
                        <p v-if="liveStatus.rationale" class="collab-rationale">
                          调度理由：{{ liveStatus.rationale }}
                        </p>
                        <p v-else-if="liveStatus.message" class="collab-rationale">
                          {{ liveStatus.message }}
                        </p>
                        <div v-if="liveTimeline.length > 1" class="collab-trail">
                          <div
                            v-for="(st, si) in liveTimeline.slice(0, -1)"
                            :key="si"
                            class="collab-trail-item"
                          >
                            <span
                              class="agent-badge"
                              :class="{
                                peer: st.phase === 'peer_consultation' || Boolean(st.target),
                              }"
                            >
                              {{ formatStatusHeading(st) }}
                            </span>
                            <small v-if="st.rationale">{{ st.rationale }}</small>
                          </div>
                        </div>
                      </div>
                    </div>

                    <div v-if="liveDatasets.length" class="thinking-step node-dataset">
                      <span class="thinking-dot is-dataset" aria-hidden="true"></span>
                      <div class="dataset-mount-block">
                        <div class="using-eyebrow">
                          <span>Using</span>
                          <Table2 aria-hidden="true" />
                          <span>挂载核验数据源</span>
                        </div>
                        <div class="dataset-cards">
                          <div v-for="ds in liveDatasets" :key="ds.key" class="dataset-card">
                            <Table2 class="dataset-icon" aria-hidden="true" />
                            <div class="dataset-text">
                              <strong>{{ ds.code }}</strong>
                              <small>{{ ds.desc }}</small>
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>

                    <div v-if="liveSteps.length" class="collab-steps thread-live-steps">
                      <div
                        v-for="(step, si) in liveSteps"
                        :key="si"
                        class="thinking-step node-step collab-step"
                        :class="{ 'is-peer-fork': isPeerAgent(step.agent) }"
                      >
                        <span
                          class="thinking-dot"
                          :class="isPeerAgent(step.agent) ? 'is-peer' : 'is-step'"
                          aria-hidden="true"
                        ></span>
                        <div
                          class="spine-card card-step"
                          :class="{ 'card-peer': isPeerAgent(step.agent) }"
                        >
                          <div class="spine-card-head">
                            <span class="agent-badge" :class="{ peer: isPeerAgent(step.agent) }">
                              {{ formatAgentRole(step.agent) }}
                            </span>
                            <code>{{ step.tool }}</code>
                            <small class="step-ms">
                              {{ step.elapsed_ms }} ms{{ step.deduplicated ? ' · 账本复用' : '' }}
                            </small>
                          </div>
                          <p v-if="step.query_summary" class="step-query">
                            {{ step.query_summary }}
                          </p>
                          <p v-if="step.summary" class="collab-step-sum step-kpi">
                            {{ step.summary }}
                          </p>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </section>

              <!-- Part A (Completed): Self-Contained Collapsible Gemini Thinking Card -->
              <div
                v-else-if="hasCompletedChain(t, i)"
                class="thinking-card thread-chain is-completed"
                :class="{ 'is-open': isChainOpen(t, i) }"
              >
                <button
                  type="button"
                  class="thinking-toggle chain-summary-pill"
                  :aria-expanded="isChainOpen(t, i)"
                  @click="toggleChain(t, i)"
                >
                  <span class="thinking-toggle-lead">
                    <Zap class="thinking-bolt-icon" aria-hidden="true" />
                    <span class="chain-pill-stats">
                      已完成思考与取证 · {{ completedSteps(t).length || 1 }} 步专家链路 ·
                      {{ completedDatasets(t).length }} 项数据源 · 零幻觉核验通过
                    </span>
                  </span>
                  <span class="chain-pill-toggle">
                    {{ isChainOpen(t, i) ? '收起思路' : '展开思路' }}
                    <ChevronUp v-if="isChainOpen(t, i)" aria-hidden="true" />
                    <ChevronDown v-else aria-hidden="true" />
                  </span>
                </button>

                <div v-if="isChainOpen(t, i)" class="thinking-body">
                  <div class="thinking-timeline">
                    <!-- Orchestrator Plan & Memory Recall -->
                    <div
                      v-if="planLines(t).length || t.answer?.memories_used?.length"
                      class="thinking-step node-plan"
                    >
                      <span class="thinking-dot is-plan" aria-hidden="true"></span>
                      <div class="spine-card card-plan">
                        <div class="spine-card-head">
                          <span class="agent-badge">总控编排与时空消解</span>
                          <button
                            v-if="t.answer?.memories_used?.length && canMemories"
                            type="button"
                            class="mem-used-pill"
                            @click="emit('openMemories')"
                          >
                            命中 {{ t.answer.memories_used.length }} 条持久记忆
                          </button>
                        </div>
                        <p v-for="(pl, pi) in planLines(t)" :key="pi" class="step-query">
                          {{ pl }}
                        </p>
                      </div>
                    </div>

                    <!-- Using ⊞ Dataset Chips -->
                    <div v-if="completedDatasets(t).length" class="thinking-step node-dataset">
                      <span class="thinking-dot is-dataset" aria-hidden="true"></span>
                      <div class="dataset-mount-block">
                        <div class="using-eyebrow">
                          <span>Using</span>
                          <Table2 aria-hidden="true" />
                          <span>已调取数据源</span>
                        </div>
                        <div class="dataset-cards">
                          <div
                            v-for="ds in completedDatasets(t)"
                            :key="ds.key"
                            class="dataset-card"
                          >
                            <Table2 class="dataset-icon" aria-hidden="true" />
                            <div class="dataset-text">
                              <strong>{{ ds.code }}</strong>
                              <small>{{ ds.desc }}</small>
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>

                    <!-- Specialist Execution & Indented 🤝 Peer-Consultation Branch -->
                    <div
                      v-for="step in completedSteps(t)"
                      :key="step.key"
                      class="thinking-step node-step"
                      :class="{ 'is-peer-fork': step.isPeer }"
                    >
                      <span
                        class="thinking-dot"
                        :class="step.isPeer ? 'is-peer' : 'is-step'"
                        aria-hidden="true"
                      ></span>
                      <div class="spine-card card-step" :class="{ 'card-peer': step.isPeer }">
                        <div class="spine-card-head">
                          <span class="agent-badge" :class="{ peer: step.isPeer }">
                            {{ formatAgentRole(step.agent) }}
                          </span>
                          <code>{{ step.tool }}</code>
                          <small v-if="step.elapsed_ms != null" class="step-ms">
                            {{ step.elapsed_ms }} ms{{ step.deduplicated ? ' · 账本复用' : '' }}
                          </small>
                        </div>
                        <p v-if="step.query_summary" class="step-query">{{ step.query_summary }}</p>
                        <p v-if="step.summary" class="step-kpi">{{ step.summary }}</p>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <!-- Part B: Open-Canvas AI Answer (NO boxy card border, NO vertical line!) -->
              <div v-if="t.answer" class="answer">
                <div class="answer-meta-row turn-badges">
                  <span class="answer-meta-tag">
                    {{ t.answer.planner === 'llm' ? '模型研判' : '规则验证' }} ·
                    {{ t.answer.version
                    }}{{ t.answer.version !== meta?.version ? ' · 历史版本' : '' }}
                  </span>
                  <span
                    v-for="ag in displayAnswerAgents(t.answer.agents_invoked)"
                    :key="ag"
                    class="agent-badge is-subtle"
                    :class="{ peer: isPeerAgent(ag) }"
                  >
                    {{ formatAgentRole(ag) }}
                  </span>
                  <button
                    v-if="t.answer.memories_used?.length && canMemories"
                    type="button"
                    class="mem-used-pill"
                    @click="emit('openMemories')"
                  >
                    已引用 {{ t.answer.memories_used.length }} 条记忆
                  </button>
                </div>

                <div
                  class="md-body"
                  v-html="renderSafeMarkdown(t.answer.answer)"
                  @click="onMarkdownClick($event, i)"
                ></div>

                <div class="answer-actions-row">
                  <span v-if="t.answer.selection" class="location">
                    {{
                      describe(
                        t.answer.selection.frame_time,
                        t.answer.selection.product,
                        t.answer.selection.head,
                        t.answer.selection.line_id,
                      )
                    }}
                  </span>

                  <div
                    v-if="t.answer.selection && t.answer.version === meta?.version"
                    class="turn-actions"
                  >
                    <button type="button" :disabled="!available" @click="emit('locate', t.answer)">
                      <MapPin aria-hidden="true" />定位到本次回答
                    </button>
                    <button
                      v-if="canCreate && !t.answer.report_id"
                      type="button"
                      :disabled="pending"
                      @click="emit('createReport', t.answer)"
                    >
                      <FileText aria-hidden="true" />按本次回答生成全域报告
                    </button>
                  </div>

                  <ToolEvidence
                    :session="sid"
                    :answer="t.answer"
                    :current="meta?.version"
                    :focus-cite="activeCite?.turn === i ? activeCite : null"
                    @stale="emit('stale')"
                  />
                </div>
              </div>

              <div v-else-if="t.streamingText" class="answer streaming">
                <div class="answer-meta-row">
                  <span class="answer-meta-tag">模型研判 · 正在流式生成</span>
                </div>
                <div class="md-body" v-html="renderSafeMarkdown(t.streamingText)"></div>
              </div>

              <!-- Detached 📄 Report Artifact Card (Zero <pre> in chat!) -->
              <div
                v-if="hasTurnReportCard(t, i)"
                class="report-file-card"
                :class="{
                  'is-streaming': isTurnReportStreaming(t, i),
                  'is-active': isReportCurrentlyActive(t),
                }"
              >
                <div class="report-card-icon" aria-hidden="true">
                  <FileText />
                </div>
                <div class="report-card-main">
                  <div class="report-card-title-row">
                    <strong class="report-card-title">
                      <span>雷电风险预警报告</span>
                      <span v-if="reportCardFrameId(t, i) != null" class="report-frame-tag">
                        帧 #{{ reportCardFrameId(t, i) }}
                      </span>
                    </strong>
                    <span
                      v-if="isTurnReportStreaming(t, i) && streamingReport"
                      class="report-card-status is-live"
                    >
                      ● 正在流式生成：第 {{ streamingReport.index }}/5 章
                      {{ streamingReport.section }}…
                    </span>
                    <span v-else class="report-card-status">
                      已在右侧预览舱就绪
                    </span>
                  </div>
                  <p class="report-card-sub">{{ reportCardSubtitle(t, i) }}</p>
                </div>

                <div class="report-card-actions">
                  <button
                    type="button"
                    class="report-open-btn"
                    :disabled="pending && !t.report && !isTurnReportStreaming(t, i)"
                    @click="emit('previewReport', t)"
                  >
                    <FileText aria-hidden="true" />
                    <span>{{
                      isReportCurrentlyActive(t) ? '正在右侧预览' : '在右侧预览报告'
                    }}</span>
                  </button>
                  <button
                    v-if="t.report"
                    type="button"
                    class="report-dl-mini"
                    aria-label="下载报告 Markdown 文件"
                    @click="emit('downloadReport', t.report)"
                  >
                    <Download aria-hidden="true" />
                    <span>.md</span>
                  </button>
                </div>
              </div>

              <!-- Follow-Up Suggestion Chips (Always finish the AI turn after answer & artifact card) -->
              <div
                v-if="t.answer?.suggestions?.length"
                class="suggestion-chips"
                aria-label="追问建议"
              >
                <button
                  v-for="(chip, ci) in t.answer.suggestions"
                  :key="ci"
                  type="button"
                  class="suggestion-chip"
                  :class="{ 'with-context': chip.attach_context }"
                  :disabled="pending || !enabled"
                  @click="emit('applySuggestion', chip)"
                >
                  {{ chip.label }}
                </button>
              </div>

              <!-- Error & Retry Alert -->
              <p v-if="t.error" role="alert" class="wb-turn-alert">
                <span>{{ t.error }}</span>
                <button
                  v-if="t.retry"
                  type="button"
                  :disabled="pending"
                  @click="emit('retry', t)"
                >
                  按原请求重试
                </button>
              </p>
            </div>
          </div>
        </article>

        <p v-if="pending && !hasActiveLiveChain" role="status" class="wb-pending-status">
          正在查询研判依据…
        </p>
      </div>
    </div>

    <!-- Floating Gemini Composer Capsule directly over #F9FCFB canvas -->
    <div class="wb-composer-dock">
      <div class="wb-composer-wrap">
        <p v-if="notice" role="status" class="assistant-alert">{{ notice }}</p>
        <template v-if="!reports && !memoryOpen">
          <div class="gemini-composer chatInput">
            <label for="wb-prompt-input" class="visually-hidden">输入研判问题</label>
            <textarea
              id="wb-prompt-input"
              rows="1"
              :value="input"
              :disabled="!enabled"
              maxlength="4000"
              placeholder="输入你的研判问题…"
              @input="emit('update:input', ($event.target as HTMLTextAreaElement).value)"
              @keydown.enter.exact.prevent="!$event.isComposing && emit('send')"
            ></textarea>

            <div class="composer-toolbar chatOptions">
              <div class="composer-tools-left">
                <label class="composer-chip" :class="{ 'is-checked': context }">
                  <input
                    type="checkbox"
                    :checked="context"
                    :disabled="!enabled || !canShare"
                    @change="emit('update:context', ($event.target as HTMLInputElement).checked)"
                  />
                  <span>带入页面条件</span>
                </label>

                <label class="composer-chip composer-topn">
                  <span>全域前</span>
                  <select
                    aria-label="报告重点线路条数"
                    :value="topN"
                    :disabled="!canCreate"
                    @change="emit('update:topN', Number(($event.target as HTMLSelectElement).value))"
                  >
                    <option v-for="n in 10" :key="n" :value="n">{{ n }}</option>
                  </select>
                  <span>条</span>
                </label>
              </div>

              <div class="composer-tools-right">
                <button
                  type="button"
                  class="wb-gen-report-btn"
                  :disabled="!canCreate || pending || !canReport"
                  @click="emit('createReport')"
                >
                  <FileText aria-hidden="true" />
                  <span>生成当前报告</span>
                </button>

                <button
                  type="button"
                  class="composer-send-btn"
                  aria-label="发送"
                  :disabled="!input.trim() || pending || !enabled"
                  @click="emit('send')"
                >
                  <Send aria-hidden="true" />
                </button>
              </div>
            </div>
          </div>
        </template>
        <p class="safety">
          <ShieldCheck aria-hidden="true" />
          <span>2 km 格点分析仅供教学，不作单塔定位或作业决策。</span>
        </p>
      </div>
    </div>
  </div>
</template>
