<script setup lang="ts">
import type { Chat, Report } from './api'
import type { Selection } from './data'
import {
  useAssistant,
  type AssistantProps,
  type AssistantTurn,
} from './useAssistant'
import SessionSidebar from './SessionSidebar.vue'
import ThreadSpine from './ThreadSpine.vue'
import ReportPreviewPane from './ReportPreviewPane.vue'

const props = defineProps<AssistantProps>()
const emit = defineEmits<{
  close: []
  locate: [target: Selection, signal: AbortSignal]
  stale: []
}>()

const {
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
  canCreate,
  canList,
  canRead,
  canMemories,
  canShare,
  pageTitle,
  reset,
  send,
  applySuggestion,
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
} = useAssistant(
  props,
  (target, signal) => emit('locate', target, signal),
  () => emit('stale'),
)

function locate(chat: Chat) {
  locateAnswer(chat)
  emit('close')
}

function previewTurnReport(turn: AssistantTurn) {
  if (turn.report) {
    showReportInPane(turn.report)
    return
  }
  if (turn.answer?.report_id) {
    void openReport(turn.answer.report_id, turn.answer.version, turn)
    return
  }
  if (streamingReport.value || activeReport.value) {
    reportPaneOpen.value = true
  }
}

function save(report: Report) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([report.markdown], { type: 'text/markdown;charset=utf-8' }))
  a.download = '雷电风险报告-' + report.frame_id + '.md'
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 500)
}
</script>

<template>
  <Transition name="wb-fade">
    <aside
      v-if="open"
      class="chat workbench gemini-workbench"
      :class="{
        'sidebar-collapsed': sidebarCollapsed,
        'report-open': reportPaneOpen,
      }"
      role="dialog"
      aria-label="智能研判"
    >
      <SessionSidebar
        v-model:collapsed="sidebarCollapsed"
        v-model:search="sessionSearch"
        :current-session-id="sid"
        :sessions="displayedSessions"
        :loading="sessionsLoading"
        :busy-id="sessionActionBusy"
        :pending="pending"
        :can-memories="canMemories"
        :memory-open="memoryOpen"
        :reference-date="time"
        @create="reset"
        @select="selectSession"
        @rename="renameSession"
        @toggle-pin="togglePinSession"
        @delete="deleteSession"
        @toggle-memories="memoryOpen ? closeMemories() : openMemories()"
      />

      <ThreadSpine
        :sid="sid"
        :meta="meta"
        :offline="offline"
        :history="history"
        :line="line"
        :available="available"
        :can-report="canReport"
        :enabled="enabled"
        :can-create="canCreate"
        :can-list="canList"
        :can-read="canRead"
        :can-memories="canMemories"
        :can-share="canShare"
        :session-used="sessionUsed"
        :page-title="pageTitle"
        :turns="turns"
        :pending="pending"
        :input="input"
        :context="context"
        :top-n="topN"
        :notice="notice"
        :reports="reports"
        :memories="memories"
        :memory-open="memoryOpen"
        :memory-busy="memoryBusy"
        :memory-deleting="memoryDeleting"
        :live-status="liveStatus"
        :live-timeline="liveTimeline"
        :live-steps="liveSteps"
        :live-thread-nodes="liveThreadNodes"
        :report-pane-open="reportPaneOpen"
        :has-any-report="hasAnyReport"
        :active-report="activeReport"
        :streaming-report="streamingReport"
        @close="emit('close')"
        @reset="reset"
        @send="send"
        @update:input="input = $event"
        @update:context="context = $event"
        @update:top-n="topN = $event"
        @apply-suggestion="applySuggestion"
        @open-memories="openMemories"
        @close-memories="closeMemories"
        @remove-memory="removeMemory"
        @toggle-reports="reports ? (reports = undefined) : historyPage('reports')"
        @history-page="(k, off) => historyPage(k, off)"
        @open-report="(id, ver, t) => openReport(id, ver, t)"
        @preview-report="previewTurnReport"
        @download-report="save"
        @toggle-report-pane="toggleReportPane"
        @create-report="(c) => createReport(c)"
        @locate="locate"
        @retry="execute"
        @stale="emit('stale')"
        @list-ref="(el) => (list = el)"
      />

      <ReportPreviewPane
        :open="reportPaneOpen"
        :sid="sid"
        :meta="meta"
        :active-report="activeReport"
        :streaming-report="streamingReport"
        :session-reports="sessionReports"
        :view-mode="reportViewMode"
        :pending="pending"
        @close="closeReportPane"
        @update:view-mode="reportViewMode = $event"
        @select-report="(id, ver) => openReport(id, ver)"
        @download="save"
        @stale="emit('stale')"
      />
    </aside>
  </Transition>
</template>
