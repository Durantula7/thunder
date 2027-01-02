<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue'
import {
  FileText,
  Download,
  Copy,
  Check,
  Printer,
  X,
  ShieldCheck,
} from 'lucide-vue-next'
import type { Meta, Report, ReportRef } from './api'
import { describe, type StreamingReportState } from './useAssistant'
import { escapeHtml, renderSafeMarkdown } from './markdown'
import ToolEvidence from './ToolEvidence.vue'
import { headText, products } from './data'

const props = defineProps<{
  open: boolean
  sid: string
  meta?: Meta
  activeReport: Report | null
  streamingReport: StreamingReportState | null
  sessionReports: ReportRef[]
  viewMode: 'dossier' | 'source'
  pending: boolean
}>()

const emit = defineEmits<{
  close: []
  'update:viewMode': [mode: 'dossier' | 'source']
  selectReport: [reportId: string, version: string]
  download: [report: Report]
  stale: []
}>()

const copied = ref(false)
let copyTimer: ReturnType<typeof setTimeout> | undefined
const focusCite = ref<{ cite: string; seq: number } | null>(null)
let citeSeq = 0

onBeforeUnmount(() => clearTimeout(copyTimer))

const displayMarkdown = computed(() => {
  if (props.streamingReport) return props.streamingReport.markdown
  return props.activeReport?.markdown ?? ''
})

const headerMeta = computed(() => {
  if (props.streamingReport?.meta) {
    return {
      frame_id: props.streamingReport.meta.frame_id,
      frame_time: props.streamingReport.meta.frame_time ?? '',
      product: props.streamingReport.meta.product ?? 'near',
      head: props.streamingReport.meta.head ?? 0,
      version: props.streamingReport.meta.version ?? props.meta?.version ?? '',
      model_version: props.streamingReport.meta.model_version ?? '',
      report_id: props.streamingReport.meta.report_id ?? '',
    }
  }
  if (props.activeReport) {
    return {
      frame_id: props.activeReport.frame_id,
      frame_time: props.activeReport.frame_time,
      product: props.activeReport.product,
      head: props.activeReport.head,
      version: props.activeReport.version,
      model_version: props.activeReport.model_version,
      report_id: props.activeReport.report_id ?? '',
    }
  }
  return null
})

const isHistoricalVersion = computed(
  () =>
    Boolean(
      headerMeta.value?.version &&
        props.meta?.version &&
        headerMeta.value.version !== props.meta.version,
    ),
)

const reportOptions = computed<ReportRef[]>(() => {
  const list = [...props.sessionReports]
  if (
    props.activeReport?.report_id &&
    !list.some((r) => r.report_id === props.activeReport?.report_id)
  ) {
    list.unshift({
      version: props.activeReport.version,
      report_id: props.activeReport.report_id,
      created_at: props.activeReport.created_at ?? props.activeReport.frame_time,
      frame_time: props.activeReport.frame_time,
      frame_id: props.activeReport.frame_id,
      product: props.activeReport.product,
      head: props.activeReport.head,
      model_version: props.activeReport.model_version,
    })
  }
  return list
})

function onSwitchReport(e: Event) {
  const id = (e.target as HTMLSelectElement).value
  const target = reportOptions.value.find((r) => r.report_id === id)
  if (target) {
    emit('selectReport', target.report_id, target.version)
  }
}

function onDossierClick(event: MouseEvent) {
  const btn = (event.target as HTMLElement | null)?.closest?.('.cite-pill') as HTMLElement | null
  const cite = btn?.dataset?.cite
  if (!cite) return
  event.preventDefault()
  focusCite.value = { cite, seq: ++citeSeq }
}

async function copyMarkdown() {
  const text = displayMarkdown.value
  if (!text) return
  try {
    await navigator.clipboard.writeText(text)
  } catch {
    const ta = document.createElement('textarea')
    ta.value = text
    ta.style.position = 'fixed'
    ta.style.opacity = '0'
    document.body.appendChild(ta)
    ta.select()
    document.execCommand('copy')
    document.body.removeChild(ta)
  }
  copied.value = true
  clearTimeout(copyTimer)
  copyTimer = setTimeout(() => {
    copied.value = false
  }, 1800)
}

function saveReport() {
  if (props.activeReport && !props.streamingReport) {
    emit('download', props.activeReport)
    return
  }
  const text = displayMarkdown.value
  if (!text) return
  const fid = headerMeta.value?.frame_id ?? 'stream'
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/markdown;charset=utf-8' }))
  a.download = `雷电风险报告-${fid}.md`
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 500)
}

function printReport() {
  const text = displayMarkdown.value
  if (!text) return
  const htmlBody = renderSafeMarkdown(text, { dossier: true })
  const titleText = escapeHtml(
    headerMeta.value?.frame_time
      ? `雷电风险预警报告 · ${headerMeta.value.frame_time.replace('T', ' ').slice(0, 16)}`
      : '雷电风险预警报告',
  )
  const popup = window.open('', '_blank', 'width=960,height=820')
  if (!popup) {
    window.print()
    return
  }
  popup.document.write(`<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>${titleText}</title>
<style>
  body { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; color: #163c41; margin: 32px 44px; line-height: 1.7; }
  .dossier-doc-head { text-align: center; border-bottom: 3px double #006d63; padding-bottom: 14px; margin-bottom: 20px; }
  .dossier-kicker { display: block; font-size: 12px; letter-spacing: 2px; color: #006d63; font-weight: 700; }
  .dossier-doc-title { margin: 6px 0 0; font-size: 24px; color: #0f3538; }
  h2 { font-size: 17px; color: #0f3538; border-left: 4px solid #006d63; padding-left: 10px; margin: 20px 0 10px; }
  table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }
  th, td { border: 1px solid #cfe0dd; padding: 7px 10px; }
  th { background: #e8f3f0; }
  .cite-pill { border: 1px solid #9fd2c6; background: #eaf5f2; border-radius: 99px; padding: 0 6px; font-size: 12px; color: #00695c; }
  .risk-pill { padding: 2px 8px; border-radius: 99px; font-weight: 700; font-size: 12px; }
  .risk-red { background: #fdecea; color: #c03528; }
  .risk-orange { background: #fef3e6; color: #be5a08; }
  .risk-yellow { background: #fdf8e1; color: #8c6605; }
  .risk-blue { background: #eaf3fb; color: #1c6394; }
</style>
</head>
<body>${htmlBody}</body>
</html>`)
  popup.document.close()
  popup.focus()
  popup.print()
}
</script>

<template>
  <div
    class="wb-report-pane gemini-report-tray"
    :class="{ 'is-open': open }"
    :inert="!open ? true : undefined"
    :aria-hidden="!open ? 'true' : undefined"
  >
    <div class="rp-shell">
      <div class="rp-chrome">
        <div class="rp-top-row">
          <div class="rp-doc-identity">
            <span class="rp-doc-icon" aria-hidden="true">
              <FileText />
            </span>
            <div class="rp-doc-titles">
              <div class="rp-title-line">
                <strong>雷电风险预警报告</strong>
                <span v-if="headerMeta?.frame_id != null" class="rp-badge-frame">
                  帧 #{{ headerMeta.frame_id }}
                </span>
                <span v-if="headerMeta?.version" class="rp-badge-ver">
                  {{ headerMeta.version }}
                </span>
                <span v-if="isHistoricalVersion" class="rp-badge-stale">历史版本</span>
              </div>
              <small v-if="headerMeta?.frame_time" class="rp-subtitle">
                {{
                  describe(
                    headerMeta.frame_time,
                    headerMeta.product,
                    headerMeta.head,
                  )
                }}
              </small>
            </div>
          </div>

          <div class="rp-top-right">
            <span
              v-if="streamingReport"
              class="rp-stream-pill"
              role="status"
              aria-live="polite"
            >
              <i class="rp-live-dot" aria-hidden="true"></i>
              <span>
                正在流式生成：第 {{ streamingReport.index || 1 }}/{{
                  streamingReport.total || 5
                }}
                章 {{ streamingReport.section || '概况' }}…
              </span>
            </span>

            <button
              type="button"
              class="rp-close-btn"
              aria-label="收起预览舱"
              @click="emit('close')"
            >
              <span>收起预览舱</span>
              <X aria-hidden="true" />
            </button>
          </div>
        </div>

        <!-- Streaming 5-section progress bar -->
        <div v-if="streamingReport" class="rp-progress-track" aria-hidden="true">
          <div
            class="rp-progress-fill"
            :style="{
              width:
                Math.min(
                  100,
                  Math.max(12, ((streamingReport.index || 1) / (streamingReport.total || 5)) * 100),
                ) + '%',
            }"
          ></div>
        </div>

        <div class="rp-toolbar">
          <div class="rp-toolbar-left">
            <template v-if="reportOptions.length > 0">
              <label for="rp-session-report-select" class="visually-hidden">
                切换本会话报告
              </label>
              <select
                id="rp-session-report-select"
                aria-label="切换本会话报告"
                class="rp-report-select"
                :value="activeReport?.report_id || reportOptions[0]?.report_id || ''"
                :disabled="Boolean(streamingReport) || pending"
                @change="onSwitchReport"
              >
                <option
                  v-for="opt in reportOptions"
                  :key="opt.report_id"
                  :value="opt.report_id"
                >
                  #{{ opt.frame_id }} ·
                  {{ opt.frame_time.replace('T', ' ').slice(5, 16) }} ·
                  {{ products[opt.product] ?? opt.product }} ({{ opt.version }})
                </option>
              </select>
            </template>

            <div class="rp-tablist" role="tablist" aria-label="报告视图模式">
              <button
                id="rp-tab-dossier"
                type="button"
                role="tab"
                class="rp-tab"
                :aria-selected="viewMode === 'dossier'"
                @click="emit('update:viewMode', 'dossier')"
              >
                公文排版
              </button>
              <button
                id="rp-tab-source"
                type="button"
                role="tab"
                class="rp-tab"
                :aria-selected="viewMode === 'source'"
                @click="emit('update:viewMode', 'source')"
              >
                Markdown 源码
              </button>
            </div>
          </div>

          <div class="rp-toolbar-actions">
            <button
              type="button"
              class="rp-tool-btn"
              :disabled="!displayMarkdown"
              @click="copyMarkdown"
            >
              <Check v-if="copied" aria-hidden="true" />
              <Copy v-else aria-hidden="true" />
              <span>{{ copied ? '已复制' : '复制全文' }}</span>
            </button>
            <button
              type="button"
              class="rp-tool-btn is-primary"
              :disabled="!displayMarkdown || Boolean(streamingReport)"
              @click="saveReport"
            >
              <Download aria-hidden="true" />
              <span>保存报告</span>
            </button>
            <button
              type="button"
              class="rp-tool-btn"
              :disabled="!displayMarkdown || Boolean(streamingReport)"
              @click="printReport"
            >
              <Printer aria-hidden="true" />
              <span>打印 / 导出</span>
            </button>
          </div>
        </div>
      </div>

      <!-- Paper Sheet Canvas -->
      <div class="rp-canvas-scroll">
        <div
          v-if="viewMode === 'dossier'"
          role="tabpanel"
          aria-labelledby="rp-tab-dossier"
          class="rp-tabpanel"
        >
          <div v-if="displayMarkdown || streamingReport" class="rp-paper-sheet">
            <div v-if="headerMeta" class="rp-ledger-strip">
              <div>
                <span>起报时刻</span>
                <strong>{{
                  headerMeta.frame_time
                    ? headerMeta.frame_time.replace('T', ' ').slice(0, 16)
                    : '—'
                }}</strong>
              </div>
              <div>
                <span>预测产品 / 预报头</span>
                <strong>
                  {{ products[headerMeta.product] ?? headerMeta.product }} ·
                  {{ headText(headerMeta.product, headerMeta.head) }}
                </strong>
              </div>
              <div>
                <span>数据版本</span>
                <strong>{{ headerMeta.version || '—' }}</strong>
              </div>
              <div>
                <span>模型版本</span>
                <strong>{{ headerMeta.model_version || '校准概率场' }}</strong>
              </div>
            </div>

            <div
              class="md-body dossier-md"
              v-html="renderSafeMarkdown(displayMarkdown, { dossier: true })"
              @click="onDossierClick"
            ></div>

            <div v-if="streamingReport" class="rp-streaming-tail">
              <span class="rp-tail-bar"></span>
              <small>
                正在核验并写入第 {{ streamingReport.index || 1 }}/{{
                  streamingReport.total || 5
                }}
                章（{{ streamingReport.section || '取证中' }}）…
              </small>
            </div>

            <div v-if="activeReport && !streamingReport" class="rp-evidence-footer">
              <div class="rp-seal-line">
                <ShieldCheck aria-hidden="true" />
                <span>五段证据链闭环核验 · 点击正文角标或展开下方轨迹核查原始依据</span>
              </div>
              <ToolEvidence
                :session="sid"
                :report="activeReport"
                :current="meta?.version"
                :focus-cite="focusCite"
                @stale="emit('stale')"
              />
            </div>
          </div>

          <div v-else class="rp-empty-sheet">
            <FileText aria-hidden="true" />
            <p>选择或生成预警报告后，在此实时预览五段式公文与证据轨迹。</p>
          </div>
        </div>

        <div
          v-else
          role="tabpanel"
          aria-labelledby="rp-tab-source"
          class="rp-tabpanel"
        >
          <div class="rp-source-sheet">
            <pre class="report-source-pre">{{ displayMarkdown }}</pre>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
