<script setup lang="ts">
import {
  X,
  Send,
  RotateCcw,
  Sparkles,
  Download,
  FileText,
  ShieldCheck,
  MapPin,
  History,
} from 'lucide-vue-next'
import type { Chat, Report } from './api'
import type { Selection } from './data'
import { useAssistant, describe, type AssistantProps } from './useAssistant'
import ToolEvidence from './ToolEvidence.vue'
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
} = useAssistant(
  props,
  (target, signal) => emit('locate', target, signal),
  () => emit('stale'),
)
function locate(chat:Chat) {
  locateAnswer(chat)
  emit('close')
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
  <Transition name="fade">
    <div v-if="open" class="shade" @click.self="emit('close')">
      <aside class="chat" role="dialog" aria-label="智能研判">
        <div class="row">
          <h2><Sparkles />智能研判</h2>
          <div class="flex">
            <button
              v-if="canList && sessionUsed"
              :disabled="pending"
              @click="reports ? (reports = undefined) : historyPage('reports')"
            >
              <History />{{ reports ? '返回问答' : '历史报告' }}
            </button>
            <button @click="reset"><RotateCcw />新会话</button>
            <button aria-label="关闭研判" @click="emit('close')"><X /></button>
          </div>
        </div>
        <div v-if="reports" class="messages report-list">
          <p>本会话的报告 · 共 {{ reports.total }} 份</p>
          <button
            v-for="item in reports.items"
            :key="item.report_id"
            :disabled="pending"
            @click="openReport(item.report_id, item.version)"
          >
            <b>{{ describe(item.frame_time, item.product, item.head) }}</b>
            <small
              >{{ item.created_at }} · {{ item.version
              }}{{ item.version !== meta?.version ? ' · 历史版本' : '' }}</small
            >
          </button>
          <div class="row" v-if="reports.total > 5">
            <button
              :disabled="
                pending || reports.total - reports.items.length === 0 || reports.next_offset === 5
              "
              @click="
                historyPage(
                  'reports',
                  (reports.next_offset ?? reports.total) - reports.items.length - 5,
                )
              "
            >
              上一页
            </button>
            <button
              :disabled="pending || reports.next_offset == null"
              @click="historyPage('reports', reports.next_offset ?? 0)"
            >
              下一页
            </button>
          </div>
        </div>
        <div v-else class="messages" ref="list">
          <div v-if="!turns.length" class="welcome">
            <Sparkles class="heroicon" />
            <h3>雷电研判助手</h3>
            <p>
              {{
                enabled
                  ? meta!.planner === 'llm'
                    ? '已连接模型与研判工具'
                    : '已连接规则规划器'
                  : '当前未连接智能体服务'
              }}
            </p>
            <p v-if="!enabled">
              {{
                canCreate && canReport ? '仍可按当前页面生成报告。' : '实况数据仍可在地图中查看。'
              }}
            </p>
            <button
              v-if="canRead && sessionUsed"
              :disabled="pending"
              @click="historyPage('messages')"
            >
              查看本会话的历史问答
            </button>
            <template v-if="enabled">
              <button
                v-for="t in [
                  '查询起报前一小时的落雷情况',
                  '哪些线路需要重点值守？',
                  '有哪些防雷措施建议？',
                ]"
                :key="t"
                @click="input = t"
              >
                {{ t }}
              </button>
            </template>
          </div>
          <article v-for="(t, i) in turns" :key="sid + '-' + i">
            <div class="question">{{ t.question }}</div>
            <div v-if="t.answer" class="answer">
              <small
                >{{ t.answer.planner === 'llm' ? '模型研判' : '规则验证' }} · {{ t.answer.version
                }}{{ t.answer.version !== meta?.version ? ' · 历史版本' : '' }}</small
              >
              <div>{{ t.answer.answer }}</div>
              <template v-if="t.answer.selection">
                <p class="location">
                  {{
                    describe(
                      t.answer.selection.frame_time,
                      t.answer.selection.product,
                      t.answer.selection.head,
                      t.answer.selection.line_id,
                    )
                  }}
                </p>
                <div class="turn-actions" v-if="t.answer.version === meta?.version">
                  <button
                    :disabled="!available"
                    @click="locate(t.answer)"
                  >
                    <MapPin />定位到本次回答
                  </button>
                  <button
                    v-if="canCreate && !t.answer.report_id"
                    :disabled="pending"
                    @click="createReport(t.answer)"
                  >
                    <FileText />按本次回答生成全域报告
                  </button>
                </div>
              </template>
              <ToolEvidence
                :session="sid"
                :answer="t.answer"
                :current="meta?.version"
                @stale="emit('stale')"
              />
              <button
                v-if="t.answer.report_id && !t.report"
                :disabled="pending"
                @click="openReport(t.answer.report_id, t.answer.version, t)"
              >
                读取报告原文
              </button>
            </div>
            <div v-if="t.report" class="answer">
              <small
                >{{ describe(t.report.frame_time, t.report.product, t.report.head) }} ·
                {{ t.report.version
                }}{{ t.report.version !== meta?.version ? ' · 历史版本' : '' }}</small
              >
              <button @click="save(t.report)"><Download />保存报告</button>
              <pre>{{ t.report.markdown }}</pre>
              <ToolEvidence
                :session="sid"
                :report="t.report"
                :current="meta?.version"
                @stale="emit('stale')"
              />
            </div>
            <p v-if="t.error" role="alert">
              {{ t.error }}
              <button v-if="t.retry" :disabled="pending" @click="execute(t)">按原请求重试</button>
            </p>
          </article>
          <p v-if="pending" role="status">正在查询研判依据…</p>
        </div>
        <p v-if="notice" role="status" class="assistant-alert">{{ notice }}</p>
        <template v-if="!reports">
          <p v-if="!offline" class="scope">
            {{
              history
                ? line
                  ? '历史筛选只带入线路 ' + line + '，请另述时段。'
                  : '历史筛选未带入，请在问题中说明时段。'
                : '当前页面　' + pageTitle
            }}
          </p>
          <div class="row chatOptions">
            <label
              ><input
                type="checkbox"
                v-model="context"
                :disabled="!enabled || !canShare"
              />带入页面条件</label
            >
            <label
              >全域前<select
                aria-label="报告重点线路条数"
                v-model.number="topN"
                :disabled="!canCreate"
              >
                <option v-for="n in 10" :value="n">{{ n }}</option></select
              >条</label
            >
            <button :disabled="!canCreate || pending || !canReport" @click="createReport()">
              <FileText />生成当前报告
            </button>
          </div>
          <div class="chatInput">
            <textarea
              v-model="input"
              :disabled="!enabled"
              maxlength="4000"
              placeholder="输入你的研判问题…"
              @keydown.enter.exact.prevent="!$event.isComposing && send()"
            ></textarea>
            <button
              aria-label="发送"
              @click="send"
              :disabled="!input.trim() || pending || !enabled"
            >
              <Send />
            </button>
          </div>
        </template>
        <p class="safety"><ShieldCheck />2 km 格点分析仅供教学，不作单塔定位或作业决策。</p>
      </aside>
    </div>
  </Transition>
</template>
<style>
.chat .scope,
.chat .location,
.chat .assistant-alert,
.chat .answer small {
  display: block;
  margin: 6px 0;
  font-size: 14px;
  color: var(--muted);
  line-height: 1.6;
}
.chat .scope {
  padding: 10px 0 3px;
  border-top: 1px solid var(--line);
}
.chat .answer small {
  margin-top: 0;
}
.chat .turn-actions {
  display: flex;
  gap: 14px;
  flex-wrap: wrap;
}
.chat .turn-actions button,
.chat .answer button,
.chat [role='alert'] button {
  color: var(--blue);
  font-size: 15px;
}
.chat .turn-actions svg {
  width: 17px;
  height: 17px;
}
.chat .evidence {
  color: var(--blue);
  white-space: normal;
}
.chat .tool-step,
.chat .source-detail {
  margin-top: 12px;
  border-top: 1px solid var(--line);
  padding-top: 10px;
}
.chat .evidence p,
.chat .evidence b {
  font-size: 15px;
  margin: 3px 0;
  white-space: pre-wrap;
  cursor: text;
}
.chat [role='alert'],
.chat .assistant-alert {
  color: #994019;
  overflow-wrap: anywhere;
}
.chat .report-list > button {
  display: block;
  width: 100%;
  text-align: left;
  padding: 15px 0;
  border-bottom: 1px solid var(--line);
}
.chat .report-list small {
  display: block;
  margin-top: 6px;
  color: var(--muted);
}
.chat .report-list .row {
  margin-top: 20px;
}
.chat .chatOptions select {
  color: var(--blue);
  border-bottom: 1px solid var(--line);
}
.chat .chatInput:focus-within {
  border-color: var(--blue);
}
</style>
