<script setup lang="ts">
import { ref, nextTick, computed } from 'vue'
import { X, Send, RotateCcw, Sparkles, Download, FileText, ShieldCheck } from 'lucide-vue-next'
import type { Chat, Report, Trace, Meta } from './api'
import { api } from './data'
const props = defineProps<{
  open: boolean
  meta?: Meta
  offline: boolean
  line: string
  time: string
  product: string
  head: number
  canReport: boolean
}>()
const emit = defineEmits<{ close: [] }>()
const uid = () =>
  crypto.randomUUID?.() ??
  Array.from(crypto.getRandomValues(new Uint8Array(16)), (x) => x.toString(16).padStart(2, '0')).join('')
type Turn = { question: string; answer?: Chat; trace?: Trace; report?: Report; error?: string }
const sid = ref(uid()),
  turns = ref<Turn[]>([]),
  input = ref(''),
  pending = ref(false),
  context = ref(false)
const list = ref<HTMLElement>()
const enabled = computed(() => !!props.meta && !props.offline && props.meta.planner !== 'unavailable')
const contextValue = () => ({
  time: props.time,
  product: props.product,
  head: props.head,
  ...(props.line ? { line_id: props.line } : {}),
})
function scroll() {
  nextTick(() => {
    if (list.value) list.value.scrollTop = list.value.scrollHeight
  })
}
function reset() {
  turns.value = []
  sid.value = uid()
  pending.value = false
  input.value = ''
  context.value = false
}
const headers = () => ({ 'X-Session-Id': sid.value })
async function send(report = false) {
  if (!enabled.value || pending.value || (!report && !input.value.trim())) return
  const question = report ? '生成当前预警报告' : input.value.trim(),
    session = sid.value
  const turn = ref<Turn>({ question })
  turns.value.push(turn.value)
  pending.value = true
  input.value = ''
  scroll()
  const id = uid()
  try {
    const data = report
      ? { time: props.time, product: props.product, head: props.head, top_n: 5 }
      : {
          message: question,
          session_id: session,
          client_message_id: id,
          context: context.value ? contextValue() : undefined,
        }
    const opts = {
      method: 'POST',
      headers: { ...headers(), 'Content-Type': 'application/json', 'Idempotency-Key': id },
      body: JSON.stringify(data),
      signal: AbortSignal.timeout(60000),
    }
    const q = { expected_version: props.meta!.version }
    if (report) turn.value.report = await api<Report>('reports', q, opts)
    else {
      const result = await api<Chat>('chat', q, opts)
      if (session !== sid.value) return
      turn.value.answer = result
      if (result.report_id)
        turn.value.report = await api<Report>(
          'reports/' + encodeURIComponent(result.report_id),
          {},
          { headers: headers() },
        )
    }
  } catch (e) {
    turn.value.error = '请求未完成 · ' + (e as Error).message
  } finally {
    if (session === sid.value) {
      pending.value = false
      scroll()
    }
  }
}
async function trace(t: Turn) {
  if (!t.answer || t.trace) return
  try {
    t.trace = await api<Trace>(
      'traces/' + encodeURIComponent(t.answer.trace_id),
      {},
      { headers: headers() },
    )
  } catch {
    t.error = '未能读取工具明细'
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
  <Transition name="fade"
    ><div v-if="open" class="shade" @click.self="emit('close')">
      <aside class="chat" role="dialog" aria-label="智能研判">
        <div class="row">
          <h2><Sparkles />智能研判</h2>
          <div class="flex">
            <button @click="reset"><RotateCcw />新会话</button
            ><button aria-label="关闭研判" @click="emit('close')"><X /></button>
          </div>
        </div>
        <div class="messages" ref="list">
          <div class="welcome">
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
              接入研判服务后可查询落雷、分析线路风险和生成预警报告。实况数据仍可在地图中查看。
            </p>
            <template v-else-if="!turns.length">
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
          <article v-for="(t, i) in turns" :key="i">
            <div class="question">{{ t.question }}</div>
            <div v-if="t.answer" class="answer">
              {{ t.answer.answer }}
              <details @toggle="($event.target as HTMLDetailsElement).open && trace(t)">
                <summary>查看工具与依据</summary>
                <p v-for="m in [...t.answer.plan, ...t.answer.steps, ...t.answer.sources]" :key="m">
                  {{ m }}
                </p>
                <p v-for="s in t.trace?.steps">
                  {{ s.iteration }}. {{ s.tool }} · {{ s.elapsed_ms }} ms<br />{{ s.summary }}
                </p>
              </details>
            </div>
            <div v-if="t.report" class="answer">
              <button @click="save(t.report)"><Download />保存报告</button>
              <pre>{{ t.report.markdown }}</pre>
              <p v-for="e in t.report.evidence" :key="e.id">{{ e.id }} · {{ e.source }}</p>
            </div>
            <p v-if="t.error">{{ t.error }}</p>
          </article>
          <p v-if="pending">正在查询研判依据…</p>
        </div>
        <div class="row chatOptions">
          <label><input type="checkbox" v-model="context" :disabled="!enabled" /> 带入页面条件</label
          ><button :disabled="!enabled || pending || !canReport" @click="send(true)">
            <FileText />生成当前报告
          </button>
        </div>
        <p v-if="context">
          {{ time.replace('T', ' ') }}　{{ line || '全域' }}　{{ product }} / {{ head }}
        </p>
        <div class="chatInput">
          <textarea
            v-model="input"
            :disabled="!enabled"
            maxlength="4000"
            placeholder="输入你的研判问题…"
            @keydown.enter.exact.prevent="!$event.isComposing && send()"
          ></textarea>
          <button aria-label="发送" @click="send()" :disabled="!input.trim() || pending || !enabled">
            <Send />
          </button>
        </div>
        <p class="safety"><ShieldCheck />2 km 格点分析仅供教学，不作单塔定位或作业决策。</p>
      </aside>
    </div></Transition
  >
</template>
