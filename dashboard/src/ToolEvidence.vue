<script setup lang="ts">
import { computed, ref } from 'vue'
import type { Evidence, Trace, Chat, Regulation, Report } from './api'
import { api, explain, ApiError } from './data'
type Source = Evidence & {
  call_id?: string
  result_summary?: string
  reg_ids?: string[]
  regulations?: Pick<Regulation, 'reg_id' | 'title' | 'code'>[]
}
const props = defineProps<{
  session: string
  answer?: Chat
  report?: Report
  current?: string
}>()
const emit = defineEmits<{ stale: [] }>()
const trace = ref<Trace>()
const error = ref('')
const busy = ref(false)
const regulations = ref<Record<string, Regulation>>({})
const regError = ref<Record<string, string>>({})
const traceId = computed(() => props.answer?.trace_id ?? props.report?.trace_id)
const entries = computed<Source[]>(() => props.report?.evidence ?? trace.value?.evidence ?? [])
function regIds(e: Source) {
  return [...new Set([...(e.reg_ids ?? []), ...(e.regulations ?? []).map((r) => r.reg_id)])]
}
async function load() {
  if (!traceId.value || busy.value || trace.value) return
  busy.value = true
  error.value = ''
  try {
    const data = await api<Trace>(
      'traces/' + encodeURIComponent(traceId.value),
      {},
      { headers: { 'X-Session-Id': props.session } },
    )
    if (
      data.trace_id !== traceId.value ||
      data.version !== (props.answer?.version ?? props.report?.version)
    )
      throw new Error('轨迹与回答版本不一致')
    trace.value = data
  } catch (e) {
    error.value = explain(e)
  } finally {
    busy.value = false
  }
}
async function regulation(id: string, version?: string) {
  if (regulations.value[id] || version !== props.current) return
  regError.value[id] = ''
  try {
    const reg = await api<Regulation>('regulations/' + encodeURIComponent(id), {
      expected_version: version,
    })
    if (reg.version !== version || reg.reg_id !== id) throw new Error('规程与证据不匹配')
    regulations.value[id] = reg
  } catch (e) {
    regError.value[id] = explain(e)
    if (e instanceof ApiError && e.versionChanged) emit('stale')
  }
}
</script>
<template>
  <details
    v-if="traceId || entries.length"
    class="evidence"
    @toggle="($event.target as HTMLDetailsElement).open && load()"
  >
    <summary>{{ report ? '查看报告证据与轨迹' : '查看工具与依据' }}</summary>
    <p
      v-if="answer"
      v-for="(m, i) in [...answer.plan, ...answer.steps, ...answer.sources]"
      :key="i"
    >
      {{ m }}
    </p>
    <p v-if="busy">正在读取工具明细…</p>
    <p v-if="error" role="alert">{{ error }} <button @click="load">重试</button></p>
    <div v-for="(s, i) in trace?.steps" :key="i" class="tool-step">
      <b>{{ s.iteration }}. {{ s.tool }} · {{ s.elapsed_ms }} ms</b>
      <p>{{ s.query_summary }}</p>
      <p>{{ s.summary }}</p>
      <p v-if="!s.ok" role="alert">{{ s.error || '未查询到可用结果' }}</p>
      <p>{{ s.sources.join('、') }}</p>
    </div>
    <details v-for="e in entries" :key="e.id" class="source-detail">
      <summary>{{ e.id }} · {{ e.source }}</summary>
      <p>{{ e.tool }}　{{ e.version }}　{{ e.model_version }}</p>
      <p>{{ e.query_summary }}</p>
      <p>{{ e.result_summary }}</p>
      <details
        v-for="id in regIds(e)"
        :key="id"
        @toggle="
          ($event.target as HTMLDetailsElement).open &&
          regulation(id, e.version ?? report?.version ?? answer?.version)
        "
      >
        <summary>
          {{ id }}　{{ e.regulations?.find((r) => r.reg_id === id)?.title || '查看规程索引' }}
        </summary>
        <template v-if="regulations[id]">
          <p>{{ regulations[id].code }}　{{ regulations[id].title }}</p>
          <p>{{ regulations[id].relevant_content }}</p>
          <p>{{ regulations[id].citation }}</p>
        </template>
        <p v-else-if="(e.version ?? report?.version ?? answer?.version) !== current">
          历史证据，保留原报告所列出处。
        </p>
        <p v-else>{{ regError[id] || '正在读取规程…' }}</p>
      </details>
    </details>
  </details>
</template>
