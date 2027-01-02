<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import type { Evidence, Trace, Chat, Regulation, Report } from './api'
import { api, explain, ApiError } from './data'
import { formatAgentRole, isPeerAgent } from './markdown'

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
  focusCite?: { cite: string; seq: number } | null
}>()
const emit = defineEmits<{ stale: [] }>()

const rootEl = ref<HTMLDetailsElement>()
const trace = ref<Trace>()
const error = ref('')
const busy = ref(false)
const regulations = ref<Record<string, Regulation>>({})
const regError = ref<Record<string, string>>({})
const highlightedId = ref('')
const highlightedReg = ref('')

const traceId = computed(() => props.answer?.trace_id ?? props.report?.trace_id)
const entries = computed<Source[]>(() => props.report?.evidence ?? trace.value?.evidence ?? [])

watch(
  [traceId, () => props.report?.report_id],
  () => {
    trace.value = undefined
    error.value = ''
    busy.value = false
    highlightedId.value = ''
    highlightedReg.value = ''
    if (rootEl.value?.open) {
      void load()
    }
  },
)

function regIds(e: Source) {
  return [...new Set([...(e.reg_ids ?? []), ...(e.regulations ?? []).map((r) => r.reg_id)])]
}

async function load() {
  if (!traceId.value || busy.value || trace.value) return
  const expectedTraceId = traceId.value
  const expectedVersion = props.answer?.version ?? props.report?.version
  busy.value = true
  error.value = ''
  try {
    const data = await api<Trace>(
      'traces/' + encodeURIComponent(expectedTraceId),
      {},
      { headers: { 'X-Session-Id': props.session } },
    )
    if (data.trace_id !== expectedTraceId || (expectedVersion && data.version !== expectedVersion))
      throw new Error('轨迹与回答版本不一致')
    if (traceId.value === expectedTraceId) {
      trace.value = data
    }
  } catch (e) {
    if (traceId.value === expectedTraceId) {
      error.value = explain(e)
    }
  } finally {
    if (traceId.value === expectedTraceId) {
      busy.value = false
    }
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

function findTargetEntry(cite: string): Source | undefined {
  const list = entries.value
  if (!list.length) return undefined
  if (cite.startsWith('E')) {
    return list.find((e) => e.id === cite)
  }
  if (cite.startsWith('R')) {
    return (
      list.find((e) => regIds(e).includes(cite)) ??
      list.find(
        (e) =>
          e.result_summary?.includes(cite) ||
          e.query_summary?.includes(cite) ||
          e.source?.includes(cite),
      )
    )
  }
  if (cite.startsWith('M')) {
    return (
      list.find(
        (e) =>
          e.result_summary?.includes(cite) ||
          e.query_summary?.includes(cite) ||
          e.source?.includes(cite),
      ) ??
      list.find((e) => e.tool.includes('measure')) ??
      list[0]
    )
  }
  return undefined
}

watch(
  () => props.focusCite?.seq,
  async (seq) => {
    const cite = props.focusCite?.cite
    if (!seq || !cite) return
    if (rootEl.value) rootEl.value.open = true
    if (!entries.value.length || !trace.value) await load()
    await nextTick()
    const entry = findTargetEntry(cite)
    if (!entry) return
    highlightedId.value = entry.id
    highlightedReg.value = cite.startsWith('R') ? cite : ''
    await nextTick()
    const card = rootEl.value?.querySelector<HTMLDetailsElement>(
      `details.source-detail[data-evidence-id="${entry.id}"]`,
    )
    if (card) {
      card.open = true
      if (cite.startsWith('R') && regIds(entry).includes(cite)) {
        const regEl = card.querySelector<HTMLDetailsElement>(`details[data-reg-id="${cite}"]`)
        if (regEl) regEl.open = true
        await regulation(cite, entry.version ?? props.report?.version ?? props.answer?.version)
      }
      card.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' })
    }
  },
)
</script>
<template>
  <details
    v-if="traceId || entries.length"
    ref="rootEl"
    class="evidence"
    @toggle="($event.target as HTMLDetailsElement).open && load()"
  >
    <summary>{{ report ? '查看报告证据与轨迹' : '查看工具与依据' }}</summary>
    <div class="evidence-body">
      <p
        v-if="answer"
        v-for="(m, i) in [...answer.plan, ...answer.steps, ...answer.sources]"
        :key="i"
      >
        {{ m }}
      </p>
      <p v-if="busy">正在读取工具明细…</p>
      <p v-if="error" role="alert">{{ error }} <button type="button" @click="load">重试</button></p>
      <div v-for="(s, i) in trace?.steps" :key="i" class="tool-step">
        <div class="tool-step-head">
          <span v-if="s.agent" class="agent-badge" :class="{ peer: isPeerAgent(s.agent) }">
            {{ formatAgentRole(s.agent) }}
          </span>
          <b>{{ s.iteration }}. {{ s.tool }} · {{ s.elapsed_ms }} ms</b>
        </div>
        <p>{{ s.query_summary }}</p>
        <p>{{ s.summary }}</p>
        <p v-if="!s.ok" role="alert">{{ s.error || '未查询到可用结果' }}</p>
        <p>{{ s.sources.join('、') }}</p>
      </div>
      <details
        v-for="e in entries"
        :key="e.id"
        class="source-detail"
        :class="{ 'is-highlighted': highlightedId === e.id }"
        :data-evidence-id="e.id"
      >
        <summary>{{ e.id }} · {{ e.source }}</summary>
        <p>{{ e.tool }}　{{ e.version }}　{{ e.model_version }}</p>
        <p>{{ e.query_summary }}</p>
        <p>{{ e.result_summary }}</p>
        <details
          v-for="id in regIds(e)"
          :key="id"
          :data-reg-id="id"
          :class="{ 'is-highlighted': highlightedReg === id }"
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
    </div>
  </details>
</template>
