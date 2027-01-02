<script setup lang="ts">
import { computed, nextTick, ref } from 'vue'
import {
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Search,
  Pin,
  Pencil,
  Trash2,
  FileText,
  Check,
  X,
  Database,
  MessageSquareText,
} from 'lucide-vue-next'
import type { SessionSummary } from './useAssistant'

const props = defineProps<{
  collapsed: boolean
  currentSessionId: string
  sessions: SessionSummary[]
  search: string
  loading: boolean
  busyId: string
  pending: boolean
  canMemories: boolean
  memoryOpen: boolean
  referenceDate?: string
}>()

const emit = defineEmits<{
  'update:collapsed': [value: boolean]
  'update:search': [value: string]
  create: []
  select: [sessionId: string, openReport: boolean]
  rename: [sessionId: string, title: string]
  togglePin: [sessionId: string]
  delete: [sessionId: string]
  toggleMemories: []
}>()

const editingId = ref('')
const draftTitle = ref('')
const renameInputEl = ref<HTMLInputElement | HTMLInputElement[] | null>(null)

function focusRenameInput() {
  nextTick(() => {
    const raw = renameInputEl.value
    const el = Array.isArray(raw) ? raw[0] : raw
    if (el) {
      el.focus()
      el.select()
    }
  })
}

function startRename(item: SessionSummary) {
  editingId.value = item.session_id
  draftTitle.value = item.title
  focusRenameInput()
}

function cancelRename() {
  editingId.value = ''
  draftTitle.value = ''
}

function commitRename(item: SessionSummary) {
  const next = draftTitle.value.trim()
  if (next && next !== item.title) {
    emit('rename', item.session_id, next)
  }
  cancelRename()
}

function isTodayStamp(isoStamp: string): boolean {
  const day = isoStamp.slice(0, 10)
  if (!day) return false
  const now = new Date()
  const utcDay = now.toISOString().slice(0, 10)
  const localDay = new Date(now.getTime() - now.getTimezoneOffset() * 60000)
    .toISOString()
    .slice(0, 10)
  const boardDay = (props.referenceDate ?? '').slice(0, 10)
  return day === utcDay || day === localDay || (Boolean(boardDay) && day === boardDay)
}

function formatShortTime(isoStamp: string): string {
  if (!isoStamp) return ''
  const norm = isoStamp.replace('T', ' ')
  if (isTodayStamp(isoStamp) && norm.length >= 16) {
    return norm.slice(11, 16)
  }
  return norm.length >= 16 ? norm.slice(5, 16) : norm.slice(0, 10)
}

type SessionGroup = {
  key: 'pinned' | 'today' | 'earlier'
  label: string
  items: SessionSummary[]
}

const groupedSessions = computed<SessionGroup[]>(() => {
  const pinned: SessionSummary[] = []
  const today: SessionSummary[] = []
  const earlier: SessionSummary[] = []

  for (const item of props.sessions) {
    if (item.pinned) {
      pinned.push(item)
    } else if (isTodayStamp(item.updated_at)) {
      today.push(item)
    } else {
      earlier.push(item)
    }
  }

  const groups: SessionGroup[] = []
  if (pinned.length) groups.push({ key: 'pinned', label: '置顶', items: pinned })
  if (today.length) groups.push({ key: 'today', label: '今天', items: today })
  if (earlier.length) groups.push({ key: 'earlier', label: '历史记录', items: earlier })
  return groups
})
</script>

<template>
  <div class="wb-sidebar" :class="{ 'is-collapsed': collapsed }">
    <template v-if="collapsed">
      <div class="wb-rail-slim">
        <button
          type="button"
          class="wb-rail-icon"
          aria-label="展开历史会话栏"
          :aria-expanded="false"
          @click="emit('update:collapsed', false)"
        >
          <PanelLeftOpen aria-hidden="true" />
        </button>
        <button
          type="button"
          class="wb-rail-icon is-primary"
          aria-label="新建研判"
          :disabled="pending"
          @click="emit('create')"
        >
          <Plus aria-hidden="true" />
        </button>
        <button
          v-if="sessions.length"
          type="button"
          class="wb-rail-count"
          aria-label="展开查看历史会话列表"
          @click="emit('update:collapsed', false)"
        >
          <MessageSquareText aria-hidden="true" />
          <span>{{ sessions.length }}</span>
        </button>
        <div class="wb-rail-spacer"></div>
        <button
          v-if="canMemories"
          type="button"
          class="wb-rail-icon"
          :class="{ active: memoryOpen }"
          :aria-pressed="memoryOpen"
          aria-label="打开记忆中心"
          :disabled="pending"
          @click="emit('toggleMemories')"
        >
          <Database aria-hidden="true" />
        </button>
      </div>
    </template>

    <template v-else>
      <div class="wb-sidebar-top">
        <div class="wb-sidebar-title-row">
          <div class="wb-sidebar-heading">
            <strong>研判会话目录</strong>
            <span class="wb-session-count">{{ sessions.length }}</span>
          </div>
          <button
            type="button"
            class="wb-collapse-btn"
            aria-label="收起历史会话栏"
            :aria-expanded="true"
            @click="emit('update:collapsed', true)"
          >
            <PanelLeftClose aria-hidden="true" />
          </button>
        </div>

        <button
          type="button"
          class="wb-new-session-btn"
          :disabled="pending"
          @click="emit('create')"
        >
          <Plus aria-hidden="true" />
          <span>新建研判</span>
        </button>

        <div class="wb-search-box">
          <label for="wb-session-search" class="visually-hidden">搜索历史对话或线路</label>
          <Search class="wb-search-icon" aria-hidden="true" />
          <input
            id="wb-session-search"
            type="search"
            :value="search"
            placeholder="搜索历史对话或线路…"
            @input="emit('update:search', ($event.target as HTMLInputElement).value)"
          />
          <button
            v-if="search"
            type="button"
            class="wb-search-clear"
            aria-label="清空会话搜索"
            @click="emit('update:search', '')"
          >
            <X aria-hidden="true" />
          </button>
        </div>
      </div>

      <nav class="wb-session-nav" aria-label="历史研判会话">
        <template v-if="groupedSessions.length">
          <div
            v-for="group in groupedSessions"
            :key="group.key"
            class="wb-session-group"
            :data-group="group.key"
          >
            <h3 class="wb-group-label">{{ group.label }}</h3>
            <ul class="wb-session-list" role="list">
              <li
                v-for="item in group.items"
                :key="item.session_id"
                class="wb-session-item"
                :class="{
                  active: item.session_id === currentSessionId,
                  'is-pinned': item.pinned,
                }"
                :data-session-id="item.session_id"
              >
                <div v-if="editingId === item.session_id" class="wb-rename-row">
                  <label :for="'rename-' + item.session_id" class="visually-hidden">
                    修改会话标题
                  </label>
                  <input
                    :id="'rename-' + item.session_id"
                    ref="renameInputEl"
                    v-model="draftTitle"
                    type="text"
                    maxlength="80"
                    class="wb-rename-input"
                    @keydown.enter.prevent="commitRename(item)"
                    @keydown.esc.stop.prevent="cancelRename"
                  />
                  <button
                    type="button"
                    class="wb-act-btn is-save"
                    aria-label="保存会话名称"
                    @click="commitRename(item)"
                  >
                    <Check aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    class="wb-act-btn"
                    aria-label="取消重命名"
                    @click="cancelRename"
                  >
                    <X aria-hidden="true" />
                  </button>
                </div>

                <template v-else>
                  <button
                    type="button"
                    class="wb-session-select"
                    :aria-current="item.session_id === currentSessionId ? 'true' : undefined"
                    :disabled="pending"
                    @click="emit('select', item.session_id, false)"
                  >
                    <span class="wb-session-title">
                      <Pin v-if="item.pinned" class="wb-pin-mark" aria-hidden="true" />
                      <span class="wb-title-text">{{ item.title || '未命名研判' }}</span>
                    </span>
                    <span class="wb-session-meta">
                      <span>{{ item.turn_count }} 轮</span>
                      <span class="wb-meta-dot" aria-hidden="true">·</span>
                      <span class="wb-session-time">{{ formatShortTime(item.updated_at) }}</span>
                    </span>
                  </button>

                  <div class="wb-session-actions">
                    <button
                      type="button"
                      class="wb-act-btn"
                      :class="{ 'is-on': item.pinned }"
                      :disabled="busyId === item.session_id"
                      :aria-label="(item.pinned ? '取消置顶 ' : '置顶 ') + item.title"
                      @click.stop="emit('togglePin', item.session_id)"
                    >
                      <Pin aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      class="wb-act-btn"
                      :disabled="busyId === item.session_id"
                      :aria-label="'重命名 ' + item.title"
                      @click.stop="startRename(item)"
                    >
                      <Pencil aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      class="wb-act-btn is-danger"
                      :disabled="busyId === item.session_id"
                      :aria-label="'删除 ' + item.title"
                      @click.stop="emit('delete', item.session_id)"
                    >
                      <Trash2 aria-hidden="true" />
                    </button>
                  </div>

                  <div v-if="item.report_count > 0" class="wb-session-aux">
                    <button
                      type="button"
                      class="wb-report-badge"
                      :disabled="pending"
                      :aria-label="'打开会话报告 ' + (item.title || '')"
                      @click.stop="emit('select', item.session_id, true)"
                    >
                      <FileText aria-hidden="true" />
                      <span>报告{{ item.report_count > 1 ? ' ' + item.report_count : '' }}</span>
                    </button>
                  </div>
                </template>
              </li>
            </ul>
          </div>
        </template>

        <div v-else class="wb-session-empty">
          <p v-if="loading">正在同步历史会话…</p>
          <p v-else-if="search">未找到匹配的研判记录。</p>
          <p v-else>提问或生成预警报告后，会话将自动归档至此。</p>
        </div>
      </nav>

      <div v-if="canMemories" class="wb-sidebar-foot">
        <button
          type="button"
          class="wb-sidebar-mem"
          :class="{ active: memoryOpen }"
          :aria-pressed="memoryOpen"
          :disabled="pending"
          @click="emit('toggleMemories')"
        >
          <Database aria-hidden="true" />
          <span>持久化记忆中心</span>
        </button>
      </div>
    </template>
  </div>
</template>
