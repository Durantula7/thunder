<script setup lang="ts">
import { computed, useId } from 'vue'
const { values, color } = defineProps<{ values: number[]; color: string }>()
const id = 'gradient-' + useId()
const path = computed(() => {
  const peak = Math.max(...values, 1)
  const xy = values.map((n, i) => [(i * 120) / (values.length - 1), 41 - (38 * n) / peak])
  const d = xy
    .map(([x, y], i) => {
      if (i === 0) return 'M0 ' + y
      const [x0, y0] = xy[i - 1],
        m = (x + x0) / 2
      return ' C' + m + ' ' + y0 + ' ' + m + ' ' + y + ' ' + x + ' ' + y
    })
    .join('')
  return d
})
</script>
<template>
  <svg viewBox="-2 0 124 49" class="spark" preserveAspectRatio="none" aria-hidden="true">
    <defs>
      <linearGradient :id="id" x1="0" x2="0" y1="0" y2="1">
        <stop :stop-color="color" stop-opacity=".34" />
        <stop offset="1" :stop-color="color" stop-opacity="0" />
      </linearGradient>
    </defs>
    <path :d="path + ' L120 49 L0 49 Z'" :fill="'url(#' + id + ')'" />
    <path :d="path" :stroke="color" stroke-width="2.2" fill="none" stroke-linecap="round" />
  </svg>
</template>
