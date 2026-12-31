<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
const ready = ref(false)
onMounted(() =>
  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      ready.value = true
    }),
  ),
)
const props = defineProps<{ value: number | null; decimals?: number }>()
const chars = computed(() =>
  props.value == null
    ? ['—']
    : props.value
        .toLocaleString('en-US', {
          minimumFractionDigits: props.decimals ?? 0,
          maximumFractionDigits: props.decimals ?? 0,
        })
        .split(''),
)
</script>
<template>
  <span class="rolling" :aria-label="chars.join('')">
    <span v-for="(d, i) in chars" :key="chars.length - i" aria-hidden="true" class="place">
      <span
        v-if="/\d/.test(d)"
        class="strip"
        :style="{ transform: 'translateY(-' + (ready ? d : 0) + 'em)' }"
      >
        <span v-for="n in 10" :key="n">{{ n - 1 }}</span> </span
      ><span v-else>{{ d }}</span>
    </span>
  </span>
</template>
<style scoped>
.rolling,
.place,
.strip {
  display: inline-flex;
  line-height: 1;
  height: 1em;
  font-variant-numeric: tabular-nums;
}
.place {
  overflow: hidden;
  animation: rise 0.48s cubic-bezier(0.2, 0.75, 0.17, 1) both;
}
.strip {
  flex-direction: column;
  transition: transform var(--slide, 620ms) cubic-bezier(0.22, 0.76, 0.2, 1);
}
.strip span {
  height: 1em;
  flex: none;
  text-align: center;
}
@keyframes rise {
  from {
    opacity: 0;
    transform: translateY(0.35em);
  }
}
</style>
