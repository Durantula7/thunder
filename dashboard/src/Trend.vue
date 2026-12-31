<script setup lang="ts">
import { onMounted, onBeforeUnmount, watch, ref } from 'vue'
import { init, use, type ECharts } from 'echarts/core'
import { LineChart } from 'echarts/charts'
import { GridComponent, TooltipComponent, MarkLineComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import { clock, pos, neg, mint } from './data'
use([LineChart, GridComponent, TooltipComponent, SVGRenderer, MarkLineComponent])
const props = defineProps<{ index: number; values: number[][]; kind: number; scale: number }>()
const emit = defineEmits<{ select: [n: number] }>()
const el = ref<HTMLDivElement>()
let chart: ECharts | undefined
function render() {
  const start = Math.min(80, Math.max(0, props.index - 8))
  const colors = props.kind ? [pos, neg] : [mint]
  chart?.setOption(
    {
      animation: !matchMedia('(prefers-reduced-motion: reduce)').matches,
      animationDuration: 400,
      animationDurationUpdate: 280,
      grid: { left: 46, right: 9, bottom: 27, top: 13 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#1d383e',
        borderColor: '#23524e',
        textStyle: { color: '#effdf8' },
        confine: true,
      },
      xAxis: {
        type: 'category',
        boundaryGap: false,
        data: props.values.slice(start, start + 16).map((v, i) => clock(i + start)),
        axisLabel: { interval: 3, fontSize: 14, color: '#506e74', margin: 9 },
        axisTick: { show: false },
        axisLine: { show: false },
      },
      yAxis: {
        type: 'value',
        minInterval: props.kind ? 0.1 : 1,
        splitNumber: 3,
        axisLabel: { fontSize: 13, color: '#687f84' },
        splitLine: { lineStyle: { type: 'dashed', color: '#d6e2df' } },
      },
      series: colors.map((c, i) => ({
        name: props.kind ? ['正闪', '负闪'][i] : '落雷次数',
        data: props.values.slice(start, start + 16).map((v) => v[props.kind ? i + 1 : 0]),
        type: 'line',
        smooth: 0.35,
        showSymbol: false,
        emphasis: { disabled: true },
        itemStyle: { color: c },
        lineStyle: { width: 3, color: c, shadowColor: c + '2e', shadowBlur: 10 },
        areaStyle: {
          color: {
            type: 'linear',
            x: 0,
            y: 0,
            x2: 0,
            y2: 1,
            colorStops: [
              { offset: 0, color: c + '49' },
              { offset: 1, color: c + '02' },
            ],
          },
        },
        markLine: {
          silent: true,
          symbol: 'none',
          lineStyle: { color: '#3e9789a0' },
          label: { show: false },
          data: [{ xAxis: props.index - start }],
        },
      })),
    },
    { replaceMerge: ['series'] },
  )
}
onMounted(() => {
  chart = init(el.value!, undefined, { renderer: 'svg' })
  render()
})
watch(() => [props.index, props.values, props.kind], render)
onBeforeUnmount(() => chart?.dispose())
function pick(e: MouseEvent) {
  const rc = el.value!.getBoundingClientRect()
  const start = Math.min(80, Math.max(0, props.index - 8))
  emit(
    'select',
    start +
      Math.round(
        15 *
          Math.min(
            1,
            Math.max(0, ((e.clientX - rc.left) / props.scale - 46) / (rc.width / props.scale - 55)),
          ),
      ),
  )
}
</script>
<template><div ref="el" class="echart" @click="pick"></div></template>
