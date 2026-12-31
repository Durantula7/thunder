// One palette for the heatmap, prism tops, terraces and the numeric legend.
export const stops: [number, string][] = [
  [0, '#a7ede1'],
  [0.12, '#2ebfc4'],
  [0.21, '#0093a1'],
  [0.32, '#06b482'],
  [0.42, '#cdde32'],
  [0.55, '#ffb21a'],
  [0.73, '#ff6720'],
  [1, '#eb3218'],
]
export const heightRamp = stops.map(([q, c]) => c + ' ' + q * 100 + '%').join(', ')
const rgb = stops.map(([, c]) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16)))
function interpolate(level: number, light: number) {
  let k = 1
  while (k < stops.length - 1 && level > stops[k][0]) k++
  const f = Math.min(1, Math.max(0, (level - stops[k - 1][0]) / (stops[k][0] - stops[k - 1][0])))
  const values = rgb[k].map((c, j) => {
    const n = (c - rgb[k - 1][j]) * f + rgb[k - 1][j]
    return Math.round(light < 0 ? n * (1 + light) : n + (255 - n) * light)
  })
  return values
}
export const palette = Array.from({ length: 257 }, (_, i) => interpolate(i / 256, 0))
export const tint = (level: number, light: number) => 'rgb(' + interpolate(level, light).join(',') + ')'
