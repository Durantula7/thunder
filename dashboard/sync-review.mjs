// Bundle only aggregate test metrics. Never include training-machine paths or the source dataset.
import { readFileSync, writeFileSync } from 'node:fs'
const report = JSON.parse(readFileSync(new URL('../results/metrics.json', import.meta.url), 'utf8'))
const items = report.items.filter((row) => row.split === 'test').map(
  ({ product, head, csi, pod, far, threshold }) => ({ product, head, csi, pod, far, threshold }),
)
const review = {version: report.version, testFrames: report.split_counts.test, items}
writeFileSync(new URL('./src/review.json',import.meta.url), JSON.stringify(review,null,2)+'\n')
