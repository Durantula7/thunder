const AGENT_LABELS: Record<string, string> = {
  orchestrator: '总控',
  supervisor: '总控',
  synthesizer: '总控合成',
  verifier: '事实核验门禁',
  obs_env: '实况与气象智能体',
  forecast_risk: '预测与风险智能体',
  action_report: '运维处置与报告智能体',
  obs: '实况核查',
  risk: '风险评估',
  report: '报告与措施',
  guard: '边界核查',
  planner: '规划器',
}

export function isPeerAgent(agent?: string | null): boolean {
  return !!agent && agent.includes('->')
}

export function formatAgentRole(agent?: string | null): string {
  if (!agent) return '总控'
  const trimmed = agent.trim()
  if (trimmed.includes(',')) {
    return trimmed
      .split(',')
      .map((part) => formatAgentRole(part))
      .join(' ∥ ')
  }
  if (trimmed.includes('->')) {
    const [from, to] = trimmed.split('->', 2)
    return `🤝 跨智能体单向协查（${formatAgentRole(from)} → ${formatAgentRole(to)}）`
  }
  return AGENT_LABELS[trimmed] ?? trimmed
}

const DATASET_CATALOG: Array<{ match: RegExp; label: string; desc: string }> = [
  {
    match: /events|observation|lightning_activity|query_lightning/i,
    label: 'events/observations',
    desc: '2 km 格网实况落雷事件库',
  },
  {
    match: /weather|corridor_weather/i,
    label: 'weather/corridor',
    desc: '走廊格点气象要素表',
  },
  {
    match: /predictions\/near|near|grid_forecast|grid_probability/i,
    label: 'predictions/near',
    desc: '短临双头校准概率场 (65×71)',
  },
  {
    match: /predictions\/h1x24|h1x24/i,
    label: 'predictions/h1x24',
    desc: '逐小时雷电概率预测场',
  },
  {
    match: /predictions\/h3x8|h3x8/i,
    label: 'predictions/h3x8',
    desc: '每三小时雷电概率预测场',
  },
  {
    match: /fault/i,
    label: 'tables/fault_history',
    desc: '配电线路历史雷击故障档案',
  },
  {
    match: /lines|fdr-|assess_line|rank_risk|rank_all/i,
    label: 'tables/lines.parquet',
    desc: '10 kV 线路与杆塔空间台账',
  },
  {
    match: /^R0\d{2}$|regulation/i,
    label: 'regulations_index',
    desc: '电力行业防雷技术标准索引',
  },
  {
    match: /^M0\d{2}$|measure/i,
    label: 'measures_library',
    desc: '10 kV 分级防雷处置措施库',
  },
  {
    match: /manifest|capabilities/i,
    label: 'manifest.json',
    desc: '发布版本清单与系统能力目录',
  },
]

export type DatasetDescriptor = {
  key: string
  code: string
  desc: string
}

export function describeDatasetSource(raw: string): DatasetDescriptor {
  const cleaned = raw.trim()
  for (const entry of DATASET_CATALOG) {
    if (entry.match.test(cleaned)) {
      const code =
        /^E\d+$/.test(cleaned) || cleaned.length > 34 ? entry.label : cleaned
      return { key: entry.label + ':' + code, code, desc: entry.desc }
    }
  }
  return {
    key: cleaned,
    code: cleaned,
    desc: /^E\d+$/.test(cleaned) ? '已核验工具取证记录' : '结构化研判数据源',
  }
}

export function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

const CITE_TOKEN_RE = /^(?:E[1-9]\d?|M0\d{2}|R0\d{2})$/
const BRACKET_CITES_RE =
  /\[((?:E[1-9]\d?|M0\d{2}|R0\d{2})(?:\s*[,，、/]\s*(?:E[1-9]\d?|M0\d{2}|R0\d{2}))*)\]/g
const TABLE_SEP_RE = /^\s*\|?\s*:?-{2,}:?(?:\s*\|\s*:?-{2,}:?)+\s*\|?\s*$/

const RISK_CELL_TONES: Record<string, string> = {
  红: 'red',
  红色: 'red',
  橙: 'orange',
  橙色: 'orange',
  黄: 'yellow',
  黄色: 'yellow',
  蓝: 'blue',
  蓝色: 'blue',
}

function renderInline(escaped: string): string {
  const codeSpans: string[] = []
  let out = escaped.replace(/`([^`\n]+)`/g, (_, code: string) => {
    const idx = codeSpans.push(`<code>${code}</code>`) - 1
    return `\u0000CODE${idx}\u0000`
  })

  out = out.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
  out = out.replace(/(?<!\*)\*(\S(?:[^*\n]*?\S)?)\*(?!\*)/g, '<em>$1</em>')

  out = out.replace(BRACKET_CITES_RE, (full, inner: string) => {
    const parts = inner
      .split(/[,，、/\s]+/)
      .map((s) => s.trim())
      .filter(Boolean)
    if (!parts.length || !parts.every((p) => CITE_TOKEN_RE.test(p))) return full
    return parts
      .map((id) => `<button type="button" class="cite-pill" data-cite="${id}">[${id}]</button>`)
      .join(' ')
  })

  out = out.replace(/\u0000CODE(\d+)\u0000/g, (_, idx: string) => codeSpans[Number(idx)] ?? '')
  return out
}

function renderTableCell(val: string): string {
  const plain = val.replace(/^\*\*|\*\*$/g, '').trim()
  const tone = RISK_CELL_TONES[plain]
  if (tone && plain === val.trim()) {
    return `<span class="risk-pill risk-${tone}">${escapeHtml(plain)}</span>`
  }
  return renderInline(val)
}

function splitTableCells(line: string): string[] {
  let trimmed = line.trim()
  if (trimmed.startsWith('|')) trimmed = trimmed.slice(1)
  if (trimmed.endsWith('|') && !trimmed.endsWith('\\|')) trimmed = trimmed.slice(0, -1)
  const cells: string[] = []
  let cur = ''
  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i]
    if (ch === '\\' && trimmed[i + 1] === '|') {
      cur += '|'
      i++
    } else if (ch === '|') {
      cells.push(cur.trim())
      cur = ''
    } else {
      cur += ch
    }
  }
  cells.push(cur.trim())
  return cells
}

function parseAlignments(sepLine: string, count: number): Array<'left' | 'center' | 'right'> {
  const raw = splitTableCells(sepLine)
  return Array.from({ length: count }, (_, idx) => {
    const spec = (raw[idx] ?? '').trim()
    const left = spec.startsWith(':')
    const right = spec.endsWith(':')
    if (left && right) return 'center'
    if (right) return 'right'
    return 'left'
  })
}

export interface MarkdownRenderOptions {
  dossier?: boolean
}

export function renderSafeMarkdown(text: string, options?: MarkdownRenderOptions): string {
  if (!text) return ''
  const dossier = Boolean(options?.dossier)
  const normalized = escapeHtml(text.replace(/\r\n?/g, '\n'))
  const lines = normalized.split('\n')
  const blocks: string[] = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i]
    const trimmed = line.trim()

    if (!trimmed) {
      i++
      continue
    }

    // Fenced code blocks
    if (/^```/.test(trimmed)) {
      const codeLines: string[] = []
      i++
      while (i < lines.length && !/^```\s*$/.test(lines[i].trim())) {
        codeLines.push(lines[i])
        i++
      }
      if (i < lines.length) i++
      blocks.push(`<pre class="md-pre"><code>${codeLines.join('\n')}</code></pre>`)
      continue
    }

    // Headings (# / ## -> h2 to keep global board h1 unique, ### -> h3, #### -> h4)
    const heading = trimmed.match(/^(#{1,4})\s+(.+?)\s*#*$/)
    if (heading) {
      if (dossier && heading[1].length === 1) {
        blocks.push(
          `<div class="dossier-doc-head"><span class="dossier-kicker">配电网雷电监测与调度研判专报</span><h2 class="dossier-doc-title">${renderInline(heading[2])}</h2></div>`,
        )
      } else {
        const level = heading[1].length <= 2 ? 2 : heading[1].length
        const cls = dossier && level === 2 ? ' class="dossier-sec-title"' : ''
        blocks.push(`<h${level}${cls}>${renderInline(heading[2])}</h${level}>`)
      }
      i++
      continue
    }

    // Horizontal rule
    if (/^(?:-{3,}|\*{3,})\s*$/.test(trimmed)) {
      blocks.push('<hr />')
      i++
      continue
    }

    // GitHub-Flavored Markdown table
    if (line.includes('|') && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1])) {
      const headers = splitTableCells(line)
      const colCount = headers.length
      const aligns = parseAlignments(lines[i + 1], colCount)
      i += 2
      const bodyRows: string[][] = []
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
        bodyRows.push(splitTableCells(lines[i]))
        i++
      }
      const ths = headers
        .map(
          (cell, c) =>
            `<th scope="col" style="text-align:${aligns[c]}">${renderInline(cell)}</th>`,
        )
        .join('')
      const trs = bodyRows
        .map((row) => {
          const tds = Array.from({ length: colCount }, (_, c) => {
            const val = row[c] ?? ''
            return `<td style="text-align:${aligns[c]}">${renderTableCell(val)}</td>`
          }).join('')
          return `<tr>${tds}</tr>`
        })
        .join('')
      blocks.push(
        `<div class="md-table-wrap" tabindex="0" role="region" aria-label="研判数据表"><table class="md-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`,
      )
      continue
    }

    // Dossier measure risk-level subheader (e.g. **红色** [E5])
    if (dossier) {
      const levelGroup = trimmed.match(/^\*\*(红|橙|黄|蓝)色\*\*(.*)$/)
      if (levelGroup) {
        const tone = RISK_CELL_TONES[levelGroup[1]] ?? 'blue'
        const rest = levelGroup[2] ? ' ' + renderInline(levelGroup[2].trim()) : ''
        blocks.push(
          `<div class="dossier-measure-group"><span class="risk-pill risk-${tone}">${levelGroup[1]}色预警分级措施</span>${rest}</div>`,
        )
        i++
        continue
      }
    }

    // Unordered list
    if (/^\s*[-*•]\s+/.test(line)) {
      const items: string[] = []
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        const content = lines[i].replace(/^\s*[-*•]\s+/, '')
        items.push(`<li>${renderInline(content)}</li>`)
        i++
      }
      const cls = dossier ? ' class="dossier-list"' : ''
      blocks.push(`<ul${cls}>${items.join('')}</ul>`)
      continue
    }

    // Ordered list
    if (/^\s*\d+[.)、]\s+/.test(line)) {
      const items: string[] = []
      while (i < lines.length && /^\s*\d+[.)、]\s+/.test(lines[i])) {
        const content = lines[i].replace(/^\s*\d+[.)、]\s+/, '')
        items.push(`<li>${renderInline(content)}</li>`)
        i++
      }
      blocks.push(`<ol>${items.join('')}</ol>`)
      continue
    }

    // Blockquote (> was escaped to &gt;)
    if (/^\s*&gt;\s?/.test(line)) {
      const quoteLines: string[] = []
      while (i < lines.length && /^\s*&gt;\s?/.test(lines[i])) {
        quoteLines.push(renderInline(lines[i].replace(/^\s*&gt;\s?/, '')))
        i++
      }
      blocks.push(`<blockquote>${quoteLines.join('<br />')}</blockquote>`)
      continue
    }

    // Paragraph (collect consecutive regular lines)
    const para: string[] = []
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^```/.test(lines[i].trim()) &&
      !/^(#{1,4})\s+/.test(lines[i].trim()) &&
      !/^(?:-{3,}|\*{3,})\s*$/.test(lines[i].trim()) &&
      !/^\s*[-*•]\s+/.test(lines[i]) &&
      !/^\s*\d+[.)、]\s+/.test(lines[i]) &&
      !/^\s*&gt;\s?/.test(lines[i]) &&
      !(dossier && /^\*\*(红|橙|黄|蓝)色\*\*/.test(lines[i].trim())) &&
      !(lines[i].includes('|') && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1]))
    ) {
      para.push(renderInline(lines[i].trim()))
      i++
    }
    if (para.length) {
      blocks.push(`<p>${para.join('<br />')}</p>`)
    }
  }

  return blocks.join('')
}
