import { segment, type Projection, type XY } from './terrain'

// Grid boundaries measured from the SW corner. Cell (0,0) is centred at (1,1) km.
export function locationOf(id: number) {
  return {
    column: id % 71,
    row: Math.floor(id / 71),
    x: 2 * (id % 71) + 1,
    y: 2 * Math.floor(id / 71) + 1,
  }
}
export function drawAxes(
  ctx: CanvasRenderingContext2D,
  view: Projection,
  plan: boolean,
  cell?: number,
) {
  const p = view.project
  const { r, t, ox, oy } = view
  const edgeY = t <= 0 ? -0.5 : 64.5
  const edgeX = r >= 0 ? 70.5 : -0.5
  const x0 = p(-0.5, edgeY),
    x1 = p(70.5, edgeY)
  const y0 = p(edgeX, -0.5),
    y1 = p(edgeX, 64.5)
  // North-up plan: put Y along the left boundary.
  const startY = plan ? p(-0.5, -0.5) : y0
  const endY = plan ? p(-0.5, 64.5) : y1
  function axis(a: XY, b: XY, extent: number, axisName: string, tint: string, which: 'X' | 'Y') {
    const width = Math.hypot(b[0] - a[0], b[1] - a[1])
    const u = (b[0] - a[0]) / width,
      v = (b[1] - a[1]) / width
    const orientation = (a[0] - ox) * -v + (a[1] - oy) * u > 0 ? 1 : -1
    const nu = -v * orientation,
      nv = u * orientation
    const margin = plan ? 3 : Math.max(7, 5 + 17 * nv)
    function at(t: number, n: number): XY {
      return [
        a[0] + (u * width * t) / extent + nu * (margin + n),
        a[1] + (v * width * t) / extent + nv * (margin + n),
      ]
    }
    ctx.save()
    ctx.font = '600 15px Rajdhani, Arial'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    segment(ctx, at(0, 0), at(extent, 0), tint + 'b0', 1.25)
    const div = width > 370 ? 20 : 40
    for (let km = 0; km < extent; km += 10) {
      const major = km % div === 0 && extent - km > div * 0.55
      segment(ctx, at(km, 0), at(km, major ? 7 : 3), tint, 1.2)
      if (!major || (!km && which === 'Y')) continue
      const [x, y] = at(km, 19)
      ctx.fillStyle = '#375e59'
      ctx.fillText(String(km), x, y)
    }
    ctx.fillStyle = tint
    const tip = at(extent, 0)
    segment(ctx, at(extent - 2.2, 4), tip, tint, 1.6)
    segment(ctx, at(extent - 2.2, -4), tip, tint, 1.6)
    const [x, y] = at(extent, 18)
    ctx.fillText(String(extent), x, y)
    const label = at(extent * 0.5, plan ? 41 : 40)
    ctx.translate(...label)
    let angle = Math.atan2(v, u)
    if (Math.abs(angle) > Math.PI * 0.5) angle += Math.PI
    ctx.rotate(angle)
    ctx.font = '600 15px "Microsoft YaHei", sans-serif'
    const tw = ctx.measureText(axisName).width
    ctx.beginPath()
    ctx.roundRect(-tw / 2 - 9, -12, tw + 18, 24, 6)
    ctx.fillStyle = '#f2faf7dc'
    ctx.fill()
    ctx.fillStyle = tint
    ctx.fillText(axisName, 0, 0)
    ctx.restore()
  }
  ctx.save()
  ctx.lineJoin = 'round'
  axis(x0, x1, 142, 'X  西 → 东 (km)', '#116b5e', 'X')
  axis(startY, endY, 130, 'Y  南 → 北 (km)', '#116b5e', 'Y')
  if (cell != null && cell >= 0 && cell < 4615) {
    const { column: x, row: y } = locationOf(cell)
    ctx.setLineDash([4, 4])
    segment(ctx, p(x, y), p(x, edgeY), '#075758', 1.6)
    segment(ctx, p(x, y), p(plan ? -0.5 : edgeX, y), '#075758', 1.6)
    ctx.setLineDash([])
    const a = p(x - 0.5, y - 0.5),
      b = p(x + 0.5, y - 0.5),
      c = p(x + 0.5, y + 0.5),
      d = p(x - 0.5, y + 0.5)
    ctx.beginPath()
    ctx.moveTo(...a)
    for (const k of [b, c, d]) ctx.lineTo(...k)
    ctx.closePath()
    ctx.strokeStyle = '#fff'
    ctx.lineWidth = 1.5
    ctx.stroke()
  }
  ctx.restore()
}

export function contours(ctx: CanvasRenderingContext2D, view: Projection, values: Float32Array) {
  ctx.save()
  for (const level of [0.15, 0.29, 0.44, 0.6, 0.79, 0.92]) {
    ctx.beginPath()
    for (let row = 0; row < 64; row++)
      for (let col = 0; col < 70; col++) {
        const i = row * 71 + col
        const corners = [values[i], values[i + 1], values[i + 72], values[i + 71]]
        if (Math.max(...corners) < level || Math.min(...corners) >= level) continue
        const xy: XY[] = [
          [col, row],
          [col + 1, row],
          [col + 1, row + 1],
          [col, row + 1],
        ]
        const ends: XY[] = []
        for (let j = 0; j < 4; j++) {
          const k = (j + 1) % 4
          if (corners[j] >= level === corners[k] >= level) continue
          const f = (level - corners[j]) / (corners[k] - corners[j])
          ends.push(
            view.project(xy[j][0] + (xy[k][0] - xy[j][0]) * f, xy[j][1] + (xy[k][1] - xy[j][1]) * f),
          )
        }
        for (let j = 0; j + 1 < ends.length; j += 2) {
          ctx.moveTo(...ends[j])
          ctx.lineTo(...ends[j + 1])
        }
      }
    ctx.strokeStyle = level < 0.3 ? '#007d87a8' : '#ffffffca'
    ctx.lineWidth = 1.1
    ctx.stroke()
  }
  ctx.restore()
}
