import { api, ApiError, query } from './data'
import type { ReplayFrame, ReplayError, ReplayStatus } from './api'

type StreamOptions = {
  render: (frame: ReplayFrame, signal: AbortSignal) => Promise<void>
  wait: (status: 'network' | 'frame' | '') => void
  finish: () => void
  fail: (message: string, changed: boolean) => void
}

// Cursor belongs to a specific replay, not to an EventSource connection. Only commit
// it after Vue has painted the corresponding observations and forecast together.
export function createReplay(options: StreamOptions) {
  let source: EventSource | undefined
  let controller = new AbortController()
  let cursor = 0,
    start = 0,
    retry = 0,
    reconnect = 0,
    watchdog = 0
  let current = ''
  let params: {
    date: string
    product: string
    head: number
    expected_version: string
    speed: number
    loop: number
  }

  function closeSource() {
    source?.close()
    source = undefined
    clearTimeout(watchdog)
  }
  function stop() {
    controller.abort()
    clearTimeout(reconnect)
    closeSource()
    options.wait('')
  }
  function pause() {
    stop()
    retry = 0
  }
  function reset() {
    pause()
    current = ''
  }
  function resumeWithStatus() {
    stop()
    options.wait('network')
    if (!navigator.onLine) return
    controller = new AbortController()
    const signal = controller.signal
    reconnect = window.setTimeout(
      async () => {
        try {
          const status = await api<ReplayStatus>(
            'replay/status',
            { expected_version: params.expected_version },
            { signal },
          )
          if (signal.aborted) return
          if (status.version !== params.expected_version) return options.fail('数据已切版', true)
          if (!status.ready) return resumeWithStatus()
          connect()
        } catch (e) {
          if (signal.aborted) return
          if (e instanceof ApiError && e.versionChanged) return options.fail(e.message, true)
          resumeWithStatus()
        }
      },
      Math.min(12000, 500 * 2 ** retry++),
    )
  }
  function connect() {
    stop()
    controller = new AbortController()
    const signal = controller.signal
    const src = (source = new EventSource(
      '/api/replay?' + query({ ...params, start, after_id: cursor }),
    ))
    const queue: ReplayFrame[] = []
    let ended = false
    function heartbeat() {
      clearTimeout(watchdog)
      watchdog = window.setTimeout(resumeWithStatus, 30000)
    }
    heartbeat()
    async function drain() {
      while (queue.length) {
        const frame = queue[0]
        const timer = window.setTimeout(() => {
          if (!signal.aborted) options.wait('frame')
        }, 150)
        try {
          await options.render(frame, signal)
          if (signal.aborted) return
          cursor++
          queue.shift()
          retry = 0
          options.wait('')
        } catch (e) {
          if (signal.aborted) return
          if (e instanceof ApiError && e.versionChanged) return options.fail(e.message, true)
          if (
            e instanceof TypeError ||
            (e instanceof ApiError && e.retryable) ||
            (e instanceof DOMException && e.name === 'TimeoutError')
          )
            return resumeWithStatus()
          return options.fail('回放帧不可用，已保留上一帧', false)
        } finally {
          clearTimeout(timer)
        }
      }
      if (ended) options.finish()
      else if (!source) connect()
    }
    src.onerror = () => {
      if (src === source) resumeWithStatus()
    }
    src.addEventListener('heartbeat', () => {
      if (src === source) heartbeat()
    })
    src.addEventListener('stream_error', (event) => {
      if (src !== source) return
      const problem: ReplayError = JSON.parse((event as MessageEvent).data)
      if (problem.retryable) resumeWithStatus()
      else options.fail(problem.error, problem.code === 'VERSION_CHANGED')
    })
    src.addEventListener('frame', (event) => {
      if (src !== source) return
      heartbeat()
      const message = event as MessageEvent
      const frame: ReplayFrame = JSON.parse(message.data)
      if (frame.version && frame.version !== params.expected_version)
        return options.fail('数据已切版', true)
      const seq = Number(message.lastEventId)
      if (seq <= cursor + queue.length) return
      const fid = (Number(params.date.slice(-2)) - 1) * 96 + ((start + seq - 1) % 96)
      if (
        seq !== cursor + queue.length + 1 ||
        frame.frame_id !== fid ||
        frame.frame_time.slice(0, 10) !== params.date ||
        frame.product !== params.product ||
        frame.head !== params.head
      )
        return resumeWithStatus()
      queue.push(frame)
      // Stop the producer when it outruns rendering. Resume at the last committed id.
      if (queue.length === 2) closeSource()
      if (queue.length === 1) void drain()
    })
    src.addEventListener('end', () => {
      if (src !== source) return
      ended = true
      closeSource()
      if (!queue.length) options.finish()
    })
  }

  function play(next: typeof params, slot: number) {
    const id = [next.date, next.product, next.head, next.expected_version, next.loop].join('/')
    if (id !== current) {
      start = slot
      cursor = 0
      current = id
    }
    params = next
    if (navigator.onLine) connect()
    else resumeWithStatus()
  }
  return { pause, play, reset, resumeWithStatus }
}
