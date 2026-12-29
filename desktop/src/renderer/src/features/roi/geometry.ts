import type { MotionInfo, Rect } from '../../api/types'

export type RoiHandle = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w'

export const ROI_HANDLES: RoiHandle[] = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w']

export const MIN_ROI_SIZE = 8

export const MIN_DRAW_SIZE = 4

export const MIN_MARGIN_PX = 16

export const DEFAULT_MARGIN_PX = 32

export function clamp(value: number, lo: number, hi: number): number {
  if (!Number.isFinite(value)) return lo
  if (hi < lo) return lo
  return Math.min(hi, Math.max(lo, value))
}

export function round(value: number): number {
  return Math.round(value)
}

export function roundRect(rect: Rect): Rect {
  return [Math.round(rect[0]), Math.round(rect[1]), Math.round(rect[2]), Math.round(rect[3])]
}

export function clampRect(rect: Rect, width: number, height: number): Rect {
  const x = clamp(rect[0], 0, width)
  const y = clamp(rect[1], 0, height)
  const w = clamp(rect[2], 0, width - x)
  const h = clamp(rect[3], 0, height - y)
  return [x, y, w, h]
}

export function rectFromPoints(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  width: number,
  height: number
): Rect {
  return roundRect(
    clampRect([Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0)], width, height)
  )
}

export function moveRect(
  rect: Rect,
  dx: number,
  dy: number,
  width: number,
  height: number
): Rect {
  return roundRect(clampRect([rect[0] + dx, rect[1] + dy, rect[2], rect[3]], width, height))
}

export function resizeRect(
  start: Rect,
  handle: RoiHandle,
  x: number,
  y: number,
  width: number,
  height: number,
  min = MIN_ROI_SIZE
): Rect {
  let l = start[0]
  let t = start[1]
  let r = start[0] + start[2]
  let b = start[1] + start[3]
  if (handle.includes('w')) l = clamp(x, 0, r - min)
  if (handle.includes('e')) r = clamp(x, l + min, width)
  if (handle.includes('n')) t = clamp(y, 0, b - min)
  if (handle.includes('s')) b = clamp(y, t + min, height)
  return roundRect([l, t, Math.max(0, r - l), Math.max(0, b - t)])
}

export function hitRect(
  rect: Rect,
  x: number,
  y: number,
  tol: number
): RoiHandle | 'inside' | null {
  const [rx, ry, rw, rh] = rect
  const l = rx
  const r = rx + rw
  const t = ry
  const b = ry + rh
  if (x < l - tol || x > r + tol || y < t - tol || y > b + tol) return null
  const nearL = Math.abs(x - l) <= tol
  const nearR = Math.abs(x - r) <= tol
  const nearT = Math.abs(y - t) <= tol
  const nearB = Math.abs(y - b) <= tol
  if (nearL && nearT) return 'nw'
  if (nearR && nearT) return 'ne'
  if (nearL && nearB) return 'sw'
  if (nearR && nearB) return 'se'
  if (nearT && x >= l && x <= r) return 'n'
  if (nearB && x >= l && x <= r) return 's'
  if (nearL && y >= t && y <= b) return 'w'
  if (nearR && y >= t && y <= b) return 'e'
  if (x >= l && x <= r && y >= t && y <= b) return 'inside'
  return null
}

export function handleCenter(rect: Rect, handle: RoiHandle): [number, number] {
  const [rx, ry, rw, rh] = rect
  const x = handle.includes('w') ? rx : handle.includes('e') ? rx + rw : rx + rw / 2
  const y = handle.includes('n') ? ry : handle.includes('s') ? ry + rh : ry + rh / 2
  return [x, y]
}

export function withRectField(
  rect: Rect,
  index: number,
  value: number,
  width: number,
  height: number
): Rect {
  const minW = Math.min(MIN_ROI_SIZE, width)
  const minH = Math.min(MIN_ROI_SIZE, height)
  const next: Rect = [rect[0], rect[1], rect[2], rect[3]]
  next[index] = Number.isFinite(value) ? value : 0
  next[0] = clamp(next[0], 0, Math.max(0, width - minW))
  next[1] = clamp(next[1], 0, Math.max(0, height - minH))
  next[2] = clamp(next[2], minW, width - next[0])
  next[3] = clamp(next[3], minH, height - next[1])
  return roundRect(next)
}

export function toPercent(value: number, total: number): string {
  if (!(total > 0)) return '0%'
  return `${(value / total) * 100}%`
}


export function motionMargin(motion: MotionInfo | null): number {
  if (!motion || !Array.isArray(motion.shifts) || motion.shifts.length === 0) {
    return DEFAULT_MARGIN_PX
  }
  const shift = Number.isFinite(motion.max_shift) ? Math.abs(motion.max_shift) : 0
  if (shift <= 0) return MIN_MARGIN_PX
  return Math.max(MIN_MARGIN_PX, Math.ceil(shift) + MIN_MARGIN_PX)
}

export function expandRect(rect: Rect, margin: number, width: number, height: number): Rect {
  const x0 = clamp(rect[0] - margin, 0, width)
  const y0 = clamp(rect[1] - margin, 0, height)
  const x1 = clamp(rect[0] + rect[2] + margin, 0, width)
  const y1 = clamp(rect[1] + rect[3] + margin, 0, height)
  return [
    Math.round(x0),
    Math.round(y0),
    Math.max(0, Math.round(x1 - x0)),
    Math.max(0, Math.round(y1 - y0))
  ]
}

export function clampSearchContainsTarget(
  search: Rect,
  target: Rect,
  width: number,
  height: number,
  margin = MIN_MARGIN_PX
): Rect {
  const left = Math.min(search[0], target[0] - margin)
  const top = Math.min(search[1], target[1] - margin)
  const right = Math.max(search[0] + search[2], target[0] + target[2] + margin)
  const bottom = Math.max(search[1] + search[3], target[1] + target[3] + margin)
  const x0 = clamp(left, 0, width)
  const y0 = clamp(top, 0, height)
  const x1 = clamp(right, 0, width)
  const y1 = clamp(bottom, 0, height)
  return [Math.round(x0), Math.round(y0), Math.max(0, Math.round(x1 - x0)), Math.max(0, Math.round(y1 - y0))]
}

export function deriveSearchAroundTarget(
  target: Rect,
  margin: number,
  width: number,
  height: number
): Rect {
  return clampSearchContainsTarget(expandRect(target, margin, width, height), target, width, height, margin)
}

export function bestCoverageRect(
  width: number,
  height: number,
  motion: MotionInfo | null
): Rect | null {
  if (!(width > 0) || !(height > 0)) return null
  const shifts = motion && Array.isArray(motion.shifts) ? motion.shifts : []
  const valid = shifts.filter(
    (s): s is [number, number] =>
      Array.isArray(s) && s.length >= 2 && Number.isFinite(s[0]) && Number.isFinite(s[1])
  )
  if (valid.length === 0) return null

  let minDx = Infinity
  let maxDx = -Infinity
  let minDy = Infinity
  let maxDy = -Infinity
  for (const [dx, dy] of valid) {
    if (dx < minDx) minDx = dx
    if (dx > maxDx) maxDx = dx
    if (dy < minDy) minDy = dy
    if (dy > maxDy) maxDy = dy
  }

  const w = width - (maxDx - minDx)
  const h = height - (maxDy - minDy)
  if (!(w >= 1) || !(h >= 1)) return null
  const x = -minDx
  const y = -minDy
  return roundRect(clampRect([x, y, w, h], width, height))
}
