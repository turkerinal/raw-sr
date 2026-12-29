import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent
} from 'react'
import type { MotionInfo, Rect } from '../../api/types'
import { Badge, Button, Card, EmptyState, Tabs } from '../../ui'
import { RoiBox, RoiReadout } from './ROIRect'
import { useDragRect, type RoiRectId } from './useDragRect'
import {
  bestCoverageRect,
  clamp,
  handleCenter,
  hitRect,
  motionMargin,
  round,
  type RoiHandle
} from './geometry'
import './roi.css'
import { t } from '../../i18n'

export interface ROIPanelProps {
  preview: string | null
  width: number
  height: number
  targetRoi: Rect | null
  searchArea: Rect | null
  motion: MotionInfo | null
  onChange: (target: Rect | null, search: Rect | null) => void
  usableFrames: number
  totalFrames: number
}

type PanelMode = 'target' | 'pan'

const MODE_TABS: Array<{ id: PanelMode; label: string }> = [
  { id: 'target', label: 'Target' },
  { id: 'pan', label: 'Pan' }
]

const MODE_HINT: Record<PanelMode, string> = {
  target: 'Drag to draw a new target; drag the handles to adjust ROI / search.',
  pan: 'Drag to pan; Ctrl+wheel to zoom.'
}

const MIN_ZOOM = 1
const MAX_ZOOM = 12
const ZOOM_STEP = 1.25
const HANDLE_PX = 9

const HANDLE_CURSOR: Record<RoiHandle, string> = {
  nw: 'nwse-resize',
  n: 'ns-resize',
  ne: 'nesw-resize',
  e: 'ew-resize',
  se: 'nwse-resize',
  s: 'ns-resize',
  sw: 'nesw-resize',
  w: 'ew-resize'
}

interface CropNote {
  text: string
  vars: Record<string, string | number>
}

interface Point {
  x: number
  y: number
}

interface StageBox {
  left: number
  top: number
  width: number
  height: number
}

function contentBox(el: HTMLElement): StageBox {
  const r = el.getBoundingClientRect()
  return {
    left: r.left + el.clientLeft,
    top: r.top + el.clientTop,
    width: el.clientWidth,
    height: el.clientHeight
  }
}

export function ROIPanel({
  preview,
  width,
  height,
  targetRoi,
  searchArea,
  motion,
  onChange,
  usableFrames,
  totalFrames
}: ROIPanelProps) {
  const stageRef = useRef<HTMLDivElement>(null)

  const editor = useDragRect({
    target: targetRoi,
    search: searchArea,
    sensorWidth: width,
    sensorHeight: height,
    motion,
    onChange
  })

  const hasSensor = width > 0 && height > 0
  const badgeTone =
    totalFrames === 0 ? 'neutral' : usableFrames === 0 ? 'bad' : usableFrames < totalFrames ? 'warn' : 'ok'

  const [mode, setMode] = useState<PanelMode>('pan')
  const [activeRect, setActiveRect] = useState<RoiRectId>('target')
  const [zoom, setZoom] = useState(1)
  const [offset, setOffset] = useState<Point>({ x: 0, y: 0 })
  const [panning, setPanning] = useState(false)
  const [spaceHeld, setSpaceHeld] = useState(false)
  const [hoverCursor, setHoverCursor] = useState('crosshair')
  const [cropNote, setCropNote] = useState<CropNote | null>(null)

  const zoomRef = useRef(zoom)
  const offsetRef = useRef(offset)
  zoomRef.current = zoom
  offsetRef.current = offset

  const activeRectRef = useRef(activeRect)
  activeRectRef.current = activeRect

  const panRef = useRef<{ px: number; py: number; ox: number; oy: number } | null>(null)
  const spaceRef = useRef(false)
  spaceRef.current = spaceHeld

  const chooseMode = useCallback((next: PanelMode) => {
    setMode(next)
    if (next === 'target') setActiveRect('target')
  }, [])

  const setView = useCallback((z: number, o: Point) => {
    zoomRef.current = z
    offsetRef.current = o
    setZoom(z)
    setOffset(o)
  }, [])

  const clampOffset = useCallback((o: Point, z: number): Point => {
    const el = stageRef.current
    if (!el) return o
    const b = contentBox(el)
    if (b.width <= 0 || b.height <= 0) return o
    const minX = b.width * (1 - z)
    const minY = b.height * (1 - z)
    return { x: clamp(o.x, minX, 0), y: clamp(o.y, minY, 0) }
  }, [])

  const zoomAt = useCallback(
    (targetZoom: number, sx: number, sy: number) => {
      const z = zoomRef.current
      const o = offsetRef.current
      const z2 = clamp(targetZoom, MIN_ZOOM, MAX_ZOOM)
      if (z2 === z) return
      const ratio = z2 / z
      const next = { x: sx - ratio * (sx - o.x), y: sy - ratio * (sy - o.y) }
      setView(z2, clampOffset(next, z2))
    },
    [clampOffset, setView]
  )

  const resetView = useCallback(() => setView(MIN_ZOOM, { x: 0, y: 0 }), [setView])

  useEffect(() => {
    const el = stageRef.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return
      e.preventDefault()
      const b = el.getBoundingClientRect()
      const factor = Math.exp(-e.deltaY * 0.0015)
      zoomAt(zoomRef.current * factor, e.clientX - b.left, e.clientY - b.top)
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [zoomAt, preview, hasSensor])

  useEffect(() => {
    setView(MIN_ZOOM, { x: 0, y: 0 })
  }, [preview, width, height, setView])

  useEffect(() => {
    const isField = (t: EventTarget | null) => {
      const el = t as HTMLElement | null
      const tag = el?.tagName
      return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT'
    }
    const down = (e: KeyboardEvent) => {
      if (e.code !== 'Space' || isField(e.target)) return
      e.preventDefault()
      setSpaceHeld(true)
    }
    const up = (e: KeyboardEvent) => {
      if (e.code !== 'Space') return
      setSpaceHeld(false)
    }
    window.addEventListener('keydown', down)
    window.addEventListener('keyup', up)
    return () => {
      window.removeEventListener('keydown', down)
      window.removeEventListener('keyup', up)
    }
  }, [])

  const toSource = useCallback(
    (clientX: number, clientY: number): [number, number] => {
      const el = stageRef.current
      if (!el || !hasSensor) return [0, 0]
      const box = contentBox(el)
      if (box.width <= 0 || box.height <= 0) return [0, 0]
      const sx = clientX - box.left
      const sy = clientY - box.top
      const z = zoomRef.current
      const o = offsetRef.current
      const cx = (sx - o.x) / z
      const cy = (sy - o.y) / z
      return [(cx / box.width) * width, (cy / box.height) * height]
    },
    [hasSensor, width, height]
  )

  const screenScale = useCallback((): number => {
    const el = stageRef.current
    if (!el || !hasSensor) return 0
    const box = contentBox(el)
    return (box.width / width) * zoomRef.current
  }, [hasSensor, width])

  const handleTol = useCallback((): number => {
    const scale = screenScale()
    if (!(scale > 0)) return 0
    return HANDLE_PX / scale
  }, [screenScale])

  const handleAt = useCallback(
    (x: number, y: number, tol: number): { rect: RoiRectId; handle: RoiHandle } | null => {
      const scale = screenScale()
      const px = x * scale
      const py = y * scale
      const hits: Array<{ rect: RoiRectId; handle: RoiHandle; dist: number; active: boolean }> = []
      const consider = (rect: RoiRectId, r: Rect | null): void => {
        if (!r) return
        const hit = hitRect(r, x, y, tol)
        if (!hit || hit === 'inside') return
        const [hx, hy] = handleCenter(r, hit)
        hits.push({
          rect,
          handle: hit,
          dist: Math.hypot(hx * scale - px, hy * scale - py),
          active: rect === activeRectRef.current
        })
      }
      consider('target', editor.liveTarget)
      consider('search', editor.liveSearch)
      if (hits.length === 0) return null
      let best = hits[0]
      for (const h of hits) {
        if (h.dist < best.dist || (h.dist === best.dist && h.active && !best.active)) best = h
      }
      return { rect: best.rect, handle: best.handle }
    },
    [editor.liveTarget, editor.liveSearch, screenScale]
  )

  const beginPan = useCallback((e: ReactPointerEvent<HTMLDivElement>) => {
    const o = offsetRef.current
    panRef.current = { px: e.clientX, py: e.clientY, ox: o.x, oy: o.y }
    setPanning(true)
  }, [])

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    const el = stageRef.current
    if (!el) return
    const middle = e.button === 1
    if (!middle && e.button !== 0) return

    el.setPointerCapture(e.pointerId)

    if (middle || spaceRef.current) {
      e.preventDefault()
      beginPan(e)
      return
    }
    if (!hasSensor) return

    const [x, y] = toSource(e.clientX, e.clientY)
    const tol = handleTol()

    const hit = handleAt(x, y, tol)
    if (hit) {
      e.preventDefault()
      setActiveRect(hit.rect)
      editor.begin('resize', hit.rect, x, y, hit.handle)
      return
    }

    e.preventDefault()
    if (mode === 'pan') {
      beginPan(e)
      return
    }
    setActiveRect('target')
    editor.begin('draw', 'target', x, y)
  }

  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (panRef.current) {
      const p = panRef.current
      setOffset(clampOffset({ x: p.ox + (e.clientX - p.px), y: p.oy + (e.clientY - p.py) }, zoomRef.current))
      return
    }
    if (editor.dragging) {
      const [x, y] = toSource(e.clientX, e.clientY)
      editor.move(x, y)
      return
    }
    if (!hasSensor) return
    const [x, y] = toSource(e.clientX, e.clientY)
    const tol = handleTol()
    const hit = handleAt(x, y, tol)
    if (hit) setHoverCursor(HANDLE_CURSOR[hit.handle])
    else setHoverCursor(mode === 'pan' ? 'grab' : 'crosshair')
  }

  const endPointer = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (panRef.current) {
      panRef.current = null
      setPanning(false)
    } else {
      editor.end()
    }
    const el = stageRef.current
    if (el && el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId)
  }

  const zoomByStep = (factor: number) => {
    const box = stageRef.current?.getBoundingClientRect()
    const cx = box ? box.width / 2 : 0
    const cy = box ? box.height / 2 : 0
    zoomAt(zoomRef.current * factor, cx, cy)
  }

  const resetToBest = () => {
    editor.resetToBest()
    chooseMode('target')
    const crop = bestCoverageRect(width, height, motion)
    if (!crop) {
      setCropNote({
        text: 'No usable motion data — using the full {size} frame.',
        vars: { size: `${round(width)}×${round(height)}` }
      })
      return
    }
    const margin = motionMargin(motion)
    setCropNote({
      text: 'Best crop {pos} · {size} px (max shift ±{shift}px, +{margin}px search margin).',
      vars: {
        pos: `${round(crop[0])},${round(crop[1])}`,
        size: `${round(crop[2])}×${round(crop[3])}`,
        shift: round(Math.abs(motion?.max_shift ?? 0)),
        margin
      }
    })
  }

  const stageCursor = panning ? 'grabbing' : spaceHeld ? 'grab' : hoverCursor

  return (
    <Card
      title={t('Region of Interest')}
      hint={t('target + search area')}
      actions={
        <div className="row" style={{ gap: 8 }}>
          <Badge tone={badgeTone}>
            {t('{used}/{total} frames usable', { used: usableFrames, total: totalFrames })}
          </Badge>
          <Button
            size="sm"
            variant="ghost"
            onClick={resetToBest}
            disabled={!hasSensor}
            title={t(
              'Largest fully-covered crop from inter-frame motion; falls back to the full frame'
            )}
          >
            {t('Reset to full frame')}
          </Button>
        </div>
      }
    >
      {!preview ? (
        <EmptyState icon="🔍" title={t('No preview')} hint={t('Add RAW frames to select a region.')} />
      ) : !hasSensor ? (
        <EmptyState icon="🔍" title={t('No frame dimensions')} hint={t('The selected frame reports no size.')} />
      ) : (
        <div className="stack">
          <div className="roi-toolbar">
            <div className="roi-toolbar__group">
              <Tabs
                tabs={MODE_TABS.map((m) => ({ ...m, label: t(m.label) }))}
                active={mode}
                onChange={(id) => chooseMode(id as PanelMode)}
              />
              <span className="tiny faint">{t(MODE_HINT[mode])}</span>
            </div>
            <div className="roi-toolbar__group">
              <Button size="sm" variant="ghost" onClick={() => zoomByStep(1 / ZOOM_STEP)} disabled={zoom <= MIN_ZOOM} title={t('Zoom out')} aria-label={t('Zoom out')}>
                −
              </Button>
              <span className="roi-zoom__value mono tiny">{zoom.toFixed(2)}×</span>
              <Button size="sm" variant="ghost" onClick={() => zoomByStep(ZOOM_STEP)} disabled={zoom >= MAX_ZOOM} title={t('Zoom in')} aria-label={t('Zoom in')}>
                +
              </Button>
              <Button size="sm" variant="ghost" onClick={resetView} disabled={zoom === MIN_ZOOM && offset.x === 0 && offset.y === 0} title={t('Fit to view')}>
                {t('Fit')}
              </Button>
            </div>
          </div>

          {cropNote && <div className="roi-cropnote tiny faint">{t(cropNote.text, cropNote.vars)}</div>}

          <div
            ref={stageRef}
            className={`roi-stage${editor.dragging ? ' roi-stage--dragging' : ''}${panning ? ' roi-stage--panning' : ''}`}
            style={{ aspectRatio: `${width} / ${height}`, cursor: stageCursor }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={endPointer}
            onPointerCancel={endPointer}
            onDoubleClick={mode === 'pan' ? resetView : undefined}
          >
            <div
              className="roi-content"
              style={
                {
                  transform: `translate(${offset.x}px, ${offset.y}px) scale(${zoom})`,
                  '--roi-handle-scale': String(1 / zoom)
                } as CSSProperties
              }
            >
              <img src={preview} alt={t('reference frame preview')} draggable={false} />
              <div className="roi-overlay">
                {editor.liveSearch && (
                  <RoiBox
                    rect={editor.liveSearch}
                    kind="search"
                    sensorWidth={width}
                    sensorHeight={height}
                    active={activeRect === 'search'}
                  />
                )}
                {editor.liveTarget && (
                  <RoiBox
                    rect={editor.liveTarget}
                    kind="target"
                    sensorWidth={width}
                    sensorHeight={height}
                    active={activeRect === 'target'}
                  />
                )}
              </div>
            </div>
          </div>

          <div className="roi-readouts">
            <RoiReadout
              kind="target"
              rect={editor.liveTarget}
              sensorWidth={width}
              sensorHeight={height}
              onChange={(rect) => editor.setRect('target', rect)}
              onClear={() => editor.clear('target')}
            />
            <RoiReadout
              kind="search"
              rect={editor.liveSearch}
              sensorWidth={width}
              sensorHeight={height}
              onChange={(rect) => editor.setRect('search', rect)}
              onClear={() => editor.clear('search')}
            />
          </div>
        </div>
      )}
    </Card>
  )
}
