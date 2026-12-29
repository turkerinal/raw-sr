import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { isTauri } from '@tauri-apps/api/core'
import { getCurrentWebview } from '@tauri-apps/api/webview'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { api } from './api/client'
import { errorMessage } from './api/invoke'
import type {
  AnalyzeResponse,
  FrameInfo,
  JobStatus,
  Rect,
  RejectedFile,
  ResultPayload,
  ViewTransform
} from './api/types'
import { Button, IconButton, ProgressBar, useToast } from './ui'
import { FilePanel } from './features/files/FilePanel'
import { ROIPanel } from './features/roi/ROIPanel'
import { ProcessPanel } from './features/process/ProcessPanel'
import { ResultPanel } from './features/result/ResultPanel'
import { LANGS, rich, setLang, t, tMessage, useLang } from './i18n'
import { installMenuEntry, menuEntryMissing, openRawFiles, revealExport, saveTiff, showAbout } from './native'
import appIcon from './assets/icon.svg'

const DEFAULT_VIEW: ViewTransform = { gamma: 2.2, brightness: 0, contrast: 1 }

type GpuMode = 'auto' | 'on' | 'off'
const GPU_MODES: GpuMode[] = ['auto', 'on', 'off']
const GPU_MODE_STORAGE_KEY = 'rawsr.gpuMode'

function loadGpuMode(): GpuMode {
  try {
    const saved = window.localStorage.getItem(GPU_MODE_STORAGE_KEY)
    if (saved === 'on' || saved === 'off') return saved
  } catch {
  }
  return 'auto'
}

type GhostMode = 'auto' | 'on' | 'off'
const GHOST_MODES: GhostMode[] = ['auto', 'on', 'off']
const GHOST_MODE_STORAGE_KEY = 'rawsr.ghostMode'

function loadGhostMode(): GhostMode {
  try {
    const saved = window.localStorage.getItem(GHOST_MODE_STORAGE_KEY)
    if (saved === 'on' || saved === 'off') return saved
  } catch {
  }
  return 'auto'
}

interface Capabilities {
  gpu: boolean
  device: string | null
  engineDecision: 'gpu' | 'cpu' | null
  engineReason: string | null
}

interface PhaseMessage {
  text: string
  error?: string
}

function errorText(e: unknown): string {
  return tMessage(errorMessage(e))
}

export function App() {
  const { toast } = useToast()
  const desktop = isTauri()
  const [frameless, setFrameless] = useState(false)

  const [frames, setFrames] = useState<FrameInfo[]>([])
  const [rejected, setRejected] = useState<RejectedFile[]>([])
  const [pendingImports, setPendingImports] = useState(0)
  const pendingImportsRef = useRef(0)
  const [draggingFiles, setDraggingFiles] = useState(false)
  const loadingFiles = pendingImports > 0
  const [excluded, setExcluded] = useState<Set<string>>(new Set())

  const [targetRoi, setTargetRoi] = useState<Rect | null>(null)
  const [searchArea, setSearchArea] = useState<Rect | null>(null)
  const [srRatio, setSrRatio] = useState(2)
  const [selectedId, setSelectedId] = useState<string | null>(null)

  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null)

  const [busy, setBusy] = useState(false)
  const processing = useRef(false)
  const [lastJobId, setLastJobId] = useState<string | null>(null)
  const [progress, setProgress] = useState(0)
  const [progressMessage, setProgressMessage] = useState('Ready.')
  const cancelRef = useRef(false)

  const [gpuMode, setGpuMode] = useState<GpuMode>(loadGpuMode)
  useEffect(() => {
    try {
      window.localStorage.setItem(GPU_MODE_STORAGE_KEY, gpuMode)
    } catch {
    }
  }, [gpuMode])
  const capabilities = useCapabilities()

  const [ghostMode, setGhostMode] = useState<GhostMode>(loadGhostMode)
  useEffect(() => {
    try {
      window.localStorage.setItem(GHOST_MODE_STORAGE_KEY, ghostMode)
    } catch {
    }
  }, [ghostMode])

  const [result, setResult] = useState<ResultPayload | null>(null)
  const [viewTransform, setViewTransform] = useState<ViewTransform>(DEFAULT_VIEW)
  const pendingRender = useRef<{ jobId: string; transform: ViewTransform } | null>(null)
  const rendering = useRef(false)

  const [phase, setPhase] = useState<'idle' | 'complete' | 'error' | 'cancelled' | 'hidden'>(
    'idle'
  )
  const [phaseMessage, setPhaseMessage] = useState<PhaseMessage>({ text: '' })
  const completeTimerRef = useRef<number | null>(null)

  const activePaths = useMemo(
    () => frames.filter((f) => !excluded.has(f.id)).map((f) => f.path),
    [frames, excluded]
  )

  const selectedFrame = frames.find((f) => f.id === selectedId) ?? frames[0] ?? null

  useEffect(() => {
    if (!frames.length) {
      setSelectedId(null)
      return
    }
    setSelectedId((prev) => (prev && frames.some((f) => f.id === prev) ? prev : frames[0].id))
  }, [frames])

  useEffect(
    () => () => {
      if (completeTimerRef.current) window.clearTimeout(completeTimerRef.current)
    },
    []
  )

  const perFrame: Record<string, { used: boolean; zncc: number }> | null = result
    ? Object.fromEntries(
        result.alignment.per_frame.map((a) => [a.id, { used: a.used, zncc: a.zncc }])
      )
    : null

  const importPaths = useCallback(async (paths: string[]) => {
    if (processing.current || !paths.length) return
    setPendingImports(++pendingImportsRef.current)
    try {
      const res = await api.addFiles(paths)
      setFrames((prev) => {
        const byPath = new Map(prev.map((frame) => [frame.path, frame]))
        for (const frame of res.frames) {
          if (!byPath.has(frame.path)) byPath.set(frame.path, frame)
        }
        return [...byPath.values()]
      })
      setRejected((prev) => [...prev, ...res.rejected])
      if (res.rejected.length) {
        toast(t('{n} file(s) rejected — not RAW or unreadable.', { n: res.rejected.length }), 'error')
      }
    } catch (e) {
      toast(t('Failed to load files: {error}', { error: errorText(e) }), 'error')
    } finally {
      setPendingImports(--pendingImportsRef.current)
    }
  }, [toast])

  const addFiles = useCallback(async () => {
    if (processing.current || pendingImportsRef.current) return
    if (!desktop) {
      toast(t('Native file dialog is only available in the desktop app.'), 'error')
      return
    }
    try {
      await importPaths(await openRawFiles(t('Select RAW burst'), t('RAW images')))
    } catch (e) {
      toast(t('Failed to load files: {error}', { error: errorText(e) }), 'error')
    }
  }, [desktop, importPaths, toast])

  useEffect(() => {
    if (!desktop) return
    let active = true
    void getCurrentWindow().isDecorated().then((decorated) => {
      if (active) setFrameless(!decorated)
    }).catch(console.error)
    const subscription = getCurrentWebview().onDragDropEvent(({ payload }) => {
      if (!active) return
      if (payload.type === 'enter' && !processing.current) setDraggingFiles(true)
      if (payload.type === 'leave' || payload.type === 'drop') setDraggingFiles(false)
      if (payload.type === 'drop') void importPaths(payload.paths)
    })
    void subscription.catch(console.error)
    return () => {
      active = false
      void subscription.then((unlisten) => unlisten(), () => {})
    }
  }, [desktop, importPaths])

  useWindowShortcuts(desktop)

  const removeFile = useCallback((id: string) => {
    setFrames((prev) => prev.filter((f) => f.id !== id))
    setExcluded((prev) => {
      if (!prev.has(id)) return prev
      const next = new Set(prev)
      next.delete(id)
      return next
    })
  }, [])

  const toggleBlur = useCallback((id: string) => {
    setExcluded((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }, [])

  const selectFrame = useCallback((id: string) => setSelectedId(id), [])

  useEffect(() => {
    if (!activePaths.length) {
      setAnalysis(null)
      return
    }
    if (busy || loadingFiles) return
    let active = true
    const handle = window.setTimeout(async () => {
      if (processing.current || pendingImportsRef.current) return
      try {
        const res = await api.analyze({
          paths: activePaths,
          target_roi: targetRoi,
          search_area: searchArea,
          sr_ratio: srRatio
        })
        if (active && !processing.current) setAnalysis(res)
      } catch (e) {
        if (active && !processing.current) {
          toast(t('Analysis failed: {error}', { error: errorText(e) }), 'error')
        }
      }
    }, 350)
    return () => {
      active = false
      window.clearTimeout(handle)
    }
  }, [activePaths, targetRoi, searchArea, srRatio, busy, loadingFiles, toast])

  const process = useCallback(async () => {
    if (processing.current || pendingImportsRef.current || !activePaths.length) return
    processing.current = true
    setDraggingFiles(false)
    if (completeTimerRef.current) {
      window.clearTimeout(completeTimerRef.current)
      completeTimerRef.current = null
    }
    setPhase('idle')
    setPhaseMessage({ text: '' })
    setBusy(true)
    pendingRender.current = null
    setResult(null)
    setProgress(0)
    setProgressMessage('Starting…')
    cancelRef.current = false
    try {
      const { job_id } = await api.process({
        paths: activePaths,
        target_roi: targetRoi ?? undefined,
        sr_ratio: srRatio,
        registration: 'homography',
        exclude: Array.from(excluded),
        use_opencl: gpuMode === 'auto' ? null : gpuMode === 'on',
        robust_fusion: ghostMode === 'auto' ? null : ghostMode === 'on'
      })
      setLastJobId(job_id)
      let cancelSent = false
      let cancelFailed = false
      let statusFailed = false
      for (;;) {
        if (cancelRef.current && !cancelSent) {
          try {
            cancelSent = (await api.cancel(job_id)).cancelled
          } catch (e) {
            if (!cancelFailed) {
              toast(t('Could not cancel processing: {error}', { error: errorText(e) }), 'error')
            }
            cancelFailed = true
          }
        }
        let st: JobStatus
        try {
          st = await api.jobStatus(job_id)
          statusFailed = false
        } catch (e) {
          if (errorMessage(e) === 'Unknown job') throw e
          if (!statusFailed) {
            toast(t('Could not check processing status: {error}', { error: errorText(e) }), 'error')
          }
          statusFailed = true
          await new Promise((r) => window.setTimeout(r, 400))
          continue
        }
        setProgress(st.progress)
        setProgressMessage(cancelRef.current ? 'Cancelling…' : st.message)
        if (st.state === 'done') {
          const payload = await api.result(job_id)
          setResult(payload)
          setViewTransform(payload.view_transform)
          setProgressMessage('Processing complete')
          setPhase('complete')
          setPhaseMessage({ text: 'Processing complete' })
          completeTimerRef.current = window.setTimeout(() => {
            setPhase('hidden')
            completeTimerRef.current = null
          }, 3500)
          break
        }
        if (st.state === 'error') {
          const memory = st.error_kind === 'memory'
          const detail = st.error ?? 'Processing failed'
          setProgressMessage(memory ? 'Not enough memory.' : 'Error.')
          setPhase('error')
          setPhaseMessage({
            text: memory ? 'Not enough memory: {error}' : 'Processing failed: {error}',
            error: detail
          })
          toast(
            t(memory ? 'Not enough memory: {error}' : 'Processing error: {error}', {
              error: tMessage(detail)
            }),
            'error'
          )
          break
        }
        if (st.state === 'cancelled') {
          setProgressMessage('Cancelled.')
          setPhase('cancelled')
          setPhaseMessage({ text: 'Processing cancelled.' })
          break
        }
        await new Promise((r) => window.setTimeout(r, 400))
      }
    } catch (e) {
      toast(t('Processing error: {error}', { error: errorText(e) }), 'error')
      setProgressMessage('Error.')
      setPhase('error')
      setPhaseMessage({ text: 'Processing failed: {error}', error: errorMessage(e) })
    } finally {
      processing.current = false
      setBusy(false)
    }
  }, [activePaths, targetRoi, srRatio, excluded, gpuMode, ghostMode, toast])

  const cancel = useCallback(() => {
    cancelRef.current = true
    setProgressMessage('Cancelling…')
  }, [])

  const onViewTransformChange = useCallback(
    async (vt: ViewTransform) => {
      if (processing.current || !result || !lastJobId) return
      setViewTransform(vt)
      pendingRender.current = { jobId: lastJobId, transform: vt }
      if (rendering.current) return
      rendering.current = true
      try {
        while (pendingRender.current) {
          const request: { jobId: string; transform: ViewTransform } = pendingRender.current
          try {
            const rendered = await api.render(request.jobId, request.transform)
            if (pendingRender.current === request) {
              setResult((prev) => prev && { ...prev, images: rendered })
            }
          } catch (e) {
            if (pendingRender.current === request) {
              toast(t('Render failed: {error}', { error: errorText(e) }), 'error')
            }
          }
          if (pendingRender.current === request) pendingRender.current = null
        }
      } finally {
        rendering.current = false
      }
    },
    [result, lastJobId, toast]
  )

  const doExport = useCallback(
    async (kind: 'master' | 'baked') => {
      if (!result || !lastJobId) return
      if (!desktop) {
        toast(t('Export is only available in the desktop app.'), 'error')
        return
      }
      const suggested = kind === 'master' ? 'sr_master.tiff' : 'sr_baked.tiff'
      let output: string
      try {
        const selected = await saveTiff(suggested)
        if (!selected) return
        output = selected
        await api.export({
          job_id: lastJobId,
          kind,
          output_path: output,
          view_transform: kind === 'baked' ? viewTransform : undefined
        })
      } catch (e) {
        toast(t('Export failed: {error}', { error: errorText(e) }), 'error')
        return
      }
      toast(t('Saved to {path}', { path: output }), 'ok')
      try {
        await revealExport(output)
      } catch (e) {
        toast(t('Could not reveal the saved file: {error}', { error: errorText(e) }), 'error')
      }
    },
    [desktop, result, lastJobId, viewTransform, toast]
  )

  const health = useHealth()
  const lang = useLang()
  const healthText = t(
    health === 'ok' ? 'Engine ready' : health === 'down' ? 'Engine offline' : 'Connecting…'
  )
  const phaseText = t(phaseMessage.text, { error: tMessage(phaseMessage.error ?? '') })

  return (
    <div className="app-shell">
      <header className="app-header" data-tauri-drag-region={frameless ? 'deep' : undefined}>
        <div className="brand">
          <img className="brand-mark" src={appIcon} alt="" />
          <div className="brand-text">
            <h1>raw-sr</h1>
            <small title={t('Classical multi-frame SR — no AI')}>
              {t('RAW Multi-Frame Super-Resolution')}
            </small>
          </div>
        </div>
        <div className="spacer" />
        <GpuModeControl mode={gpuMode} onChange={setGpuMode} capabilities={capabilities} />
        <GhostModeControl mode={ghostMode} onChange={setGhostMode} />
        <span className="app-header__sep" aria-hidden="true" />
        <span
          className={`engine-status engine-status--${health}`}
          title={healthText}
          data-tauri-drag-region="false"
        >
          <span>{healthText}</span>
        </span>
        <Segmented
          label={t('Language')}
          options={LANGS.map((l) => ({ id: l, label: l.toUpperCase() }))}
          active={lang}
          onChange={setLang}
        />
        <IconButton
          title={t('About raw-sr')}
          onClick={() => {
            if (!desktop) return
            void showAbout(t).catch((e) => {
              toast(t('Could not open the About dialog: {error}', { error: errorText(e) }), 'error')
            })
          }}
        >
          ⓘ
        </IconButton>
        <Button variant="primary" onClick={addFiles} disabled={busy || loadingFiles}>
          {t('Add RAW Files…')}
        </Button>
        {frameless && <WindowControls />}
      </header>

      <MenuEntryPrompt />

      {draggingFiles && (
        <div className="file-drop" role="status">
          <span>{t('Drop RAW files to add them')}</span>
        </div>
      )}

      {busy || phase !== 'hidden' ? (
        <div className="warning-slot" style={{ margin: '8px 20px 0' }}>
          {busy ? (
            <ProgressBar
              value={progress}
              label={tMessage(progressMessage)}
              indeterminate={busy && progress === 0}
            />
          ) : phase === 'complete' ? (
            <div
              className="warning-banner"
              style={{
                background: 'rgba(56, 193, 114, .1)',
                borderColor: 'rgba(56, 193, 114, .4)',
                color: 'var(--ok)'
              }}
            >
              <span aria-hidden="true">✓</span>
              <span>{phaseText}</span>
            </div>
          ) : phase === 'error' ? (
            <div
              className="warning-banner"
              style={{
                background: 'rgba(239, 83, 80, .09)',
                borderColor: 'rgba(239, 83, 80, .4)',
                color: '#f1a3a1'
              }}
            >
              <span aria-hidden="true">⚠</span>
              <span>{phaseText}</span>
            </div>
          ) : phase === 'cancelled' ? (
            <div className="warning-banner" style={{ color: '#f4d58a' }}>
              <span aria-hidden="true">⚠</span>
              <span>{phaseText}</span>
            </div>
          ) : (
            <div className="warning-banner">
              <span>⚠</span>
              <span>
                {rich(
                  t(
                    'Designed for **static scenes** photographed with a moving camera. It does not produce reliable results for moving subjects (vehicles, people, animals, water, foliage in wind).'
                  )
                )}
              </span>
            </div>
          )}
        </div>
      ) : null}

      <div className="app-body">
        <div className="col col--left stack">
          <FilePanel
            frames={frames}
            rejected={rejected}
            loading={loadingFiles}
            busy={busy}
            excluded={excluded}
            selectedId={selectedId}
            perFrame={perFrame}
            onAddFiles={addFiles}
            onRemoveFile={removeFile}
            onToggleBlur={toggleBlur}
            onSelectFrame={selectFrame}
          />
          <ProcessPanel
            srRatio={srRatio}
            onSrRatioChange={setSrRatio}
            achievable={analysis?.sr_ratio.achievable ?? null}
            motion={analysis?.motion ?? null}
            busy={busy}
            progress={progress}
            progressMessage={progressMessage}
            canProcess={activePaths.length > 0 && !busy && !loadingFiles}
            onProcess={process}
            onCancel={cancel}
          />
        </div>

        <div className="col col--right">
          <ROIPanel
            preview={selectedFrame?.preview ?? null}
            width={selectedFrame?.width ?? 0}
            height={selectedFrame?.height ?? 0}
            targetRoi={targetRoi}
            searchArea={searchArea}
            motion={analysis?.motion ?? null}
            onChange={(t, s) => {
              setTargetRoi(t)
              setSearchArea(s)
            }}
            usableFrames={analysis?.usable_frames ?? 0}
            totalFrames={analysis?.total_frames ?? frames.length}
          />
          <ResultPanel
            result={result}
            viewTransform={viewTransform}
            onViewTransformChange={onViewTransformChange}
            onExport={doExport}
            busy={busy}
          />
        </div>
      </div>
    </div>
  )
}

function GpuModeControl({
  mode,
  onChange,
  capabilities
}: {
  mode: GpuMode
  onChange(mode: GpuMode): void
  capabilities: Capabilities | null
}) {
  const hint = (() => {
    const parts: string[] = []
    if (capabilities?.device) parts.push(t('GPU adapter: {device}.', { device: capabilities.device }))
    parts.push(
      t(
        'GPU acceleration: Auto lets the engine choose; On requests the GPU; Off uses the CPU.'
      )
    )
    if (capabilities?.engineDecision === 'cpu') {
      const why = capabilities.engineReason ? ` — ${tMessage(capabilities.engineReason)}` : ''
      parts.push(`${t('Engine: CPU')}${why}.`)
    } else if (capabilities?.engineDecision === 'gpu' && capabilities.engineReason) {
      parts.push(`${t('Engine: GPU')} — ${tMessage(capabilities.engineReason)}.`)
    }
    return parts.join(' ')
  })()
  return (
    <div className="header-control" title={hint} data-tauri-drag-region="false">
      <span className="header-control__label">
        GPU{capabilities ? (capabilities.gpu ? ' ✓' : ' —') : ''}
      </span>
      <Segmented
        label={t('GPU mode')}
        options={GPU_MODES.map((m) => ({ id: m, label: t(MODE_LABEL[m]) }))}
        active={mode}
        onChange={onChange}
      />
    </div>
  )
}

function GhostModeControl({
  mode,
  onChange
}: {
  mode: GhostMode
  onChange(mode: GhostMode): void
}) {
  const hint = t(
    'Ghost suppression (robust fusion): across-frame Tukey weights down-weight pixels that disagree with the burst, removing ghost trails from a moving subject or parallax. Auto = only suppress when a moving subject is detected; On = always robust weights; Off = plain fusion. Robust weights can cost some fine detail on a still scene, so Auto stays honest.'
  )
  return (
    <div className="header-control" title={hint} data-tauri-drag-region="false">
      <span className="header-control__label">{t('Ghost suppression')}</span>
      <Segmented
        label={t('Ghost suppression mode')}
        options={GHOST_MODES.map((m) => ({ id: m, label: t(MODE_LABEL[m]) }))}
        active={mode}
        onChange={onChange}
      />
    </div>
  )
}

const MODE_LABEL = { auto: 'Auto', on: 'On', off: 'Off' } as const

function Segmented<T extends string>({
  label,
  options,
  active,
  onChange
}: {
  label: string
  options: Array<{ id: T; label: string }>
  active: T
  onChange(id: T): void
}) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          className={o.id === active ? 'is-active' : ''}
          aria-pressed={o.id === active}
          onClick={() => onChange(o.id)}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

function useWindowShortcuts(desktop: boolean) {
  useEffect(() => {
    if (!desktop) return
    const appWindow = getCurrentWindow()
    const webview = getCurrentWebview()
    const mac = /^Mac/.test(navigator.platform)
    let zoom = 0
    const shortcut = (event: KeyboardEvent) => {
      const key = event.key.toLowerCase()
      if (key === 'f11') {
        event.preventDefault()
        if (!event.repeat) {
          void appWindow.isFullscreen().then((full) => appWindow.setFullscreen(!full)).catch(console.error)
        }
        return
      }
      const primaryModifier = mac ? event.metaKey && !event.ctrlKey : event.ctrlKey && !event.metaKey
      if (!primaryModifier || event.altKey) return
      if (key === 'q' && !mac) {
        event.preventDefault()
        if (!event.repeat) void appWindow.close().catch(console.error)
        return
      }
      if (!['+', '=', '-', '0'].includes(key)) return
      event.preventDefault()
      zoom = key === '0' ? 0 : Math.min(4, Math.max(-3, zoom + (key === '-' ? -0.5 : 0.5)))
      void webview.setZoom(1.2 ** zoom).catch(console.error)
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  }, [desktop])
}

function WindowControls() {
  const [maximized, setMaximized] = useState(false)
  const [appWindow] = useState(getCurrentWindow)

  useEffect(() => {
    let active = true
    const update = async () => {
      const expanded = (await appWindow.isFullscreen()) || (await appWindow.isMaximized())
      if (active) setMaximized(expanded)
    }
    const refresh = () => void update().catch(console.error)
    const subscription = appWindow.onResized(refresh)
    void subscription.then(refresh, console.error)
    return () => {
      active = false
      void subscription.then((unlisten) => unlisten(), () => {})
    }
  }, [appWindow])

  useEffect(() => {
    document.body.classList.toggle('has-window-edge', !maximized)
    return () => document.body.classList.remove('has-window-edge')
  }, [maximized])

  const toggleMaximized = async () => {
    if (await appWindow.isFullscreen()) await appWindow.setFullscreen(false)
    else await appWindow.toggleMaximize()
  }
  const maximizeLabel = t(maximized ? 'Restore' : 'Maximize')
  return (
    <div className="window-controls">
      <button
        type="button"
        title={t('Minimize')}
        aria-label={t('Minimize')}
        onClick={() => void appWindow.minimize().catch(console.error)}
      >
        <svg viewBox="0 0 12 12" aria-hidden="true">
          <path d="M2 6.5h8" />
        </svg>
      </button>
      <button
        type="button"
        title={maximizeLabel}
        aria-label={maximizeLabel}
        onClick={() => void toggleMaximized().catch(console.error)}
      >
        <svg viewBox="0 0 12 12" aria-hidden="true">
          {maximized ? (
            <path d="M4 4V2.5h5.5V8H8M2.5 4H8v5.5H2.5z" />
          ) : (
            <path d="M2.5 2.5h7v7h-7z" />
          )}
        </svg>
      </button>
      <button
        type="button"
        className="window-controls__close"
        title={t('Close')}
        aria-label={t('Close')}
        onClick={() => void appWindow.close().catch(console.error)}
      >
        <svg viewBox="0 0 12 12" aria-hidden="true">
          <path d="M2.5 2.5l7 7M9.5 2.5l-7 7" />
        </svg>
      </button>
    </div>
  )
}

const MENU_PROMPT_STORAGE_KEY = 'rawsr.menuPromptDismissed'

function MenuEntryPrompt() {
  const { toast } = useToast()
  const [visible, setVisible] = useState(false)

  useEffect(() => {
    let alive = true
    let dismissed = false
    try {
      dismissed = window.localStorage.getItem(MENU_PROMPT_STORAGE_KEY) === '1'
    } catch {
    }
    if (!dismissed && isTauri()) {
      void menuEntryMissing().then((missing) => {
        if (alive) setVisible(missing)
      }).catch(console.error)
    }
    return () => {
      alive = false
    }
  }, [])

  if (!visible) return null

  const dismiss = () => {
    setVisible(false)
    try {
      window.localStorage.setItem(MENU_PROMPT_STORAGE_KEY, '1')
    } catch {
    }
  }
  const install = async () => {
    try {
      await installMenuEntry()
      setVisible(false)
      toast(t('raw-sr was added to the application menu.'), 'ok')
    } catch (e) {
      toast(t('Could not add the menu entry: {error}', { error: errorText(e) }), 'error')
    }
  }
  return (
    <div className="menu-prompt">
      <span>{t('Add raw-sr to your application menu, with its icon?')}</span>
      <Button size="sm" variant="primary" onClick={() => void install()}>
        {t('Add to menu')}
      </Button>
      <Button size="sm" variant="ghost" onClick={dismiss}>
        {t('Not now')}
      </Button>
    </div>
  )
}

function useCapabilities(): Capabilities | null {
  const [caps, setCaps] = useState<Capabilities | null>(null)
  useEffect(() => {
    let alive = true
    ;(async () => {
      try {
        const body = (await api.capabilities()) as {
          wgpu?: unknown
          wgpu_device?: unknown
          opencl?: unknown
          opencl_device?: unknown
          engine_status?: unknown
        }
        const engine = (body.engine_status ?? {}) as {
          gate_decision?: unknown
          gate_reason?: unknown
          gpu_device?: unknown
        }
        const engineDecision =
          engine.gate_decision === 'gpu' || engine.gate_decision === 'cpu'
            ? engine.gate_decision
            : null
        const gpu =
          engineDecision !== null
            ? engineDecision === 'gpu' && body.wgpu !== false
            : typeof body.wgpu === 'boolean'
              ? body.wgpu
              : body.opencl === true
        const pickDevice = (...values: unknown[]) => {
          for (const value of values) {
            if (typeof value === 'string' && value) return value
          }
          return null
        }
        const device = gpu
          ? pickDevice(engine.gpu_device, body.wgpu_device, body.opencl_device)
          : null
        if (alive) {
          setCaps({
            gpu,
            device,
            engineDecision,
            engineReason:
              typeof engine.gate_reason === 'string' && engine.gate_reason
                ? engine.gate_reason
                : null
          })
        }
      } catch {
      }
    })()
    return () => {
      alive = false
    }
  }, [])
  return caps
}

function useHealth(): 'ok' | 'down' | 'connecting' {
  const [state, setState] = useState<'ok' | 'down' | 'connecting'>('connecting')
  useEffect(() => {
    let alive = true
    const check = async () => {
      try {
        const health = await api.health()
        if (alive) setState(health.status === 'ok' ? 'ok' : 'down')
      } catch {
        if (alive) setState('down')
      }
    }
    check()
    const t = window.setInterval(check, 5000)
    return () => {
      alive = false
      window.clearInterval(t)
    }
  }, [])
  return state
}
