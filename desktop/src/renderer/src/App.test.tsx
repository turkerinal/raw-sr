import { emit, TauriEvent } from '@tauri-apps/api/event'
import { clearMocks, mockIPC, mockWindows } from '@tauri-apps/api/mocks'
import { act, StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, test, vi } from 'vitest'
import { App } from './App'
import { setLang } from './i18n'
import { ToastProvider } from './ui'

test('handles native drop, window controls, and a language switch in the React shell', async () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('isTauri', true)
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  mockWindows('main')
  const paths = ['/photos/handheld.dng']
  const position = { x: 30, y: 30 }
  let maximized = false
  const invoke = vi.fn((command: string, _args: unknown) => {
    switch (command) {
      case 'health':
        return { status: 'ok', version: '0.5.0-beta.1' }
      case 'capabilities':
        return { opencl: false }
      case 'plugin:window|is_maximized':
        return maximized
      case 'plugin:window|toggle_maximize':
        maximized = !maximized
        return
      case 'add_files':
        return {
          frames: [{ id: '13', path: paths[0], name: 'handheld.dng', width: 96, height: 80 }],
          rejected: []
        }
      default:
        return false
    }
  })
  mockIPC(invoke, { shouldMockEvents: true })
  setLang('en')

  const container = document.createElement('div')
  document.body.append(container)
  const root = createRoot(container)
  const button = (label: string) => container.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`)

  try {
    await act(async () => root.render(<StrictMode><ToastProvider><App /></ToastProvider></StrictMode>))

    expect(container.textContent).toContain('Engine ready')
    expect(container.querySelector('header')?.getAttribute('data-tauri-drag-region')).toBe('deep')
    await act(async () => button('Maximize')?.click())
    await act(async () => emit(TauriEvent.WINDOW_RESIZED, { width: 1400, height: 900 }))
    expect(button('Restore')).not.toBeNull()

    await act(async () => emit(TauriEvent.DRAG_ENTER, { paths, position }))
    expect(container.querySelector('.file-drop')?.textContent).toBe('Drop RAW files to add them')
    await act(async () => emit(TauriEvent.DRAG_DROP, { paths, position }))
    expect(container.querySelector('.file-drop')).toBeNull()
    expect(invoke.mock.calls.filter(([command]) => command === 'add_files')).toEqual([
      ['add_files', { body: { paths } }]
    ])
    expect(container.textContent).toContain('handheld.dng')

    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="Language"] button')?.click())
    expect(document.documentElement.lang).toBe('tr')
    expect(document.title).toBe('raw-sr — RAW Çoklu Kare Süper Çözünürlük')
    expect(invoke).toHaveBeenCalledWith('plugin:window|set_title', { label: 'main', value: document.title })

    await act(async () => emit(TauriEvent.DRAG_ENTER, { paths, position }))
    expect(container.querySelector('.file-drop')?.textContent).toBe('Eklemek için RAW dosyalarını bırakın')
    await act(async () => emit(TauriEvent.DRAG_LEAVE))
    expect(container.querySelector('.file-drop')).toBeNull()
  } finally {
    await act(async () => root.unmount())
    setLang('en')
    container.remove()
    clearMocks()
    vi.unstubAllGlobals()
  }
})

function sampleResult(fused: string, before: string) {
  return {
    report: {
      used_frames: 2,
      total_frames: 2,
      ratio: 2,
      hr_shape: [16, 16, 3],
      roi: [0, 0, 8, 8],
      roi_clipped: false,
      low_coverage_warning: false,
      metrics: {
        hf_gain_db: 1.0,
        hf_gain_db_linear: 1.0,
        sharpness_ratio: 1.2,
        mean_shift_px: 0.5,
        max_shift_px: 1.0,
        registration: 'homography'
      }
    },
    images: { fused, before, width: 16, height: 16 },
    alignment: {
      score: 0.9,
      level: 'ok',
      message: 'Excellent alignment',
      mean_zncc: 0.95,
      min_zncc: 0.92,
      per_frame: [{ id: '13', shift: [0, 0], zncc: 0.95, residual: 0.1, used: true }],
      map: ''
    },
    view_transform: { gamma: 2.2, brightness: 0, contrast: 1 }
  }
}

test('blocks add/drop/analyze while busy, survives poll/cancel errors, and coalesces renders', async () => {
  vi.useFakeTimers()
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('isTauri', true)
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  mockWindows('main')
  const paths = ['/photos/handheld.dng']
  const extraPaths = ['/photos/extra.dng']
  const position = { x: 30, y: 30 }

  let statusCalls = 0
  let cancelCalls = 0
  const renderCalls: Array<{ gamma: number; brightness: number; contrast: number }> = []
  const renderResolvers: Array<(value: { fused: string; before: string; width: number; height: number }) => void> = []

  const invoke = vi.fn((command: string, args: unknown) => {
    switch (command) {
      case 'health':
        return { status: 'ok', version: '0.5.0-beta.1' }
      case 'capabilities':
        return { opencl: false }
      case 'add_files':
        return {
          frames: [{
            id: '13',
            path: paths[0],
            name: 'handheld.dng',
            width: 96,
            height: 80,
            thumbnail: 'data:image/png;base64,AA==',
            preview: 'data:image/png;base64,AA==',
            sharpness: 10,
            blurry: false
          }],
          rejected: []
        }
      case 'analyze':
        return {
          motion: { avg_shift: 0.5, max_shift: 1.0, sufficient: true, message: 'ok', shifts: [[0, 0]] },
          sr_ratio: { requested: 2, achievable: 2, coverage_fraction: 1, message: 'ok' },
          usable_frames: 1,
          total_frames: 1,
          per_frame_usable: [true]
        }
      case 'process':
        return { job_id: 'job-1' }
      case 'cancel':
        cancelCalls += 1
        if (cancelCalls === 1) return Promise.reject('transient cancel failure')
        return { cancelled: true }
      case 'job_status':
        statusCalls += 1
        if (statusCalls === 1) return Promise.reject('transient status failure')
        if (statusCalls === 2) return { state: 'running', progress: 40, message: 'Running', error: null }
        return { state: 'done', progress: 100, message: 'Done.', error: null }
      case 'result':
        return sampleResult('data:image/png;base64,INIT', 'data:image/png;base64,BEFORE')
      case 'render': {
        const body = (args as { body: { view_transform: { gamma: number; brightness: number; contrast: number } } }).body
        renderCalls.push(body.view_transform)
        return new Promise((resolve) => {
          renderResolvers.push(resolve)
        })
      }
      default:
        return false
    }
  })
  mockIPC(invoke, { shouldMockEvents: true })
  setLang('en')

  const container = document.createElement('div')
  document.body.append(container)
  const root = createRoot(container)
  const findButton = (text: string) =>
    Array.from(container.querySelectorAll('button')).find((b) => b.textContent?.trim() === text)

  try {
    await act(async () => root.render(<ToastProvider><App /></ToastProvider>))
    await act(async () => emit(TauriEvent.DRAG_DROP, { paths, position }))
    expect(invoke.mock.calls.filter(([c]) => c === 'add_files')).toHaveLength(1)

    await act(async () => {
      findButton('Process')?.click()
    })

    expect(findButton('Add RAW Files…')?.disabled).toBe(true)
    await act(async () => emit(TauriEvent.DRAG_ENTER, { paths: extraPaths, position }))
    expect(container.querySelector('.file-drop')).toBeNull()
    await act(async () => emit(TauriEvent.DRAG_DROP, { paths: extraPaths, position }))
    expect(invoke.mock.calls.filter(([c]) => c === 'add_files')).toHaveLength(1)

    await act(async () => {
      findButton('Cancel')?.click()
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400)
    })
    expect(statusCalls).toBe(2)
    expect(cancelCalls).toBe(1)
    expect(invoke.mock.calls.filter(([c]) => c === 'analyze')).toHaveLength(0)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(400)
    })
    expect(cancelCalls).toBe(2)
    expect(statusCalls).toBe(3)
    expect(invoke.mock.calls.filter(([c]) => c === 'result')).toHaveLength(1)

    const sliders = container.querySelectorAll<HTMLInputElement>('.result__view input[type="range"]')
    const gammaSlider = sliders[0]
    const setRange = (input: HTMLInputElement, value: string) => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set
      setter?.call(input, value)
      input.dispatchEvent(new Event('input', { bubbles: true }))
    }

    await act(async () => setRange(gammaSlider, '1.5'))
    await act(async () => setRange(gammaSlider, '2.5'))
    await act(async () => setRange(gammaSlider, '3.5'))

    expect(renderCalls).toHaveLength(1)
    expect(renderCalls[0].gamma).toBe(1.5)

    await act(async () => {
      renderResolvers[0]({ fused: 'data:image/png;base64,OLD', before: 'data:image/png;base64,BEFORE', width: 16, height: 16 })
    })
    expect(renderCalls).toHaveLength(2)
    expect(renderCalls[1].gamma).toBe(3.5)

    await act(async () => {
      renderResolvers[1]({ fused: 'data:image/png;base64,LATEST', before: 'data:image/png;base64,BEFORE', width: 16, height: 16 })
    })
    const imgs = Array.from(container.querySelectorAll('img')).map((img) => img.getAttribute('src'))
    expect(imgs).toContain('data:image/png;base64,LATEST')
    expect(imgs).not.toContain('data:image/png;base64,OLD')
  } finally {
    await act(async () => root.unmount())
    setLang('en')
    container.remove()
    clearMocks()
    vi.unstubAllGlobals()
    vi.useRealTimers()
  }
})

test('binds the header GPU indicator to the usable engine adapter', async () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('isTauri', true)
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  mockWindows('main')
  setLang('en')

  const renderWithCapabilities = async (capabilities: Record<string, unknown>) => {
    mockWindows('main')
    const invoke = vi.fn((command: string) => {
      if (command === 'health') return { status: 'ok', version: '0.5.0-beta.1' }
      if (command === 'capabilities') return capabilities
      return false
    })
    mockIPC(invoke, { shouldMockEvents: true })
    const container = document.createElement('div')
    document.body.append(container)
    const root = createRoot(container)
    try {
      await act(async () => root.render(<ToastProvider><App /></ToastProvider>))
      const control = container.querySelector('.header-control')
      return {
        label: control?.querySelector('.header-control__label')?.textContent ?? '',
        title: control?.getAttribute('title') ?? ''
      }
    } finally {
      await act(async () => root.unmount())
      container.remove()
      clearMocks()
    }
  }

  try {
    const cpuOnly = await renderWithCapabilities({
      wgpu: false,
      wgpu_device: null,
      opencl: true,
      opencl_device: 'llvmpipe (Gl)',
      engine_status: {
        gate_decision: 'cpu',
        gate_reason: 'No compatible wgpu adapter; processing uses the CPU',
        gpu_device: null,
        backend: 'cpu'
      }
    })
    expect(cpuOnly.label).toBe('GPU —')
    expect(cpuOnly.title).not.toContain('llvmpipe')

    const hardwareGpu = await renderWithCapabilities({
      wgpu: true,
      wgpu_device: 'NVIDIA GeForce RTX 3050 Laptop GPU (Vulkan)',
      engine_status: {
        gate_decision: 'gpu',
        gate_reason: 'wgpu adapter available',
        gpu_device: 'NVIDIA GeForce RTX 3050 Laptop GPU (Vulkan)',
        backend: 'wgpu'
      }
    })
    expect(hardwareGpu.label).toBe('GPU ✓')
    expect(hardwareGpu.title).toContain('NVIDIA GeForce RTX 3050 Laptop GPU (Vulkan)')
  } finally {
    setLang('en')
    vi.unstubAllGlobals()
  }
})
