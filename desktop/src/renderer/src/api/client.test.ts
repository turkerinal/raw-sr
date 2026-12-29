import { clearMocks, mockIPC } from '@tauri-apps/api/mocks'
import { afterEach, expect, test, vi } from 'vitest'
import { api } from './client'
import type { ExportRequest, ProcessRequest, Rect } from './types'

afterEach(clearMocks)

test('sends the processing commands with a single body argument', async () => {
  const reply = { sentinel: true }
  const invoke = vi.fn(() => reply)
  mockIPC(invoke)

  const paths = ['/photos/First frame.dng', '/photos/İkinci.dng']
  const target: Rect = [9, 11, 64, 52]
  const analysis = { paths, target_roi: target, search_area: null, sr_ratio: 2, k_threshold: 3 }
  const process: ProcessRequest = {
    paths,
    target_roi: target,
    sr_ratio: 2,
    registration: 'homography',
    exclude: ['7'],
    use_opencl: null,
    robust_fusion: false,
    memory_budget_bytes: 2_000_000_000
  }
  const jobId = 'job-13'
  const view = { gamma: 1.8, brightness: 0.1, contrast: 1.2 }
  const output: ExportRequest = {
    job_id: jobId,
    output_path: '/exports/SR.tiff',
    kind: 'baked',
    view_transform: view
  }

  const replies = await Promise.all([
    api.health(), api.capabilities(), api.addFiles(paths), api.analyze(analysis),
    api.process(process), api.jobStatus(jobId), api.cancel(jobId), api.result(jobId),
    api.render(jobId, view), api.export(output), api.quality(paths, 0.3)
  ])

  expect(replies).toEqual(Array(11).fill(reply))
  expect(invoke.mock.calls).toEqual([
    ['health', { body: {} }],
    ['capabilities', { body: {} }],
    ['add_files', { body: { paths } }],
    ['analyze', { body: analysis }],
    ['process', { body: process }],
    ['job_status', { body: { job_id: jobId } }],
    ['cancel', { body: { job_id: jobId } }],
    ['result', { body: { job_id: jobId } }],
    ['render', { body: { job_id: jobId, view_transform: view } }],
    ['export', { body: output }],
    ['quality', { body: { paths, threshold_ratio: 0.3 } }]
  ])
})

test.each(['Engine not ready', { detail: 'Engine not ready' }, { message: 'Engine not ready' }])(
  'normalizes an IPC rejection into an Error: %j',
  async (failure) => {
    mockIPC(() => Promise.reject(failure))
    await expect(api.health()).rejects.toThrow('Engine not ready')
  }
)
