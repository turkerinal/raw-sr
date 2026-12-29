import { clearMocks, mockIPC } from '@tauri-apps/api/mocks'
import { afterEach, expect, test, vi } from 'vitest'
import { openRawFiles, revealExport, saveTiff, showAbout } from './native'

afterEach(clearMocks)

test('opens a native multi-file picker with the localized RAW filter', async () => {
  const invoke = vi.fn().mockResolvedValueOnce(['/photos/Gün.dng']).mockResolvedValueOnce(null)
  mockIPC(invoke)

  await expect(openRawFiles('RAW serisini seçin', 'RAW görüntüler')).resolves.toEqual(['/photos/Gün.dng'])
  await expect(openRawFiles('RAW serisini seçin', 'RAW görüntüler')).resolves.toEqual([])
  expect(invoke).toHaveBeenCalledWith('plugin:dialog|open', {
    options: {
      title: 'RAW serisini seçin',
      multiple: true,
      filters: [{
        name: 'RAW görüntüler',
        extensions: ['dng', 'cr2', 'cr3', 'nef', 'nrw', 'arw', 'srf', 'sr2', 'raf', 'rw2', 'orf', 'pef', 'raw', 'tif', 'tiff']
      }]
    }
  })
})

test.each([
  ['/exports/2026.12.28.tiff', '/exports/2026.12.28.tiff'],
  [null, null]
])('delegates TIFF save selection to choose_tiff: %s', async (returned, expected) => {
  const invoke = vi.fn(() => returned)
  mockIPC(invoke)

  await expect(saveTiff('sr_master.tiff')).resolves.toBe(expected)
  expect(invoke).toHaveBeenCalledWith('choose_tiff', {
    body: { default_name: 'sr_master.tiff' }
  })
})

test('delegates reveal_export to the backend command', async () => {
  const invoke = vi.fn(() => null)
  mockIPC(invoke)

  await expect(revealExport('/exports/sr_master.tiff')).resolves.toBeNull()
  expect(invoke).toHaveBeenCalledWith('reveal_export', {
    body: { path: '/exports/sr_master.tiff' }
  })
})

test('opens the project page only when selected in the native About dialog', async () => {
  const invoke = vi.fn().mockResolvedValueOnce('0.5.0-beta.1').mockResolvedValueOnce('Cancel')
    .mockResolvedValueOnce('0.5.0-beta.1').mockResolvedValueOnce('Project page')
  mockIPC(invoke)

  await showAbout((text) => text)
  expect(invoke).toHaveBeenCalledWith('plugin:dialog|message', expect.objectContaining({
    message: expect.stringContaining('rawler 0.8.0 (LGPL-2.1')
  }))
  expect(invoke).toHaveBeenCalledWith('plugin:dialog|message', expect.objectContaining({
    message: expect.stringContaining('option-ext 0.2.0 (MPL-2.0')
  }))
  expect(invoke).toHaveBeenCalledWith('plugin:dialog|message', expect.objectContaining({
    message: expect.stringContaining('LICENSES/')
  }))
  expect(invoke).not.toHaveBeenCalledWith('plugin:opener|open_url', expect.anything())
  await showAbout((text) => text)
  expect(invoke).toHaveBeenCalledWith('plugin:opener|open_url',
    expect.objectContaining({ url: 'https://github.com/turkerinal/raw-sr' }))
})
