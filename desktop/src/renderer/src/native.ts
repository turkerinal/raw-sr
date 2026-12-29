import { getVersion } from '@tauri-apps/api/app'
import { invoke } from '@tauri-apps/api/core'
import { message, open } from '@tauri-apps/plugin-dialog'
import { openUrl } from '@tauri-apps/plugin-opener'

const RAW_EXTENSIONS = [
  'dng', 'cr2', 'cr3', 'nef', 'nrw', 'arw', 'srf', 'sr2',
  'raf', 'rw2', 'orf', 'pef', 'raw', 'tif', 'tiff'
]

const PROJECT_URL = 'https://github.com/turkerinal/raw-sr'

export async function openRawFiles(title: string, filter: string): Promise<string[]> {
  return (await open({
    title,
    multiple: true,
    filters: [{ name: filter, extensions: RAW_EXTENSIONS }]
  })) ?? []
}

export const saveTiff = (defaultName: string) =>
  invoke<string | null>('choose_tiff', { body: { default_name: defaultName } })

export const revealExport = (path: string) =>
  invoke<void>('reveal_export', { body: { path } })

export async function showAbout(t: (text: string) => string): Promise<void> {
  const version = await getVersion()
  const project = t('Project page')
  const answer = await message([
    `raw-sr — ${t('RAW Multi-Frame Super-Resolution')}`,
    `${t('Version')} ${version}`,
    `${t('Licence')}: Apache-2.0 · Copyright 2026 turkerinal`,
    t('Uses rawler 0.8.0 (LGPL-2.1, Copyright Daniel Vogelbacher, Pedro Côrte-Real & contributors) and option-ext 0.2.0 (MPL-2.0, Copyright Simon Ochsenreither).'),
    t('Full license texts, third-party notices, and source/relinking instructions are in NOTICE, THIRD-PARTY-NOTICES.md, and LICENSES/.'),
    'Tauri · Rust'
  ].join('\n'), {
    title: t('About raw-sr'),
    buttons: { ok: project, cancel: t('Close') }
  })
  if (answer === project) await openUrl(PROJECT_URL)
}

export const menuEntryMissing = () => invoke<boolean>('menu_entry_missing')
export const installMenuEntry = () => invoke<void>('install_menu_entry')
