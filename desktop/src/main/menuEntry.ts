/**
 * Application-menu entry for the AppImage build.
 *
 * An AppImage is one executable file: the desktop shows neither a menu entry
 * nor an icon for it. On the user's request this writes both into their own
 * XDG data directory. Distribution packages bring their own entry, so all of
 * this is inactive unless the app runs from an AppImage.
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const DATA_HOME = process.env.XDG_DATA_HOME?.trim() || join(homedir(), '.local', 'share')
const ENTRY = join(DATA_HOME, 'applications', 'raw-sr.desktop')
const ICON = join(DATA_HOME, 'icons', 'hicolor', '512x512', 'apps', 'raw-sr.png')
/** Only entries carrying this line are ours to rewrite. */
const MARKER = 'X-RawSr-AppImage=true'

/** out/main -> application root; also valid inside app.asar. */
export const iconPath = (): string =>
  join(fileURLToPath(new URL('.', import.meta.url)), '../../resources/icon.png')

/** Quote one Exec argument as the desktop entry specification requires. */
function quoteExec(path: string): string {
  const quoted = path.replace(/(["`$\\])/g, '\\$1')
  // String values are unescaped once more before Exec is parsed; % is a field code.
  return `"${quoted.replace(/\\/g, '\\\\').replace(/%/g, '%%')}"`
}

function entryText(appImage: string): string {
  return [
    '[Desktop Entry]',
    'Type=Application',
    'Name=raw-sr',
    'GenericName=RAW Super-Resolution',
    'GenericName[tr]=RAW Süper Çözünürlük',
    'Comment=Multi-frame super-resolution for handheld RAW bursts',
    'Comment[tr]=Elde çekilmiş RAW serileri için çoklu kare süper çözünürlük',
    `Exec=${quoteExec(appImage)}`,
    'Icon=raw-sr',
    'Terminal=false',
    'Categories=Graphics;Photography;',
    'Keywords=RAW;DNG;burst;upscale;denoise;',
    'StartupWMClass=raw-sr-desktop',
    MARKER,
    ''
  ].join('\n')
}

export function menuEntryMissing(): boolean {
  const appImage = process.env.APPIMAGE
  if (!appImage || existsSync(ENTRY)) return false
  // AppImage managers write their own entry; a second one would be a duplicate.
  try {
    return !readdirSync(dirname(ENTRY)).some(
      (name) =>
        name.endsWith('.desktop') &&
        readFileSync(join(dirname(ENTRY), name), 'utf8').includes(appImage)
    )
  } catch {
    return true
  }
}

export function installMenuEntry(): void {
  const appImage = process.env.APPIMAGE
  if (!appImage) throw new Error('Not running from an AppImage')
  mkdirSync(dirname(ICON), { recursive: true })
  writeFileSync(ICON, readFileSync(iconPath()))
  mkdirSync(dirname(ENTRY), { recursive: true })
  writeFileSync(ENTRY, entryText(appImage))
}

/** Keep our own entry working after the AppImage was moved or updated. */
export function refreshMenuEntry(): void {
  const appImage = process.env.APPIMAGE
  if (!appImage) return
  try {
    if (!existsSync(ENTRY)) return
    const text = readFileSync(ENTRY, 'utf8')
    if (text.includes(MARKER) && text !== entryText(appImage)) installMenuEntry()
  } catch (err) {
    console.error('[main] could not refresh the menu entry:', err)
  }
}
