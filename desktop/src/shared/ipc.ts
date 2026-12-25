/**
 * Shared IPC contract between the Electron main process, the preload bridge
 * and the renderer. Frozen — see desktop/ARCHITECTURE.md.
 */

export type WindowAction = 'minimize' | 'toggle-maximize' | 'close'

export interface DesktopBridge {
  /** TCP port the Python FastAPI backend is listening on. */
  backendPort(): Promise<number>
  /** Secret the backend expects with every request. */
  backendToken(): Promise<string>
  /** Native open dialog filtered to RAW files; resolves to chosen paths. */
  openRawFiles(): Promise<string[]>
  /** Native save dialog; resolves to a path or null when cancelled. */
  saveFile(defaultName: string): Promise<string | null>
  /** Reveal a file in the OS file manager. */
  showItemInFolder(path: string): Promise<void>
  /** Language for the native dialogs ('en' | 'tr'). */
  setLanguage(lang: string): Promise<void>
  /** Native "about" dialog. */
  showAbout(): Promise<void>
  /** True when running from an AppImage that has no application-menu entry. */
  menuEntryMissing(): Promise<boolean>
  /** Write the menu entry and icon into the user's data directory. */
  installMenuEntry(): Promise<void>
  /** True when the page draws the title bar itself (everywhere but macOS). */
  customFrame: boolean
  windowAction(action: WindowAction): Promise<void>
  isMaximized(): Promise<boolean>
  /** Subscribe to maximize / restore; returns the unsubscribe function. */
  onMaximizedChange(fn: (maximized: boolean) => void): () => void
  isElectron: true
}

declare global {
  interface Window {
    desktop?: DesktopBridge
  }
}

export const IPC = {
  backendPort: 'desktop:backend-port',
  backendToken: 'desktop:backend-token',
  openRawFiles: 'desktop:open-raw-files',
  saveFile: 'desktop:save-file',
  showItemInFolder: 'desktop:show-item-in-folder',
  setLanguage: 'desktop:set-language',
  showAbout: 'desktop:show-about',
  menuEntryMissing: 'desktop:menu-entry-missing',
  installMenuEntry: 'desktop:install-menu-entry',
  windowAction: 'desktop:window-action',
  isMaximized: 'desktop:is-maximized',
  maximizedChanged: 'desktop:maximized-changed'
} as const

export const RAW_EXTENSIONS = [
  'dng', 'cr2', 'cr3', 'nef', 'nrw', 'arw', 'srf', 'sr2',
  'raf', 'rw2', 'orf', 'pef', 'raw', 'tif', 'tiff'
] as const
