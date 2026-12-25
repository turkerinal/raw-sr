/**
 * Preload: exposes a minimal, typed bridge to the renderer over contextBridge.
 */
import { contextBridge, ipcRenderer } from 'electron'
import { IPC, type DesktopBridge } from '../shared/ipc'

const bridge: DesktopBridge = {
  backendPort: () => ipcRenderer.invoke(IPC.backendPort),
  backendToken: () => ipcRenderer.invoke(IPC.backendToken),
  openRawFiles: () => ipcRenderer.invoke(IPC.openRawFiles),
  saveFile: (defaultName: string) => ipcRenderer.invoke(IPC.saveFile, defaultName),
  showItemInFolder: (path: string) => ipcRenderer.invoke(IPC.showItemInFolder, path),
  setLanguage: (lang: string) => ipcRenderer.invoke(IPC.setLanguage, lang),
  showAbout: () => ipcRenderer.invoke(IPC.showAbout),
  menuEntryMissing: () => ipcRenderer.invoke(IPC.menuEntryMissing),
  installMenuEntry: () => ipcRenderer.invoke(IPC.installMenuEntry),
  customFrame: process.platform !== 'darwin',
  windowAction: (action) => ipcRenderer.invoke(IPC.windowAction, action),
  isMaximized: () => ipcRenderer.invoke(IPC.isMaximized),
  onMaximizedChange: (fn) => {
    const listener = (_e: unknown, maximized: boolean): void => fn(maximized)
    ipcRenderer.on(IPC.maximizedChanged, listener)
    return () => ipcRenderer.removeListener(IPC.maximizedChanged, listener)
  },
  isElectron: true
}

contextBridge.exposeInMainWorld('desktop', bridge)
