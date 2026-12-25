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
  isElectron: true
}

contextBridge.exposeInMainWorld('desktop', bridge)
