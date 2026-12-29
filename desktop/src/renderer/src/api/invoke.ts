import { invoke } from '@tauri-apps/api/core'

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message
  if (typeof error === 'object' && error !== null) {
    if ('detail' in error && typeof error.detail === 'string') return error.detail
    if ('message' in error && typeof error.message === 'string') return error.message
  }
  return String(error)
}

export async function call<T>(command: string, body: object): Promise<T> {
  try {
    return await invoke<T>(command, { body })
  } catch (error) {
    throw new Error(errorMessage(error))
  }
}
