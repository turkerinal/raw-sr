import { Fragment, useSyncExternalStore, type ReactNode } from 'react'
import { isTauri } from '@tauri-apps/api/core'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { MESSAGE_PATTERNS, TR } from './i18n.tr'

export type Lang = 'en' | 'tr'
export const LANGS: Lang[] = ['tr', 'en']
const STORAGE_KEY = 'rawsr.lang'

function initialLang(): Lang {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY)
    if (saved === 'en' || saved === 'tr') return saved
  } catch {
  }
  return navigator.language.toLowerCase().startsWith('tr') ? 'tr' : 'en'
}

let current: Lang = initialLang()
const listeners = new Set<() => void>()

function publish(): void {
  document.documentElement.lang = current
  document.title = `raw-sr — ${t('RAW Multi-Frame Super-Resolution')}`
  if (isTauri()) void getCurrentWindow().setTitle(document.title).catch(console.error)
}

export function setLang(lang: Lang): void {
  if (lang === current) return
  current = lang
  try {
    window.localStorage.setItem(STORAGE_KEY, lang)
  } catch {
  }
  publish()
  listeners.forEach((fn) => fn())
}

export function useLang(): Lang {
  return useSyncExternalStore(
    (fn) => {
      listeners.add(fn)
      return () => listeners.delete(fn)
    },
    () => current
  )
}

export function t(text: string, vars?: Record<string, string | number>): string {
  const out = current === 'tr' ? (TR[text] ?? text) : text
  return vars ? out.replace(/\{(\w+)\}/g, (m, k: string) => (k in vars ? String(vars[k]) : m)) : out
}

export function tMessage(text: string): string {
  if (current !== 'tr' || !text) return text
  if (TR[text]) return TR[text]
  return MESSAGE_PATTERNS.reduce((s, [re, to]) => s.replace(re, to), text)
}

export function rich(text: string): ReactNode {
  return text
    .split('**')
    .map((part, i) => (i % 2 ? <strong key={i}>{part}</strong> : <Fragment key={i}>{part}</Fragment>))
}

publish()
