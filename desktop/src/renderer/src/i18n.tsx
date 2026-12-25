/**
 * Interface language (English / Turkish).
 *
 * The English text is the key: `t('Process')` returns the Turkish string when
 * Turkish is active and the key itself otherwise, so a missing translation
 * degrades to readable English instead of an empty label.
 *
 * Messages produced by the Python side arrive in English. They are kept that
 * way in state and translated only when shown (`tMessage`), which lets the
 * user switch language while a job runs.
 */
import { Fragment, useSyncExternalStore, type ReactNode } from 'react'
import { MESSAGE_PATTERNS, TR } from './i18n.tr'

export type Lang = 'en' | 'tr'
export const LANGS: Lang[] = ['tr', 'en']
const STORAGE_KEY = 'rawsr.lang'

function initialLang(): Lang {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY)
    if (saved === 'en' || saved === 'tr') return saved
  } catch {
    /* storage unavailable (privacy mode) */
  }
  return navigator.language.toLowerCase().startsWith('tr') ? 'tr' : 'en'
}

let current: Lang = initialLang()
const listeners = new Set<() => void>()

/** Tell everything outside React (document, native dialogs) about the language. */
function publish(): void {
  document.documentElement.lang = current
  document.title = `raw-sr — ${t('RAW Multi-Frame Super-Resolution')}`
  void window.desktop?.setLanguage(current)
}

export function setLang(lang: Lang): void {
  if (lang === current) return
  current = lang
  try {
    window.localStorage.setItem(STORAGE_KEY, lang)
  } catch {
    /* storage unavailable */
  }
  publish()
  listeners.forEach((fn) => fn())
}

/** Subscribe a component (and so its children) to language changes. */
export function useLang(): Lang {
  return useSyncExternalStore(
    (fn) => {
      listeners.add(fn)
      return () => listeners.delete(fn)
    },
    () => current
  )
}

/** Translate UI text; `{name}` placeholders are filled from `vars`. */
export function t(text: string, vars?: Record<string, string | number>): string {
  const out = current === 'tr' ? (TR[text] ?? text) : text
  return vars ? out.replace(/\{(\w+)\}/g, (m, k: string) => (k in vars ? String(vars[k]) : m)) : out
}

/** Translate a message that came from the Python backend / SR core. */
export function tMessage(text: string): string {
  if (current !== 'tr' || !text) return text
  if (TR[text]) return TR[text]
  return MESSAGE_PATTERNS.reduce((s, [re, to]) => s.replace(re, to), text)
}

/** Render `**bold**` spans of a translated sentence. */
export function rich(text: string): ReactNode {
  return text
    .split('**')
    .map((part, i) => (i % 2 ? <strong key={i}>{part}</strong> : <Fragment key={i}>{part}</Fragment>))
}

publish()
