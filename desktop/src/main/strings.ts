/**
 * Language of the native parts (dialogs, error page). Starts from the system
 * language, then follows the switch in the window header.
 */
import { app } from 'electron'

type Lang = 'en' | 'tr'

const TR: Record<string, string> = {
  'RAW Multi-Frame Super-Resolution': 'RAW Çoklu Kare Süper Çözünürlük',
  'Select RAW burst': 'RAW serisini seçin',
  'RAW images': 'RAW görüntüler',
  Export: 'Dışa aktar',
  'TIFF image': 'TIFF görüntü',
  'About raw-sr': 'raw-sr hakkında',
  Version: 'Sürüm',
  Licence: 'Lisans',
  Close: 'Kapat',
  'Project page': 'Proje sayfası',
  'raw-sr — backend failed to start': 'raw-sr — motor başlatılamadı',
  'raw-sr — fatal error': 'raw-sr — kritik hata',
  'Unknown error': 'Bilinmeyen hata',
  'raw-sr could not start its Python backend': 'raw-sr, Python motorunu başlatamadı',
  'The super-resolution engine did not become ready. Fix the issue below and restart the app.':
    'Süper çözünürlük motoru hazır duruma gelmedi. Aşağıdaki sorunu giderip uygulamayı yeniden açın.'
}

let lang: Lang | null = null

export function setLang(next: unknown): void {
  if (next === 'en' || next === 'tr') lang = next
}

export function tr(text: string): string {
  const active = lang ?? (app.getLocale().toLowerCase().startsWith('tr') ? 'tr' : 'en')
  return active === 'tr' ? (TR[text] ?? text) : text
}
