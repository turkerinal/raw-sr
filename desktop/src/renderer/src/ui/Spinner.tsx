import { t } from '../i18n'

export function Spinner() {
  return <span className="spinner" role="status" aria-label={t('Loading…')} />
}
