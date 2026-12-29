import type { RejectedFile } from '../../api/types'
import { Badge } from '../../ui'
import { t, tMessage } from '../../i18n'

export interface RejectedListProps {
  rejected: RejectedFile[]
}

export const RAW_ONLY_MESSAGE =
  'Only RAW files are supported. Rejected files are not DNG, CR2/CR3, NEF/NRW, ' +
  'ARW/SRF/SR2, RAF, RW2, ORF, PEF, RAW, TIF or TIFF — or they could not be decoded.'

export function RejectedList({ rejected }: RejectedListProps) {
  if (rejected.length === 0) return null

  return (
    <div className="rejected">
      <div className="rejected__head">
        <span className="rejected__title">{t('Rejected files')}</span>
        <Badge tone="bad">{rejected.length}</Badge>
      </div>

      <div className="rejected__note">
        <span aria-hidden>⚠</span>
        <span>{t(RAW_ONLY_MESSAGE)}</span>
      </div>

      <div className="rejected__list">
        {rejected.map((r) => (
          <div key={r.path} className="rejected__item" title={r.path}>
            <span className="rejected__path">{r.path}</span>
            <span className="rejected__reason">{tMessage(r.reason || 'Rejected by RAW validation.')}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
