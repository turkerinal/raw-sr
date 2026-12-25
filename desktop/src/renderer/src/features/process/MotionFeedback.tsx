/**
 * Motion sufficiency feedback: the engine's verdict plus average/max shift
 * between frames. SPEC §10.
 */
import type { MotionInfo } from '../../api/types'
import { Badge } from '../../ui'
import { t, tMessage } from '../../i18n'

export interface MotionFeedbackProps {
  motion: MotionInfo | null
}

export function MotionFeedback({ motion }: MotionFeedbackProps) {
  if (!motion) {
    return (
      <div className="sr-feedback">
        <div className="sr-feedback__head">
          <span className="field__label">{t('Motion sufficiency')}</span>
          <Badge tone="neutral">{t('no data')}</Badge>
        </div>
        <span className="tiny muted">{t('Add frames to analyze sub-pixel shift between exposures.')}</span>
      </div>
    )
  }

  return (
    <div className="sr-feedback">
      <div className="sr-feedback__head">
        <span className="field__label">{t('Motion sufficiency')}</span>
        <Badge tone={motion.sufficient ? 'ok' : 'warn'}>
          {motion.sufficient ? t('sufficient') : t('insufficient')}
        </Badge>
      </div>
      <span className="tiny muted">{tMessage(motion.message)}</span>
      <div className="sr-feedback__stats">
        <span className="mono tiny">{t('avg shift {v} px', { v: motion.avg_shift.toFixed(2) })}</span>
        <span className="mono tiny">{t('max shift {v} px', { v: motion.max_shift.toFixed(2) })}</span>
      </div>
    </div>
  )
}
