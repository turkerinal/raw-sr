import type { KeyboardEvent, MouseEvent } from 'react'
import type { FrameInfo } from '../../api/types'
import { Button, IconButton } from '../../ui'
import { t } from '../../i18n'

export interface FrameRowProps {
  frame: FrameInfo
  excluded: boolean
  selected: boolean
  result?: { used: boolean; zncc: number } | null
  onRemove: (id: string) => void
  onToggleBlur: (id: string) => void
  onSelect?: (id: string) => void
}

export function FrameRow({
  frame,
  excluded,
  selected,
  result,
  onRemove,
  onToggleBlur,
  onSelect
}: FrameRowProps) {
  const select = () => onSelect?.(frame.id)

  function handleKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      select()
    }
  }

  function handleToggle(e: MouseEvent) {
    e.stopPropagation()
    onToggleBlur(frame.id)
  }

  function handleRemove(e: MouseEvent) {
    e.stopPropagation()
    onRemove(frame.id)
  }

  const classes = ['frame-row', selected ? 'is-selected' : '', excluded ? 'is-excluded' : '']
    .filter(Boolean)
    .join(' ')

  const statusText = result ? (result.used ? t('kept · ZNCC {v}', { v: result.zncc.toFixed(2) }) : t('dropped')) : '—'
  const statusClass = result ? (result.used ? 'is-kept' : 'is-dropped') : 'is-pending'

  return (
    <div
      className={classes}
      role="button"
      tabIndex={0}
      aria-pressed={selected}
      title={frame.path}
      onClick={select}
      onKeyDown={handleKeyDown}
    >
      <div className="frame-row__cell">
        <div className="frame-row__line">
          <span className="frame-row__name">{frame.name}</span>
          <span className="frame-row__dims mono">
            {frame.width}×{frame.height}
          </span>
          {frame.blurry && (
            <span className="frame-row__blurry" title={t('Auto-flagged blurry (low sharpness)')}>
              {t('⚠ blurry')}
            </span>
          )}
          {excluded && <span className="frame-row__skipped">{t('skipped')}</span>}
        </div>

        <div className={`frame-row__status ${statusClass}`}>{statusText}</div>
      </div>

      <div className="frame-row__actions">
        {frame.blurry && (
          <Button
            size="sm"
            variant={excluded ? 'secondary' : 'ghost'}
            className="frame-row__btn"
            title={
              excluded
                ? t('Override the flag and include this frame again')
                : t('Override the flag and skip this frame')
            }
            onClick={handleToggle}
          >
            {excluded ? t('↺ Include') : t('Skip')}
          </Button>
        )}

        <IconButton title={t('Remove {name}', { name: frame.name })} onClick={handleRemove}>
          ×
        </IconButton>
      </div>
    </div>
  )
}
