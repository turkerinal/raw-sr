import type { Alignment, ResultPayload, ViewTransform } from '../../api/types'
import { Badge, Button, Card, EmptyState, Slider, ZoomPanView } from '../../ui'
import { AlignmentView, levelLabel } from './AlignmentView'
import { MetricsGrid } from './MetricsGrid'
import './result.css'
import { rich, t, tMessage } from '../../i18n'

export interface ResultPanelProps {
  result: ResultPayload | null
  viewTransform: ViewTransform
  onViewTransformChange: (v: ViewTransform) => void
  onExport: (kind: 'master' | 'baked') => void
  busy: boolean
}

const TONE: Record<Alignment['level'], 'ok' | 'warn' | 'bad'> = {
  ok: 'ok',
  warn: 'warn',
  bad: 'bad'
}

function engineText(metrics: {
  fusion?: unknown
  fusion_reason?: unknown
  cfa_kr_engine?: unknown
  opencl_scatter?: unknown
  opencl_device?: unknown
}): string | null {
  if (metrics.fusion === 'map') {
    if (metrics.cfa_kr_engine === 'cpu' || metrics.opencl_scatter === 'cpu') return t('MAP solver (CPU)')
    if (metrics.cfa_kr_engine === 'gpu' || metrics.opencl_scatter === 'gpu') return t('MAP solver (GPU)')
    return t('MAP solver')
  }
  if (typeof metrics.fusion_reason === 'string' && metrics.fusion_reason.includes('fell back')) {
    return `Drizzle — ${tMessage(metrics.fusion_reason)}`
  }
  if (metrics.fusion === 'demosaic_drizzle') return 'Drizzle'
  if (metrics.opencl_scatter === 'gpu') {
    const device =
      typeof metrics.opencl_device === 'string' && metrics.opencl_device
        ? metrics.opencl_device
        : null
    return device ? `GPU — ${device}` : 'GPU'
  }
  if (metrics.opencl_scatter === 'cpu') return 'CPU'
  if (metrics.opencl_scatter === 'unavailable') return t('CPU (GPU unavailable)')
  return null
}

function ghostText(metrics: {
  robust_active?: unknown
  robust_reason?: unknown
}): string | null {
  if (typeof metrics.robust_active !== 'boolean') return null
  const state = t(metrics.robust_active ? 'ON' : 'OFF')
  const reason =
    typeof metrics.robust_reason === 'string' && metrics.robust_reason
      ? metrics.robust_reason
      : null
  return reason ? `${state} — ${tMessage(reason)}` : state
}

function refinementText(metrics: {
  ibp_summary?: unknown
  ibp_iterations?: unknown
}): string | null {
  if (typeof metrics.ibp_summary === 'string' && metrics.ibp_summary.trim()) {
    return tMessage(metrics.ibp_summary.trim())
  }
  if (typeof metrics.ibp_iterations === 'number' && Number.isFinite(metrics.ibp_iterations)) {
    return metrics.ibp_iterations > 0
      ? t(metrics.ibp_iterations === 1 ? '{n} sweep' : '{n} sweeps', { n: metrics.ibp_iterations })
      : t('off (0 sweeps)')
  }
  return null
}

function depositText(metrics: {
  drizzle_subsamples?: unknown
  drizzle_pixfrac?: unknown
}): string | null {
  const parts: string[] = []
  if (
    typeof metrics.drizzle_subsamples === 'number' &&
    Number.isFinite(metrics.drizzle_subsamples)
  ) {
    parts.push(t('{n} sub-samples/axis', { n: metrics.drizzle_subsamples }))
  }
  if (
    typeof metrics.drizzle_pixfrac === 'number' &&
    Number.isFinite(metrics.drizzle_pixfrac)
  ) {
    parts.push(`pixfrac ${metrics.drizzle_pixfrac.toFixed(2)} LR px`)
  }
  return parts.length ? parts.join(' · ') : null
}

function metricLine(label: string, value: string | null) {
  if (!value) return null
  return (
    <div className="metric" style={{ display: 'flex', alignItems: 'baseline', gap: 8 }}>
      <span className="metric__label">{t(label)}</span>
      <span className="metric__value" style={{ minWidth: 0, overflowWrap: 'anywhere' }}>
        {value}
      </span>
    </div>
  )
}

function finite(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v)
}

function signed(v: unknown, digits = 2): string | null {
  return finite(v) ? `${v >= 0 ? '+' : ''}${v.toFixed(digits)}` : null
}

function num(v: unknown, digits = 2): string | null {
  return finite(v) ? v.toFixed(digits) : null
}

function noiseText(metrics: { frame_noise_sigma?: unknown }): string | null {
  const raw = metrics.frame_noise_sigma
  if (!Array.isArray(raw)) return null
  const vals = raw.filter((v): v is number => finite(v) && v >= 0)
  if (!vals.length) return null
  const lo = Math.min(...vals)
  const hi = Math.max(...vals)
  const fmt = (v: number): string => (v >= 0.01 ? v.toFixed(3) : v.toExponential(1))
  return t(
    vals.length === 1
      ? '{n} kept frame · σ {range} (linear)'
      : '{n} kept frames · σ {range} (linear)',
    { n: vals.length, range: hi > lo ? `${fmt(lo)}–${fmt(hi)}` : fmt(lo) }
  )
}

function spreadText(metrics: { fusion_weight_spread?: unknown }): string | null {
  const v = metrics.fusion_weight_spread
  if (!finite(v) || v <= 0) return null
  return t('{v}× (1.00 = uniform weighting)', { v: v.toFixed(2) })
}

export function ResultPanel({ result, viewTransform, onViewTransformChange, onExport, busy }: ResultPanelProps) {
  if (!result) {
    return (
      <Card title={t('Result')}>
        <EmptyState icon="✨" title={t('No result yet')} hint={t('Process a burst to see the super-resolved image.')} />
      </Card>
    )
  }

  const { report, images, alignment } = result
  const qualityMap = typeof alignment.map === 'string' ? alignment.map.trim() : ''
  const isMap = report.metrics.fusion === 'map'
  const fusionReason = String(report.metrics.fusion_reason ?? '')
  const mapFellBack = !isMap && fusionReason.toLowerCase().includes('map failed')
  const mapOutOfMemory = /out ?of ?memory/i.test(fusionReason)
  const engine = engineText(
    report.metrics as { fusion?: unknown; fusion_reason?: unknown; cfa_kr_engine?: unknown; opencl_scatter?: unknown; opencl_device?: unknown }
  )
  const ghost = ghostText(report.metrics as { robust_active?: unknown; robust_reason?: unknown })
  const refinement = refinementText(
    report.metrics as { ibp_summary?: unknown; ibp_iterations?: unknown }
  )
  const deposit = depositText(
    report.metrics as { drizzle_subsamples?: unknown; drizzle_pixfrac?: unknown }
  )
  const noise = noiseText(report.metrics as { frame_noise_sigma?: unknown })
  const spread = spreadText(report.metrics as { fusion_weight_spread?: unknown })
  const detailVsSingle = report.metrics.hf_gain_db_vs_single
  const stackDetail = signed(report.metrics.hf_gain_db)
  const stackSharpness = num(report.metrics.sharpness_ratio)
  const memoryWarning =
    typeof report.memory_warning === 'string' && report.memory_warning.trim()
      ? report.memory_warning.trim()
      : null

  return (
    <Card
      title={t('Result')}
      hint={`${images.width}×${images.height}`}
      actions={
        <div className="row">
          <Button size="sm" onClick={() => onExport('master')} disabled={busy}>
            {t('Export Master (Linear)')}
          </Button>
          <Button size="sm" variant="primary" onClick={() => onExport('baked')} disabled={busy}>
            {t('Export Baked')}
          </Button>
        </div>
      }
    >
      <div className="stack">
        {report.low_coverage_warning && (
          <div className="warning-banner">
            <span aria-hidden="true">⚠</span>
            <span>
              {rich(
                t(
                  'Low coverage: only **{used}** of **{total}** frames were usable. Super-resolution gain may be reduced.',
                  { used: report.used_frames, total: report.total_frames }
                )
              )}
            </span>
          </div>
        )}

        {report.roi_clipped && (
          <div className="result__notice">
            <span aria-hidden="true">ℹ</span>
            <span>{t('The target ROI extended past the frame bounds and was clipped.')}</span>
          </div>
        )}

        {memoryWarning && (
          <div className="warning-banner" style={{ color: '#f4d58a' }}>
            <span aria-hidden="true">⚠</span>
            <span>
              {rich(
                t(
                  '**Memory heads-up (not fatal):** {warning} The result was produced — reduce the SR ratio or the ROI next time if the machine felt short on memory.',
                  { warning: tMessage(memoryWarning) }
                )
              )}
            </span>
          </div>
        )}

        {mapFellBack && (
          <div className="warning-banner">
            <span aria-hidden="true">⚠</span>
            <span>
              {t(
                'The MAP solver could not run ({why}), so this result uses the simpler drizzle method.',
                { why: t(mapOutOfMemory ? 'not enough GPU memory' : 'GPU error') }
              )}{' '}
              {mapOutOfMemory &&
                t(
                  'Close other programs that use the GPU or choose a smaller ROI, then process again.'
                )}
            </span>
          </div>
        )}

        <AlignmentView alignment={alignment} />

        <div className="divider" />

        <div className="stack">
          <div className="row row--between">
            <h3 className="result__section-title">{t('Comparison')}</h3>
            <span className="small faint">{t('each pane zooms independently')}</span>
          </div>
          <div className="result__compare">
            <div className="result__pane">
              <h4 className="result__pane-title">{t('Before (reference)')}</h4>
              <span className="small faint">
                {t(
                  'One frame, {ratio}× upsampled for viewing — no sharpening or detail added; crisp grain here is sensor noise.',
                  { ratio: Number(report.ratio) }
                )}
              </span>
              <ZoomPanView src={images.before} alt={t('Before — reference frame')} />
            </div>
            <div className="result__pane">
              <h4 className="result__pane-title">{t('After (super-resolved)')}</h4>
              <span className="small faint">
                {t(
                  '{used}/{total} frames fused at {ratio}× — noise averaged out; extra resolution comes only from real sub-pixel shifts.',
                  {
                    used: report.used_frames,
                    total: report.total_frames,
                    ratio: Number(report.ratio)
                  }
                )}
              </span>
              <ZoomPanView src={images.fused} alt={t('After — super-resolved result')} />
            </div>
          </div>
        </div>

        <div className="divider" />

        <MetricsGrid report={report} />
        <p className="small faint result__metric-note">
          {rich(
            t(
              '**Detail vs Single** is the high-frequency energy above one frame’s Nyquist versus that same frame bicubically upscaled — real added resolution, not sharpening. On a normal handheld burst the stricter held-out test (predict an unused frame vs a denoised stack of the rest) reads ≈ 0 dB, so no held-out gain is claimed here.'
            )
          )}
        </p>
        {metricLine('Fusion engine', engine)}
        {metricLine('Engine choice', fusionReason ? tMessage(fusionReason) : null)}
        {!isMap && metricLine('Refinement (IBP)', refinement)}
        {!isMap && metricLine('Drizzle deposit', deposit)}
        {metricLine('Ghost suppression', ghost)}

        <details className="result__advanced">
          <summary>{t('Advanced')}</summary>
          <div className="stack">
            {metricLine('Detail vs denoised stack (acutance)', stackDetail ? `${stackDetail} dB` : null)}
            {metricLine('Sharpness vs denoised stack', stackSharpness ? `${stackSharpness}×` : null)}
            {metricLine('Frame noise (fusion weight)', noise)}
            {metricLine('Weight spread', spread)}
            {detailVsSingle === null || detailVsSingle === undefined ? (
              <div className="small faint">
                {t('Detail vs single unavailable: this backend did not report it.')}
              </div>
            ) : null}
            <div className="small faint">
              {t(
                'Held-out prediction gain is not computed in-app (it needs a full leave-one-out reconstruction). Measured on the real handheld burst it is ≈ 0 dB, and the older +3.6 dB figure was a border artefact of the whole-frame metric — see docs/IBP_AND_HELDOUT.md §7.'
              )}
            </div>
          </div>
        </details>

        <div className="divider" />

        <div className="stack result__view">
          <div className="row row--between">
            <h3 className="result__section-title">{t('View Transform')}</h3>
            <span className="small faint">{t('Live · non-destructive')}</span>
          </div>
          <Slider
            label={t('Gamma')}
            min={1}
            max={4}
            step={0.05}
            value={viewTransform.gamma}
            onChange={(gamma) => onViewTransformChange({ ...viewTransform, gamma })}
            format={(v) => v.toFixed(2)}
          />
          <Slider
            label={t('Brightness')}
            min={-1}
            max={1}
            step={0.02}
            value={viewTransform.brightness}
            onChange={(brightness) => onViewTransformChange({ ...viewTransform, brightness })}
            format={(v) => v.toFixed(2)}
          />
          <Slider
            label={t('Contrast')}
            min={0}
            max={2}
            step={0.02}
            value={viewTransform.contrast}
            onChange={(contrast) => onViewTransformChange({ ...viewTransform, contrast })}
            format={(v) => v.toFixed(2)}
          />
        </div>

        <div className="divider" />

        <div className="stack result__quality">
          <div className="row row--between">
            <h3 className="result__section-title">{t('Quality map')}</h3>
            <div className="row">
              <span className="small faint">{t('per-pixel alignment quality')}</span>
              <Badge tone={TONE[alignment.level]}>{levelLabel(alignment.level)}</Badge>
            </div>
          </div>
          {qualityMap ? (
            <div className="canvas-wrap">
              <img src={qualityMap} alt={t('Per-pixel alignment-quality heatmap')} />
            </div>
          ) : (
            <div className="result__notice">
              <span aria-hidden="true">ℹ</span>
              <span>{t('No alignment-quality map was reported for this result.')}</span>
            </div>
          )}
        </div>
      </div>
    </Card>
  )
}
