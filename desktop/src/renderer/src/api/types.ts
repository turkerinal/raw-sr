
export type Rect = [number, number, number, number]

export interface FrameInfo {
  id: string
  path: string
  name: string
  width: number
  height: number
  thumbnail: string
  preview: string
  sharpness: number
  blurry: boolean
}

export interface RejectedFile {
  path: string
  reason: string
}

export interface FilesResponse {
  frames: FrameInfo[]
  rejected: RejectedFile[]
}

export interface MotionInfo {
  avg_shift: number
  max_shift: number
  sufficient: boolean
  message: string
  shifts: Array<[number, number]>
}

export interface SrRatioInfo {
  requested: number
  achievable: number
  coverage_fraction: number
  message: string
}

export interface AnalyzeResponse {
  motion: MotionInfo
  sr_ratio: SrRatioInfo
  usable_frames: number
  total_frames: number
  per_frame_usable: boolean[]
}

export interface JobStatus {
  state: 'queued' | 'running' | 'done' | 'error' | 'cancelled'
  progress: number
  message: string
  error: string | null
  error_kind?: string | null
}

export interface Metrics {
  hf_gain_db: number
  hf_gain_db_linear: number
  sharpness_ratio: number
  mean_shift_px: number
  max_shift_px: number
  registration: string
  hf_gain_db_vs_single?: number | null
  sharpness_gain_vs_single?: number | null
  frame_noise_sigma?: number[] | null
  fusion_weight_spread?: number | null
  ibp_iterations?: number
  ibp_summary?: string
  drizzle_pixfrac?: number
  drizzle_subsamples?: number
  reference_index?: number
  mean_align_score?: number
  fusion?: string
  fusion_reason?: string
}

export interface Report {
  used_frames: number
  total_frames: number
  ratio: number
  hr_shape: [number, number, number]
  roi: Rect
  roi_clipped: boolean
  metrics: Metrics
  low_coverage_warning: boolean
  memory_warning?: string | null
}

export interface ViewTransform {
  gamma: number
  brightness: number
  contrast: number
}

export interface AlignmentFrame {
  id: string
  shift: [number, number]
  zncc: number
  residual: number
  used: boolean
}

export interface Alignment {
  score: number
  level: 'ok' | 'warn' | 'bad'
  message: string
  mean_zncc: number
  min_zncc: number
  per_frame: AlignmentFrame[]
  map: string
}

export interface ResultPayload {
  report: Report
  images: {
    fused: string
    before: string
    width: number
    height: number
  }
  alignment: Alignment
  view_transform: ViewTransform
}

export interface ProcessRequest {
  paths: string[]
  target_roi?: Rect
  sr_ratio: number
  registration?: 'homography' | 'translation'
  fusion?: 'auto' | 'map' | 'demosaic_drizzle' | null
  exclude?: string[]
  use_opencl?: boolean | null
  robust_fusion?: boolean | null
  memory_budget_bytes?: number | null
}

export interface ExportRequest {
  job_id: string
  kind: 'master' | 'baked'
  output_path: string
  view_transform?: ViewTransform
}

export interface RenderResponse {
  fused: string
  before: string
  width: number
  height: number
}
