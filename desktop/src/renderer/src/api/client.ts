import { call } from './invoke'
import type {
  AnalyzeResponse,
  ExportRequest,
  FilesResponse,
  JobStatus,
  ProcessRequest,
  Rect,
  RenderResponse,
  ResultPayload,
  ViewTransform
} from './types'

export const api = {
  health: () => call<{ status: string; version: string }>('health', {}),

  capabilities: () => call<Record<string, unknown>>('capabilities', {}),

  addFiles: (paths: string[]) => call<FilesResponse>('add_files', { paths }),

  analyze: (body: {
    paths: string[]
    target_roi?: Rect | null
    search_area?: Rect | null
    sr_ratio: number
    k_threshold?: number
  }) => call<AnalyzeResponse>('analyze', body),

  process: (body: ProcessRequest) => call<{ job_id: string }>('process', body),

  jobStatus: (jobId: string) => call<JobStatus>('job_status', { job_id: jobId }),

  cancel: (jobId: string) => call<{ cancelled: boolean }>('cancel', { job_id: jobId }),

  result: (jobId: string) => call<ResultPayload>('result', { job_id: jobId }),

  render: (jobId: string, viewTransform: ViewTransform) =>
    call<RenderResponse>('render', { job_id: jobId, view_transform: viewTransform }),

  export: (body: ExportRequest) => call<{ output_path: string }>('export', body),

  quality: (paths: string[], thresholdRatio?: number) =>
    call<{ flags: boolean[]; scores: number[] }>('quality', {
      paths,
      threshold_ratio: thresholdRatio
    })
}
