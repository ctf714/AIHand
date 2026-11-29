export type LineKey = 'heart_line' | 'head_line' | 'life_line' | 'fate_line'
export type GenderType = 'unspecified' | 'male' | 'female'

export interface UserProfileInput {
  age: number | null
  gender: GenderType
}

export interface QualityReport {
  width: number
  height: number
  brightness: number
  blur_score: number
  is_acceptable: boolean
  warnings: string[]
}

export interface TimelineEvent {
  line_type: LineKey | 'other'
  event_type: string
  arc_t: number
  age_mid: number
  age_range: string
  mount_zone: string
  note: string
}

export interface LineFeatures {
  norm_length: number
  straight_length: number
  curvature: number
  max_arch_ratio: number
  mean_angle_deg: number
  clarity: number
  early_clarity: number
  mid_clarity: number
  late_clarity: number
  clarity_trend: string
  breaks: number
  forks: number
  start_point_norm: [number, number]
  end_point_norm: [number, number]
  start_mount: string
  end_mount: string
  end_zone: string
  head_life_joined_ratio: number | null
  head_life_split_age: number | null
}

export interface PalmGlobalFeatures {
  tian_ren_gap_ratio: number | null
  mingtang_state: string
  is_simian_line: boolean
  is_chuan_palm: boolean
  head_life_relation: string
  total_detected_main: number
  auxiliary_line_count: number
  hand_role_note: string
  timeline_events: TimelineEvent[]
}

export interface ClassifiedLineOut {
  line_type: LineKey | 'other'
  detected: boolean
  confidence: number
  reason: string
  segment_ids: number[]
  points_original: [number, number][]
  points_roi: [number, number][]
  features: LineFeatures | null
}

export interface HandShapeFeatures {
  palm_aspect_ratio: number
  finger_to_palm_ratio: number
  hand_element: string
  handedness: string
}

export interface MatchedCanonCard {
  canon_id: string
  category: string
  title: string
  source: string
  classical_quote: string
  similarity: number
  matched_reason: string
}

export interface TimelinePrediction {
  stage_label: string
  age_range: string
  relation_to_now: 'past_echo' | 'current_window' | 'near_term' | 'mid_long_term' | string
  theme: string
  prediction: string
  advice: string
  anchor_basis: string
}

export interface BlindSpotItem {
  title: string
  issue: string
  advice: string
}

export interface InterpretationDimension {
  key: string
  title: string
  line_ref: LineKey | null
  summary: string
  detail: string
  evidence: string[]
  score: number
}

export interface InterpretationReport {
  headline: string
  archetype_tag: string
  overall_summary: string
  strengths: string[]
  blind_spots: BlindSpotItem[]
  timeline_predictions: TimelinePrediction[]
  dimensions: InterpretationDimension[]
  special_notes: string[]
  matched_canons: MatchedCanonCard[]
  generated_by: string
  disclaimer: string
}

export interface AnalysisResponse {
  record_id: string
  created_at: string
  image_url: string | null
  roi_image_url: string | null
  user_profile: UserProfileInput
  image_meta: {
    width: number
    height: number
    roi_size: number
    handedness: string
    was_flipped: boolean
    seg_backend: string
    candidate_segments: number
    canon_bank_size?: number
  }
  quality: QualityReport
  landmarks_original: [number, number][]
  landmarks_roi: [number, number][]
  hand_shape: HandShapeFeatures
  global_features: PalmGlobalFeatures
  classifier_backend: string
  lines: Record<LineKey, ClassifiedLineOut>
  other_lines_original: [number, number][][]
  interpretation: InterpretationReport
  timing_ms: Record<string, number>
}

export interface HistoryItem {
  record_id: string
  created_at: string
  filename: string
  image_url: string
  roi_image_url: string
  handedness: string
  headline: string
  detected_main_lines: number
  classifier_backend: string
}

export interface HealthResponse {
  status: string
  version: string
  models: {
    hand_landmarker: boolean
    segmentation: boolean
    seg_onnx: boolean
  }
  deepseek: {
    configured: boolean
    model: string
    classifier_enabled: boolean
    interpreter_enabled: boolean
  }
}

export const LINE_META: Record<
  LineKey,
  { label: string; en: string; color: string; bgClass: string; badgeClass: string }
> = {
  heart_line: {
    label: '感情线',
    en: 'Heart Line',
    color: '#FB7185',
    bgClass: 'bg-rose-500/15 border-rose-500/40 text-rose-200',
    badgeClass: 'bg-rose-500',
  },
  head_line: {
    label: '智慧线',
    en: 'Head Line',
    color: '#38BDF8',
    bgClass: 'bg-sky-500/15 border-sky-500/40 text-sky-200',
    badgeClass: 'bg-sky-400',
  },
  life_line: {
    label: '生命线',
    en: 'Life Line',
    color: '#34D399',
    bgClass: 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200',
    badgeClass: 'bg-emerald-400',
  },
  fate_line: {
    label: '事业线',
    en: 'Fate Line',
    color: '#C084FC',
    bgClass: 'bg-purple-500/15 border-purple-500/40 text-purple-200',
    badgeClass: 'bg-purple-400',
  },
}
