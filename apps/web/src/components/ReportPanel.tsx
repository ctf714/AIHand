import { useState } from 'react'
import {
  AlertTriangle,
  BookOpen,
  ChevronDown,
  ChevronUp,
  Compass,
  Cpu,
  Hand,
  Info,
  ShieldAlert,
  Sparkles,
  Timer,
  TrendingUp,
} from 'lucide-react'
import { LINE_META, type AnalysisResponse, type LineKey } from '../types'

interface ReportPanelProps {
  result: AnalysisResponse
  activeLine: LineKey | null
  onSelectLine: (line: LineKey | null) => void
}

const RELATION_STYLE: Record<string, { label: string; cls: string }> = {
  past_echo: { label: '早年印证', cls: 'border-slate-700 bg-slate-800/80 text-slate-300' },
  current_window: { label: '当下关口', cls: 'border-amber-400/60 bg-amber-500/20 text-amber-200' },
  near_term: { label: '近期走势', cls: 'border-emerald-400/50 bg-emerald-500/15 text-emerald-200' },
  mid_long_term: { label: '中长期推演', cls: 'border-sky-400/40 bg-sky-500/15 text-sky-200' },
}

export function ReportPanel({ result, activeLine, onSelectLine }: ReportPanelProps) {
  const [showCanons, setShowCanons] = useState(false)
  const { interpretation, hand_shape, quality, timing_ms, user_profile, global_features } = result

  const genderLabel =
    user_profile?.gender === 'male'
      ? '乾造・男'
      : user_profile?.gender === 'female'
        ? '坤造・女'
        : null

  return (
    <div className="space-y-4">
      {/* Quality warnings if any */}
      {quality.warnings.length > 0 && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
          <div className="mb-1 flex items-center gap-1.5 font-semibold">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            拍摄质量提示
          </div>
          <ul className="list-disc space-y-0.5 pl-5">
            {quality.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {/* 1. Core Summary Card */}
      <div className="rounded-2xl border border-slate-800/80 bg-slate-900/80 p-5 backdrop-blur">
        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/15 px-2.5 py-0.5 font-medium text-amber-200">
            <Hand className="h-3 w-3" />
            {hand_shape.handedness === 'Left' ? '左手' : '右手'} · {hand_shape.hand_element}
          </span>
          {(user_profile?.age || genderLabel) && (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-emerald-200">
              {[genderLabel, user_profile?.age ? `${user_profile.age}岁` : null]
                .filter(Boolean)
                .join(' · ')}
            </span>
          )}
          <span className="inline-flex items-center gap-1 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 text-sky-300">
            <Cpu className="h-3 w-3" />
            {result.classifier_backend}
          </span>
          {timing_ms.total_ms && (
            <span className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-950/60 px-2.5 py-0.5 text-slate-400">
              <Timer className="h-3 w-3" />
              {(timing_ms.total_ms / 1000).toFixed(1)} s
            </span>
          )}
        </div>

        <div className="mt-3 flex flex-wrap items-baseline gap-2.5">
          <h2 className="text-xl font-bold tracking-tight text-slate-50">
            {interpretation.headline}
          </h2>
          {interpretation.archetype_tag && (
            <span className="rounded-lg border border-amber-400/30 bg-amber-400/10 px-2 py-0.5 text-xs font-medium text-amber-300">
              {interpretation.archetype_tag}
            </span>
          )}
        </div>

        <p className="mt-3 text-sm leading-7 text-slate-200">
          {interpretation.overall_summary}
        </p>

        {interpretation.special_notes.length > 0 && (
          <div className="mt-3 space-y-1.5">
            {interpretation.special_notes.map((note) => (
              <div
                key={note}
                className="flex items-start gap-2 rounded-xl border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs text-slate-300"
              >
                <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                <span>{note}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 2. Timeline Predictions (Core Forecast Section) */}
      {interpretation.timeline_predictions && interpretation.timeline_predictions.length > 0 && (
        <div className="rounded-2xl border border-amber-500/25 bg-slate-900/75 p-5 backdrop-blur">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Compass className="h-4 w-4 text-amber-400" />
              <h3 className="text-sm font-bold text-slate-100">流年运势推演与关键转折窗</h3>
            </div>
            {global_features?.tian_ren_gap_ratio !== null && global_features?.tian_ren_gap_ratio !== undefined && (
              <span className="text-[11px] text-slate-400">
                明堂天人间距 {(global_features.tian_ren_gap_ratio * 100).toFixed(1)}%
              </span>
            )}
          </div>

          <div className="relative space-y-4 pl-5 before:absolute before:top-2 before:bottom-2 before:left-[7px] before:w-px before:bg-gradient-to-b before:from-amber-400/60 before:via-emerald-400/40 before:to-slate-700">
            {interpretation.timeline_predictions.map((item, idx) => {
              const relStyle = RELATION_STYLE[item.relation_to_now] || RELATION_STYLE.near_term
              const isHighlight =
                item.relation_to_now === 'current_window' || item.relation_to_now === 'near_term'
              return (
                <div
                  key={`${item.age_range}-${idx}`}
                  className={`relative rounded-xl border p-3.5 transition ${
                    isHighlight
                      ? 'border-amber-500/35 bg-slate-950/80'
                      : 'border-slate-800/80 bg-slate-950/50'
                  }`}
                >
                  <span
                    className={`absolute -left-[18px] top-4 h-2.5 w-2.5 rounded-full ring-4 ring-slate-900 ${
                      isHighlight ? 'bg-amber-400' : 'bg-slate-500'
                    }`}
                  />
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-bold text-amber-300">{item.age_range}</span>
                    <span className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${relStyle.cls}`}>
                      {item.stage_label || relStyle.label}
                    </span>
                    {item.theme && (
                      <span className="text-xs font-semibold text-slate-100">· {item.theme}</span>
                    )}
                  </div>
                  <p className="mt-2 text-xs leading-6 text-slate-200">{item.prediction}</p>
                  {item.advice && (
                    <p className="mt-2 rounded-lg bg-emerald-500/10 px-2.5 py-1.5 text-[11px] leading-5 text-emerald-200">
                      <span className="font-semibold">趋避建议：</span>
                      {item.advice}
                    </p>
                  )}
                  {item.anchor_basis && (
                    <p className="mt-1.5 text-[10px] text-slate-500">
                      刻度依据：{item.anchor_basis}
                    </p>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* 3. Strengths vs Blind Spots (No-fluff direct contrast) */}
      {(interpretation.strengths?.length > 0 || interpretation.blind_spots?.length > 0) && (
        <div className="grid gap-3 sm:grid-cols-2">
          {interpretation.strengths?.length > 0 && (
            <div className="rounded-2xl border border-emerald-500/25 bg-slate-900/70 p-4">
              <div className="mb-2.5 flex items-center gap-1.5 text-xs font-bold text-emerald-300">
                <TrendingUp className="h-4 w-4" />
                核心禀赋与破局优势
              </div>
              <ul className="space-y-2 text-xs leading-5 text-slate-200">
                {interpretation.strengths.map((s, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" />
                    <span>{s}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {interpretation.blind_spots?.length > 0 && (
            <div className="rounded-2xl border border-rose-500/25 bg-slate-900/70 p-4">
              <div className="mb-2.5 flex items-center gap-1.5 text-xs font-bold text-rose-300">
                <ShieldAlert className="h-4 w-4" />
                易踩坑点与避坑提示
              </div>
              <div className="space-y-2.5 text-xs">
                {interpretation.blind_spots.map((b, i) => (
                  <div key={i} className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-2.5">
                    <div className="font-semibold text-rose-200">{b.title}</div>
                    <p className="mt-1 leading-5 text-slate-300">{b.issue}</p>
                    {b.advice && (
                      <p className="mt-1 leading-5 text-amber-200/90">
                        <span className="font-medium">应对：</span>
                        {b.advice}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* 4. Deep Four-Dimension Cards */}
      <div className="space-y-3">
        {interpretation.dimensions.map((dim) => {
          const lineRef = dim.line_ref
          const meta = lineRef ? LINE_META[lineRef] : null
          const isFocused = lineRef !== null && activeLine === lineRef
          const lineObj = lineRef ? result.lines[lineRef] : null

          return (
            <div
              key={dim.key}
              onMouseEnter={() => lineRef && lineObj?.detected && onSelectLine(lineRef)}
              onMouseLeave={() => onSelectLine(null)}
              className={`rounded-2xl border p-4 transition ${
                isFocused
                  ? 'border-amber-400/60 bg-slate-900 shadow-lg shadow-amber-500/10'
                  : 'border-slate-800/80 bg-slate-900/65 hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {meta && <span className={`h-2.5 w-2.5 rounded-full ${meta.badgeClass}`} />}
                  <h3 className="text-sm font-semibold text-slate-100">{dim.title}</h3>
                  {meta && (
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                      {meta.label}
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-amber-400 to-emerald-400"
                      style={{ width: `${dim.score}%` }}
                    />
                  </div>
                  <span className="text-xs font-semibold text-amber-300">{dim.score}</span>
                </div>
              </div>

              <p className="mt-2.5 text-xs leading-6 text-slate-200">{dim.detail}</p>

              {dim.evidence.length > 0 && (
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {dim.evidence.map((ev) => (
                    <span
                      key={ev}
                      className="rounded-md border border-slate-800 bg-slate-950/70 px-2 py-0.5 text-[11px] text-slate-400"
                    >
                      {ev}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )
        })}
      </div>

      {/* 5. Collapsible Canon Vector Mapping Traceability Drawer */}
      {interpretation.matched_canons && interpretation.matched_canons.length > 0 && (
        <div className="rounded-2xl border border-slate-800/80 bg-slate-900/50">
          <button
            type="button"
            onClick={() => setShowCanons((v) => !v)}
            className="flex w-full items-center justify-between px-4 py-3 text-left text-xs text-slate-300 transition hover:text-amber-200"
          >
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-amber-400/80" />
              <span className="font-medium">
                典籍特征向量映射参考（已从 {result.image_meta.canon_bank_size ?? 135} 条典籍断语中匹配{' '}
                {interpretation.matched_canons.length} 条）
              </span>
            </div>
            {showCanons ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
          </button>

          {showCanons && (
            <div className="grid gap-2 border-t border-slate-800/80 p-3 sm:grid-cols-2">
              {interpretation.matched_canons.map((c) => (
                <div
                  key={c.canon_id}
                  className="rounded-xl border border-slate-800/70 bg-slate-950/60 p-3 text-[11px]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-amber-200">{c.title}</span>
                    <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-300">
                      匹配 {Math.round(c.similarity * 100)}%
                    </span>
                  </div>
                  <p className="mt-1 italic text-slate-300">「{c.classical_quote}」</p>
                  <p className="mt-1 text-[10px] text-slate-500">出处：{c.source}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Disclaimer */}
      <div className="flex items-start gap-2 rounded-xl border border-slate-800/70 bg-slate-950/60 p-3 text-[11px] text-slate-400">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" />
        <div>
          <p>{interpretation.disclaimer}</p>
          <p className="mt-1 text-slate-500">推演引擎：{interpretation.generated_by}</p>
        </div>
      </div>
    </div>
  )
}
