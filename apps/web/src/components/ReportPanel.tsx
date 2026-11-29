import { AlertTriangle, Cpu, Hand, Info, Sparkles, Timer } from 'lucide-react'
import { LINE_META, type AnalysisResponse, type LineKey } from '../types'

interface ReportPanelProps {
  result: AnalysisResponse
  activeLine: LineKey | null
  onSelectLine: (line: LineKey | null) => void
}

export function ReportPanel({ result, activeLine, onSelectLine }: ReportPanelProps) {
  const { interpretation, hand_shape, quality, timing_ms } = result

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

      {/* Headline Summary Card */}
      <div className="rounded-2xl border border-slate-800/80 bg-slate-900/75 p-5 backdrop-blur">
        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/15 px-2.5 py-0.5 font-medium text-amber-200">
            <Hand className="h-3 w-3" />
            {hand_shape.handedness === 'Left' ? '左手' : '右手'} · {hand_shape.hand_element}
          </span>
          <span className="inline-flex items-center gap-1 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 text-sky-300">
            <Cpu className="h-3 w-3" />
            分类：{result.classifier_backend}
          </span>
          {timing_ms.total_ms && (
            <span className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-950/60 px-2.5 py-0.5 text-slate-400">
              <Timer className="h-3 w-3" />
              {Math.round(timing_ms.total_ms)} ms
            </span>
          )}
        </div>

        <h2 className="mt-3 text-xl font-bold tracking-tight text-slate-50">
          {interpretation.headline}
        </h2>
        <p className="mt-2 text-sm leading-relaxed text-slate-300">
          {interpretation.overall_summary}
        </p>

        {interpretation.special_notes.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-2">
            {interpretation.special_notes.map((note) => (
              <span
                key={note}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs text-emerald-200"
              >
                <Sparkles className="h-3.5 w-3.5 shrink-0" />
                {note}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Dimension Cards */}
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

              <p className="mt-2 text-xs leading-relaxed text-slate-300">{dim.detail}</p>

              {/* Quantitative Geometric Evidence */}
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

              {lineObj?.detected && lineObj.reason && (
                <p className="mt-2 text-[11px] text-slate-500">
                  识别依据：{lineObj.reason}
                </p>
              )}
            </div>
          )
        })}
      </div>

      {/* Disclaimer */}
      <div className="flex items-start gap-2 rounded-xl border border-slate-800/70 bg-slate-950/60 p-3 text-[11px] text-slate-400">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" />
        <div>
          <p>{interpretation.disclaimer}</p>
          <p className="mt-1 text-slate-500">解读引擎：{interpretation.generated_by}</p>
        </div>
      </div>
    </div>
  )
}
