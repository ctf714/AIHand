import { useEffect, useRef, useState } from 'react'
import { Download, Eye, EyeOff, Focus, Layers, Sparkles } from 'lucide-react'
import { LINE_META, type AnalysisResponse, type LineKey } from '../types'

interface PalmCanvasProps {
  result: AnalysisResponse
  activeLine: LineKey | null
  onSelectLine: (line: LineKey | null) => void
}

const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
]

const ALL_KEYS: LineKey[] = ['heart_line', 'head_line', 'life_line', 'fate_line']

export function PalmCanvas({ result, activeLine, onSelectLine }: PalmCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [viewMode, setViewMode] = useState<'original' | 'roi'>('original')
  const [showLandmarks, setShowLandmarks] = useState(true)
  const [showOtherLines, setShowOtherLines] = useState(false)
  const [visibleLines, setVisibleLines] = useState<Record<LineKey, boolean>>({
    heart_line: true,
    head_line: true,
    life_line: true,
    fate_line: true,
  })
  const [imgEl, setImgEl] = useState<HTMLImageElement | null>(null)

  const srcUrl =
    viewMode === 'roi'
      ? result.roi_image_url || result.image_url
      : result.image_url || result.roi_image_url

  useEffect(() => {
    if (!srcUrl) return
    let cancelled = false
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => {
      if (!cancelled) setImgEl(img)
    }
    img.src = srcUrl
    return () => {
      cancelled = true
    }
  }, [srcUrl])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !imgEl) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const w = imgEl.naturalWidth || 512
    const h = imgEl.naturalHeight || 512
    canvas.width = w
    canvas.height = h

    ctx.clearRect(0, 0, w, h)
    ctx.drawImage(imgEl, 0, 0, w, h)

    // Subtle dark scrim when hovering a specific line so the highlighted curve pops
    if (activeLine) {
      ctx.fillStyle = 'rgba(2, 6, 23, 0.28)'
      ctx.fillRect(0, 0, w, h)
    }

    const scaleFactor = Math.max(1, Math.min(w, h) / 512)

    // 1. Optional MediaPipe 21-landmark skeleton
    if (showLandmarks) {
      const lms = viewMode === 'roi' ? result.landmarks_roi : result.landmarks_original
      if (lms.length === 21) {
        ctx.save()
        ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)'
        ctx.lineWidth = 1.5 * scaleFactor
        for (const [a, b] of HAND_CONNECTIONS) {
          ctx.beginPath()
          ctx.moveTo(lms[a][0], lms[a][1])
          ctx.lineTo(lms[b][0], lms[b][1])
          ctx.stroke()
        }
        for (let i = 0; i < lms.length; i++) {
          const isPalmAnchor = [0, 1, 2, 5, 9, 13, 17].includes(i)
          ctx.beginPath()
          ctx.arc(lms[i][0], lms[i][1], (isPalmAnchor ? 4.2 : 2.6) * scaleFactor, 0, Math.PI * 2)
          ctx.fillStyle = isPalmAnchor ? 'rgba(251, 191, 36, 0.85)' : 'rgba(226, 232, 240, 0.55)'
          ctx.fill()
        }
        ctx.restore()
      }
    }

    // 2. Auxiliary lines (original view only)
    if (showOtherLines && viewMode === 'original') {
      ctx.save()
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.45)'
      ctx.lineWidth = 2 * scaleFactor
      ctx.lineCap = 'round'
      ctx.lineJoin = 'round'
      for (const pts of result.other_lines_original) {
        if (pts.length < 2) continue
        ctx.beginPath()
        ctx.moveTo(pts[0][0], pts[0][1])
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1])
        ctx.stroke()
      }
      ctx.restore()
    }

    // 3. Major classified lines (draw non-active first, active last on top)
    const orderedKeys = [...ALL_KEYS].sort((a, b) =>
      a === activeLine ? 1 : b === activeLine ? -1 : 0,
    )

    for (const key of orderedKeys) {
      if (!visibleLines[key]) continue
      const line = result.lines[key]
      if (!line?.detected) continue
      const pts = viewMode === 'roi' ? line.points_roi : line.points_original
      if (!pts || pts.length < 2) continue

      const isFocused = activeLine === key
      const isDimmed = activeLine !== null && activeLine !== key
      const meta = LINE_META[key]

      ctx.save()
      ctx.globalAlpha = isDimmed ? 0.25 : 1.0
      ctx.lineCap = 'round'
      ctx.lineJoin = 'round'

      // Outer dark halo for high legibility over skin tones
      ctx.beginPath()
      ctx.moveTo(pts[0][0], pts[0][1])
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1])
      ctx.strokeStyle = 'rgba(2, 6, 23, 0.72)'
      ctx.lineWidth = (isFocused ? 11 : 7) * scaleFactor
      ctx.stroke()

      // Vivid foreground curve with soft glow
      if (isFocused) {
        ctx.shadowColor = meta.color
        ctx.shadowBlur = 16 * scaleFactor
      }
      ctx.strokeStyle = meta.color
      ctx.lineWidth = (isFocused ? 6.5 : 4.2) * scaleFactor
      ctx.stroke()

      // Midpoint pill label
      const mid = pts[Math.floor(pts.length / 2)]
      const fontSize = Math.round((isFocused ? 16 : 13) * scaleFactor)
      ctx.shadowBlur = 0
      ctx.font = `600 ${fontSize}px "PingFang SC", "Microsoft YaHei", sans-serif`
      const textW = ctx.measureText(meta.label).width
      const padX = 8 * scaleFactor
      const padY = 4 * scaleFactor
      const bx = mid[0] - textW / 2 - padX
      const by = mid[1] - fontSize - padY * 2 - 4 * scaleFactor

      ctx.fillStyle = 'rgba(15, 23, 42, 0.88)'
      ctx.strokeStyle = meta.color
      ctx.lineWidth = 1.5 * scaleFactor
      ctx.beginPath()
      ctx.roundRect(bx, by, textW + padX * 2, fontSize + padY * 2, 6 * scaleFactor)
      ctx.fill()
      ctx.stroke()

      ctx.fillStyle = '#F8FAFC'
      ctx.fillText(meta.label, bx + padX, by + fontSize + padY * 0.4)
      ctx.restore()
    }
  }, [imgEl, result, viewMode, showLandmarks, showOtherLines, visibleLines, activeLine])

  const toggleLine = (key: LineKey) => {
    setVisibleLines((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  const handleDownload = () => {
    const canvas = canvasRef.current
    if (!canvas) return
    const link = document.createElement('a')
    link.download = `aihand_${result.record_id}_${viewMode}.png`
    link.href = canvas.toDataURL('image/png')
    link.click()
  }

  return (
    <div className="rounded-2xl border border-slate-800/80 bg-slate-900/70 p-4 backdrop-blur">
      {/* Toolbar */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-xl border border-slate-800 bg-slate-950/80 p-1 text-xs">
          <button
            type="button"
            onClick={() => setViewMode('original')}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
              viewMode === 'original'
                ? 'bg-amber-500/20 text-amber-200'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            原图叠加
          </button>
          <button
            type="button"
            onClick={() => setViewMode('roi')}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
              viewMode === 'roi'
                ? 'bg-amber-500/20 text-amber-200'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Focus className="h-3.5 w-3.5" />
            规范化掌心 (ROI)
          </button>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <button
            type="button"
            onClick={() => setShowLandmarks((v) => !v)}
            className={`flex items-center gap-1 rounded-lg border px-2.5 py-1.5 transition ${
              showLandmarks
                ? 'border-amber-500/40 bg-amber-500/15 text-amber-200'
                : 'border-slate-800 bg-slate-950/60 text-slate-400'
            }`}
          >
            {showLandmarks ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            21 关键点
          </button>
          {viewMode === 'original' && result.other_lines_original.length > 0 && (
            <button
              type="button"
              onClick={() => setShowOtherLines((v) => !v)}
              className={`flex items-center gap-1 rounded-lg border px-2.5 py-1.5 transition ${
                showOtherLines
                  ? 'border-slate-500 bg-slate-700/50 text-slate-100'
                  : 'border-slate-800 bg-slate-950/60 text-slate-400'
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              辅助纹 ({result.other_lines_original.length})
            </button>
          )}
          <button
            type="button"
            onClick={handleDownload}
            className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950/60 px-2.5 py-1.5 text-slate-300 transition hover:border-amber-500/40 hover:text-amber-200"
          >
            <Download className="h-3.5 w-3.5" />
            保存标注图
          </button>
        </div>
      </div>

      {/* Canvas Container */}
      <div className="relative flex items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
        <canvas
          ref={canvasRef}
          className="max-h-[540px] w-auto max-w-full object-contain"
        />
      </div>

      {/* Line Legend / Interactive Selector */}
      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
        {ALL_KEYS.map((key) => {
          const meta = LINE_META[key]
          const line = result.lines[key]
          const detected = Boolean(line?.detected)
          const isFocused = activeLine === key
          return (
            <div
              key={key}
              onMouseEnter={() => detected && onSelectLine(key)}
              onMouseLeave={() => onSelectLine(null)}
              onClick={() => detected && onSelectLine(isFocused ? null : key)}
              className={`group flex cursor-pointer items-center justify-between rounded-xl border px-3 py-2 text-xs transition ${
                isFocused
                  ? meta.bgClass
                  : detected
                    ? 'border-slate-800 bg-slate-950/60 text-slate-200 hover:border-slate-700'
                    : 'cursor-not-allowed border-slate-800/50 bg-slate-950/30 text-slate-500'
              }`}
            >
              <div className="flex items-center gap-2">
                <span
                  className={`h-2.5 w-2.5 rounded-full ${detected ? meta.badgeClass : 'bg-slate-700'}`}
                />
                <div>
                  <div className="font-medium">{meta.label}</div>
                  <div className="text-[10px] opacity-70">
                    {detected ? `置信 ${Math.round((line.confidence || 0) * 100)}%` : '未检出'}
                  </div>
                </div>
              </div>
              {detected && (
                <button
                  type="button"
                  title={visibleLines[key] ? '隐藏该线' : '显示该线'}
                  onClick={(e) => {
                    e.stopPropagation()
                    toggleLine(key)
                  }}
                  className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
                >
                  {visibleLines[key] ? (
                    <Eye className="h-3.5 w-3.5" />
                  ) : (
                    <EyeOff className="h-3.5 w-3.5" />
                  )}
                </button>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
