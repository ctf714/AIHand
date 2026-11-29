import { Clock, Trash2 } from 'lucide-react'
import type { HistoryItem } from '../types'

interface HistorySidebarProps {
  items: HistoryItem[]
  activeId: string | null
  onSelect: (recordId: string) => void
  onDelete: (recordId: string) => void
}

export function HistorySidebar({
  items,
  activeId,
  onSelect,
  onDelete,
}: HistorySidebarProps) {
  if (items.length === 0) {
    return (
      <div className="rounded-2xl border border-slate-800/80 bg-slate-900/50 p-4 text-center text-xs text-slate-500">
        暂无历史分析记录
      </div>
    )
  }

  return (
    <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-4 backdrop-blur">
      <div className="mb-3 flex items-center gap-1.5 text-xs font-semibold text-slate-300">
        <Clock className="h-3.5 w-3.5 text-amber-400" />
        历史记录 ({items.length})
      </div>
      <div className="space-y-2">
        {items.map((item) => {
          const isActive = item.record_id === activeId
          return (
            <div
              key={item.record_id}
              onClick={() => onSelect(item.record_id)}
              className={`group flex cursor-pointer items-center gap-3 rounded-xl border p-2 transition ${
                isActive
                  ? 'border-amber-500/50 bg-amber-500/10'
                  : 'border-slate-800/70 bg-slate-950/50 hover:border-slate-700'
              }`}
            >
              <img
                src={item.roi_image_url}
                alt={item.filename}
                className="h-11 w-11 shrink-0 rounded-lg border border-slate-800 object-cover"
              />
              <div className="min-w-0 flex-1">
                <div className="truncate text-xs font-medium text-slate-200">
                  {item.headline}
                </div>
                <div className="mt-0.5 flex items-center gap-2 text-[10px] text-slate-500">
                  <span>{item.handedness === 'Left' ? '左手' : '右手'}</span>
                  <span>主线 {item.detected_main_lines}/3</span>
                </div>
              </div>
              <button
                type="button"
                title="删除记录"
                onClick={(e) => {
                  e.stopPropagation()
                  onDelete(item.record_id)
                }}
                className="rounded-lg p-1.5 text-slate-500 opacity-0 transition hover:bg-rose-500/15 hover:text-rose-300 group-hover:opacity-100"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          )
        })}
      </div>
    </div>
  )
}
