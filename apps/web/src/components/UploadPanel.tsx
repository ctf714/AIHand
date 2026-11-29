import { useRef, useState } from 'react'
import { Camera, CheckCircle2, Loader2, UploadCloud } from 'lucide-react'

interface UploadPanelProps {
  isLoading: boolean
  onUpload: (file: File) => void
}

const PIPELINE_STEPS = [
  'MediaPipe 21 关键点定位与规范化对齐',
  'ResNet34-UNet 轻量掌纹分割推理',
  '骨架拓扑图拆解与分叉点提取',
  'DeepSeek 视觉+几何主线分类',
  '无量纲特征量化与手相规则解读',
]

export function UploadPanel({ isLoading, onUpload }: UploadPanelProps) {
  const inputRef = useRef<HTMLInputElement | null>(null)
  const [isDragging, setIsDragging] = useState(false)

  const handleFiles = (files: FileList | null) => {
    const f = files?.[0]
    if (f) onUpload(f)
  }

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        setIsDragging(true)
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setIsDragging(false)
        handleFiles(e.dataTransfer.files)
      }}
      onClick={() => !isLoading && inputRef.current?.click()}
      className={`relative cursor-pointer rounded-2xl border-2 border-dashed p-6 text-center transition ${
        isDragging
          ? 'border-amber-400 bg-amber-500/10'
          : 'border-slate-700/80 bg-slate-900/60 hover:border-amber-500/50 hover:bg-slate-900/90'
      } ${isLoading ? 'pointer-events-none opacity-90' : ''}`}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp,image/bmp"
        className="hidden"
        onChange={(e) => {
          handleFiles(e.target.files)
          e.target.value = ''
        }}
      />

      {isLoading ? (
        <div className="mx-auto max-w-md py-4">
          <Loader2 className="mx-auto mb-3 h-10 w-10 animate-spin text-amber-400" />
          <h3 className="text-base font-semibold text-slate-100">正在执行五阶段掌纹分析…</h3>
          <ul className="mt-4 space-y-2 text-left text-xs text-slate-300">
            {PIPELINE_STEPS.map((step) => (
              <li key={step} className="flex items-center gap-2">
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-amber-400/80" />
                <span>{step}</span>
              </li>
            ))}
          </ul>
        </div>
      ) : (
        <div className="py-4">
          <div className="mx-auto mb-3 flex h-14 w-14 items-center justify-center rounded-2xl bg-amber-500/15 text-amber-300">
            <UploadCloud className="h-7 w-7" />
          </div>
          <h3 className="text-base font-semibold text-slate-100">
            点击上传或拖拽手掌照片
          </h3>
          <p className="mt-1.5 text-xs text-slate-400">
            支持 JPG / PNG / WebP（≤ 15MB），五指自然张开、光线均匀效果最佳
          </p>
          <div className="mt-4 inline-flex items-center gap-2 rounded-xl bg-amber-500 px-4 py-2 text-xs font-semibold text-slate-950 shadow-lg shadow-amber-500/20">
            <Camera className="h-4 w-4" />
            选择图片 / 拍照分析
          </div>
        </div>
      )}
    </div>
  )
}
