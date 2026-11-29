import { useRef, useState } from 'react'
import { Calendar, Camera, CheckCircle2, Loader2, UploadCloud, User } from 'lucide-react'
import type { GenderType, UserProfileInput } from '../types'

interface UploadPanelProps {
  isLoading: boolean
  profile: UserProfileInput
  onProfileChange: (next: UserProfileInput) => void
  onUpload: (file: File) => void
}

const PIPELINE_STEPS = [
  'MediaPipe 21 关键点定位与九宫掌丘对齐',
  'ResNet34-UNet 轻量掌纹分割与拓扑拆解',
  'DeepSeek 视觉+几何主线分类',
  '135 条东西方手相典籍特征向量映射',
  '流年刻度推演与深度断语生成',
]

const GENDER_OPTIONS: { value: GenderType; label: string }[] = [
  { value: 'unspecified', label: '不透露' },
  { value: 'male', label: '男' },
  { value: 'female', label: '女' },
]

export function UploadPanel({
  isLoading,
  profile,
  onProfileChange,
  onUpload,
}: UploadPanelProps) {
  const inputRef = useRef<HTMLInputElement | null>(null)
  const [isDragging, setIsDragging] = useState(false)

  const handleFiles = (files: FileList | null) => {
    const f = files?.[0]
    if (f) onUpload(f)
  }

  return (
    <div className="space-y-3">
      {/* Optional Age & Gender bar for personalized timeline prediction */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800/80 bg-slate-900/70 px-4 py-3 text-xs backdrop-blur">
        <div className="flex items-center gap-2">
          <Calendar className="h-3.5 w-3.5 text-amber-400" />
          <label htmlFor="age-input" className="text-slate-300">
            年龄（选填）
          </label>
          <input
            id="age-input"
            type="number"
            min={10}
            max={99}
            placeholder="如 26"
            disabled={isLoading}
            value={profile.age ?? ''}
            onChange={(e) => {
              const raw = e.target.value.trim()
              if (!raw) {
                onProfileChange({ ...profile, age: null })
              } else {
                const n = Number.parseInt(raw, 10)
                if (!Number.isNaN(n)) {
                  onProfileChange({ ...profile, age: Math.max(10, Math.min(99, n)) })
                }
              }
            }}
            className="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100 placeholder:text-slate-600 focus:border-amber-400 focus:outline-none"
          />
          <span className="hidden text-[11px] text-slate-500 sm:inline">用于精准锚定当下与近三年流年</span>
        </div>

        <div className="flex items-center gap-2">
          <User className="h-3.5 w-3.5 text-amber-400" />
          <span className="text-slate-300">性别（选填）</span>
          <div className="inline-flex rounded-lg border border-slate-800 bg-slate-950 p-0.5">
            {GENDER_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                disabled={isLoading}
                onClick={() => onProfileChange({ ...profile, gender: opt.value })}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                  profile.gender === opt.value
                    ? 'bg-amber-500/20 text-amber-200'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Dropzone */}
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
            <h3 className="text-base font-semibold text-slate-100">正在执行五阶段掌纹推演…</h3>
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
          <div className="py-3">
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
              选择图片 / 拍照推演
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
