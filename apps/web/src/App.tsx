import { useEffect, useState } from 'react'
import { AlertCircle, Hand, RefreshCw, Sparkles } from 'lucide-react'
import {
  analyzePalmImage,
  deleteHistoryRecord,
  fetchHealth,
  fetchHistory,
  fetchHistoryDetail,
} from './api'
import { HistorySidebar } from './components/HistorySidebar'
import { PalmCanvas } from './components/PalmCanvas'
import { ReportPanel } from './components/ReportPanel'
import { UploadPanel } from './components/UploadPanel'
import type {
  AnalysisResponse,
  HealthResponse,
  HistoryItem,
  LineKey,
  UserProfileInput,
} from './types'

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [result, setResult] = useState<AnalysisResponse | null>(null)
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [activeLine, setActiveLine] = useState<LineKey | null>(null)
  const [profile, setProfile] = useState<UserProfileInput>({
    age: null,
    gender: 'unspecified',
  })
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const refreshHistory = async () => {
    try {
      const items = await fetchHistory(20)
      setHistory(items)
    } catch {
      // backend may still be starting
    }
  }

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null))
    refreshHistory()
  }, [])

  const handleUpload = async (file: File) => {
    setError(null)
    setIsLoading(true)
    setActiveLine(null)
    try {
      const res = await analyzePalmImage(file, profile)
      setResult(res)
      await refreshHistory()
    } catch (err) {
      setError(err instanceof Error ? err.message : '分析失败，请重试')
    } finally {
      setIsLoading(false)
    }
  }

  const handleSelectHistory = async (recordId: string) => {
    setError(null)
    try {
      const detail = await fetchHistoryDetail(recordId)
      setResult(detail)
      setActiveLine(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : '加载历史记录失败')
    }
  }

  const handleDeleteHistory = async (recordId: string) => {
    try {
      await deleteHistoryRecord(recordId)
      if (result?.record_id === recordId) setResult(null)
      await refreshHistory()
    } catch (err) {
      setError(err instanceof Error ? err.message : '删除失败')
    }
  }

  return (
    <div className="min-h-screen">
      {/* Top Header */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-950/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-amber-400 to-emerald-400 text-slate-950 shadow-lg shadow-amber-500/20">
              <Hand className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-50">AIHand v2</h1>
                <span className="rounded-full border border-amber-500/30 bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-300">
                  典籍向量 + DeepSeek
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                MediaPipe 对齐 · 轻量掌纹分割 · 典籍向量映射与流年推演
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs">
            {health && (
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 ${
                  health.status === 'ok'
                    ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                    : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    health.status === 'ok' ? 'bg-emerald-400' : 'bg-amber-400'
                  }`}
                />
                {health.status === 'ok' ? '模型就绪' : '模型初始化中'}
              </span>
            )}
            {result && (
              <button
                type="button"
                onClick={() => {
                  setResult(null)
                  setError(null)
                }}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-200 transition hover:border-amber-500/50 hover:text-amber-200"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                重新上传
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {error && (
          <div className="mb-5 flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {!result ? (
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="space-y-6 lg:col-span-8">
              <div className="rounded-2xl border border-slate-800/80 bg-slate-900/50 p-6">
                <div className="mb-2 inline-flex items-center gap-1.5 text-xs font-medium text-amber-300">
                  <Sparkles className="h-3.5 w-3.5" />
                  上传一张清晰掌心照，开启典籍向量映射与流年推演
                </div>
                <h2 className="text-2xl font-bold tracking-tight text-slate-50">
                  细析掌上三才九宫，推演流年关键转折
                </h2>
                <p className="mt-2 text-sm text-slate-400">
                  系统定位 21 处解剖关键点并精准分割主纹，结合 DeepSeek 拓扑识别与 135 条东西方经典相学断语库，
                  围绕性格短板、情感走势、事业财帛与关键岁数窗口输出雅致直白的深度解读。
                </p>
              </div>
              <UploadPanel
                isLoading={isLoading}
                profile={profile}
                onProfileChange={setProfile}
                onUpload={handleUpload}
              />
            </div>

            <div className="lg:col-span-4">
              <HistorySidebar
                items={history}
                activeId={null}
                onSelect={handleSelectHistory}
                onDelete={handleDeleteHistory}
              />
            </div>
          </div>
        ) : (
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="space-y-4 lg:col-span-5">
              <PalmCanvas
                result={result}
                activeLine={activeLine}
                onSelectLine={setActiveLine}
              />
              <UploadPanel
                isLoading={isLoading}
                profile={profile}
                onProfileChange={setProfile}
                onUpload={handleUpload}
              />
              <HistorySidebar
                items={history}
                activeId={result.record_id}
                onSelect={handleSelectHistory}
                onDelete={handleDeleteHistory}
              />
            </div>

            <div className="lg:col-span-7">
              <ReportPanel
                result={result}
                activeLine={activeLine}
                onSelectLine={setActiveLine}
              />
            </div>
          </div>
        )}
      </main>
    </div>
  )
}

export default App
