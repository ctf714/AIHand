import type { AnalysisResponse, HealthResponse, HistoryItem, UserProfileInput } from './types'

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json()
    if (typeof data?.detail === 'string') return data.detail
  } catch {
    // ignore JSON parse failure
  }
  return `请求失败 (HTTP ${res.status})`
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/v1/health')
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function analyzePalmImage(
  file: File,
  profile: UserProfileInput,
): Promise<AnalysisResponse> {
  const form = new FormData()
  form.append('file', file)
  if (profile.age !== null && Number.isFinite(profile.age)) {
    form.append('age', String(profile.age))
  }
  form.append('gender', profile.gender)

  const res = await fetch('/api/v1/analyze', {
    method: 'POST',
    body: form,
  })
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function fetchHistory(limit = 20): Promise<HistoryItem[]> {
  const res = await fetch(`/api/v1/history?limit=${limit}`)
  if (!res.ok) throw new Error(await parseError(res))
  const data = await res.json()
  return data.items ?? []
}

export async function fetchHistoryDetail(recordId: string): Promise<AnalysisResponse> {
  const res = await fetch(`/api/v1/history/${encodeURIComponent(recordId)}`)
  if (!res.ok) throw new Error(await parseError(res))
  return res.json()
}

export async function deleteHistoryRecord(recordId: string): Promise<void> {
  const res = await fetch(`/api/v1/history/${encodeURIComponent(recordId)}`, {
    method: 'DELETE',
  })
  if (!res.ok) throw new Error(await parseError(res))
}
