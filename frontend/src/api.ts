export type Config = { model: string; demo: boolean; tools: string[] }
export type Session = { id: string; title: string; updated_at: string; created_at: string; summary_until_seq: number }
export type Message = {
  seq: number; run_id: string; status: string; role: 'assistant'|'tool'|'user'
  content: string; tool_name: string|null; created_at: string
}
export type Run = {
  id: string; session_id: string; request_id: string; status: string; step_count: number
  input_tokens: number; output_tokens: number; error_message: string|null; duration_ms: number
}
export type Event = {
  id: number; run_id: string; step_index: number; event_type: string; tool_name: string|null
  status: string; duration_ms: number|null; created_at: string; details: Record<string, unknown>
}
export type ChatResult = {run_id: string; status: string; answer: string|null; error: string|null}
export type Pending = {request_id: string; message: string; error?: string}

export class ApiError extends Error {
  constructor(readonly status: number, detail: string) { super(detail) }
}

async function api<T>(path: string, body?: object): Promise<T> {
  const response = await fetch('/api' + path, body ? {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body),
  } : {cache:'no-store'})
  if (!response.ok) {
    const message = await response.json().catch(() => ({}))
    throw new ApiError(response.status, message.detail || '服务暂时不可用，请稍后重试。')
  }
  return response.json()
}

const url = (sid: string) => '/sessions/' + encodeURIComponent(sid)
export const agent = {
  config: () => api<Config>('/config'),
  sessions: () => api<Session[]>('/sessions'),
  create: () => api<Session>('/sessions', {}),
  history: (sid: string) => api<Message[]>(url(sid) + '/messages'),
  chat: (sid: string, request: Pending) => api<ChatResult>(url(sid) + '/chat', {
    message: request.message, request_id: request.request_id,
  }),
  request: (sid: string, id: string) => api<Run>(url(sid) + '/requests/' + encodeURIComponent(id)),
  run: (id: string) => api<Run>('/runs/' + encodeURIComponent(id)),
  traces: (id: string) => api<Event[]>('/runs/' + encodeURIComponent(id) + '/traces'),
}

export const examples = {
  umbrella: '帮我查一下上海明天的天气，如果下雨就记个带伞的待办。',
  weekly: '帮我写周报并记个提交周报的待办。本周完成登录联调，下周做回归测试。',
  intro: '我叫小林。', recall: '我叫什么名字？',
  rain: '上海明天会下雨吗？', allowance: '出差 5 天有多少补贴？', report: '帮我找一下周报模板',
  calc: '帮我计算 128 × 32', follow: '再乘以 0.85', todos: '我的待办有哪些？', complete: '把刚才的待办标为完成',
}

export const toolTitles: Record<string, string> = {
  weather:'查询天气', calculator:'计算器', todo_add:'添加待办', todo_list:'查询待办',
  todo_complete:'完成待办', search:'搜索知识库',
}

export const errorText = (e: unknown) => e instanceof ApiError ? e.message : '无法连接本地服务，请检查服务是否已启动。'
export const time = (iso: string) => new Date(iso).toLocaleTimeString('zh-CN', {hour:'2-digit', minute:'2-digit', hour12:false})
export const number = (value: number) => value.toLocaleString('en-US')
export function elapsed(ms: number | null) {
  if (ms === null) return ''
  if (ms >= 1000) return (ms / 1000).toFixed(2) + ' s'
  return (ms >= 10 ? Math.round(ms) : ms < 0.01 ? '<0.01' : +ms.toFixed(2)) + ' ms'
}
