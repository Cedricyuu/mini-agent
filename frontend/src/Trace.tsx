import { useEffect, useState } from 'react'
import { Activity, Braces, ChevronDown, CircleAlert, Clock3, Coins, Layers, LoaderCircle, MessagesSquare, RefreshCw, Sparkles, Waypoints, X } from 'lucide-react'
import { agent, ApiError, elapsed, errorText, number, toolTitles, type Event, type Run } from './api'
import { CopyButton, Dialog, IconButton, ToolIcon } from './common'

type RecordSet = {run: Run; events: Event[]}

function useTrace(sid: string, runId?: string, request?: string) {
  const [record, show] = useState<RecordSet>()
  const [error, fail] = useState('')
  const [attempt, retry] = useState(0)
  useEffect(() => {
    show(undefined)
    fail('')
    if (!runId && !request) return
    let stopped = false
    let timer = 0
    async function read() {
      try {
        const run = request ? await agent.request(sid, request) : await agent.run(runId!)
        if (stopped || run.session_id !== sid) return
        const events = await agent.traces(run.id)
        if (stopped) return
        show({run, events})
        if (run.status !== 'running') return
      } catch (e) {
        // A locally queued request may not have reached begin_run yet.
        if (stopped) return
        if (!request || !(e instanceof ApiError) || e.status !== 404) {
          fail(errorText(e))
          return
        }
      }
      timer = window.setTimeout(read, 600)
    }
    // Give begin_run a chance to commit. Short requests go straight to the saved run.
    if (request) timer = window.setTimeout(read, 160)
    else read()
    return () => { stopped = true; clearTimeout(timer) }
  }, [sid, runId, request, attempt])
  return {record,error,retry:()=>retry(attempt+1)}
}

function visibleEvents({events, run}: RecordSet) {
  return events.filter((event,i) => {
    switch (event.event_type) {
      case 'CONTEXT_BUILT': return event.step_index === 1 || Boolean(event.details.uncovered_turns || event.details.summary_skipped)
      case 'TOOL_STARTED':
      case 'LLM_REQUEST': return run.status === 'running' && i === events.length-1
      case 'RUN_STARTED':
      case 'RUN_COMPLETED':
      case 'RUN_FAILED': return false
      default: return true
    }
  })
}

function describe(event: Event) {
  const {event_type:type, details:d, tool_name:tool} = event
  switch(type) {
    case 'CONTEXT_BUILT': {
      const recent = `${d.recent_turns} 轮历史原文 · ${d.tool_count} 个可用工具`
      const parts: string[] = []
      if (d.has_summary) parts.push('已载入摘要')
      if (d.memory_fields) parts.push(`${d.memory_fields} 项关键记录`)
      if (d.summary_skipped) parts.push('预算不足，未载入旧摘要')
      if (d.uncovered_turns) parts.push(`${d.uncovered_turns} 轮未被摘要或原文覆盖`)
      const info = <>{recent}{parts.length > 0 && <><br/>{parts.join(' · ')}</>}</>
      return ['构建上下文', info, Layers, d.summary_skipped || d.uncovered_turns ? 'orange' : 'slate'] as const
    }
    case 'CONTEXT_COMPRESSED': {
      if (event.status === 'failed') {
        const reason = d.error === 'call_limit' ? '达到摘要调用上限' : d.error === 'timeout' ? '摘要超时' : '摘要未完成'
        const saved = d.covered_turns ? `已保存 ${d.covered_turns} 轮` : '保留原有进度'
        return ['压缩上下文', `${reason} · ${saved}`, MessagesSquare,'orange'] as const
      }
      const saved = `已将 ${d.covered_turns} 轮对话写入摘要`
      const parts: string[] = []
      if (d.method === 'local') parts.push('本地归并，未调用摘要模型')
      if (d.folded_lines) parts.push(`合并 ${d.folded_lines} 行重复或连续编号记录`)
      if (d.fragments) parts.push(`长消息分为 ${d.fragments} 块`)
      if (Number(d.requests) > 0) parts.push(`调用模型 ${d.requests} 次`)
      return ['压缩上下文', <>{saved}{parts.length > 0 && <><br/>{parts.join(' · ')}</>}</>, MessagesSquare,'blue'] as const
    }
    case 'LLM_REQUEST': return ['等待模型响应', '请求已发送',LoaderCircle,'purple'] as const
    case 'LLM_RESPONSE': {
      if (d.error) return ['模型调用失败', String(d.error), CircleAlert,'red'] as const
      if (tool) return ['模型决策', '调用 ' + (toolTitles[tool] || tool), Sparkles, 'purple'] as const
      return ['生成回答', '返回最终答案', Sparkles, 'purple'] as const
    }
    case 'RETRY': return ['重试模型请求',`第 ${d.attempt} 次 · ${d.reason}`, RefreshCw, 'orange'] as const
    default: {
      const name = tool || ''
      const result = d.result as {data?:Record<string,unknown>;error_message?:string}|undefined
      const data = result?.data
      let text = type === 'TOOL_STARTED' ? '正在调用…' : result?.error_message || (event.status === 'failed' ? '工具调用失败' : '工具调用成功')
      if (data) {
        if (name === 'weather') text = `${data.city} · ${data.condition} · ${data.temp_min_c}–${data.temp_max_c}°C`
        if (name === 'calculator') text = '计算结果为 ' + data.result
        if (name === 'todo_add' || name === 'todo_complete') text = String(data.title)
        if (name === 'todo_list' && Array.isArray(data.todos)) text = `已返回 ${data.todos.length} 条待办`
        if (name === 'search' && Array.isArray(data.results)) text = `找到 ${data.results.length} 条相关资料`
      }
      return [toolTitles[name] || name || type, text, null,''] as const
    }
  }
}

function Step({event}: {event:Event}) {
  const [open, toggle] = useState(false)
  const [title,subtitle,Icon,color] = describe(event)
  const tool = event.tool_name || ''
  const isTool = event.event_type.startsWith('TOOL_')
  const d = event.details
  return <li className={event.status}>
    <button aria-expanded={open} aria-label={isTool ? tool : title} onClick={()=>toggle(!open)}>
      {Icon ? <span className={'stamp '+color}><Icon size={17}/></span> : <ToolIcon name={tool}/>}
      <span className="step-body">
        <span className="step-title"><strong>{title}</strong>
          <small>{elapsed(event.duration_ms)}</small><ChevronDown size={14}/></span>
        <span className="step-note">{tool && !isTool ? <>选择工具 <code>{tool}</code></> : subtitle}</span>
      </span>
    </button>
    {open && <div className="details">
      {isTool ? <>
        <b>调用参数</b><pre>{JSON.stringify(d.arguments, null, 2)}</pre>
        {d.result !== undefined && <><b>执行结果</b><pre>{JSON.stringify(d.result, null, 2)}</pre></>}
      </> : <>
        {typeof d.summary === 'string' && <p>{d.summary}</p>}
        <pre>{JSON.stringify(d,null,2)}</pre>
      </>}
    </div>}
  </li>
}

export default function Trace({sid,runId,request,close,demo}:{
  sid:string; runId?:string; request?:string; close:()=>void; demo:boolean
}) {
  const {record,error,retry} = useTrace(sid,runId,request)
  const [raw, setRaw] = useState(false)
  const status = record?.run.status || (request && 'running')
  const current = record?.run
  const json = raw && record ? JSON.stringify(record,null,2) : ''
  return <aside className="trace" aria-label="执行轨迹">
    <header><Activity size={20}/><h2>执行轨迹</h2>
      {status && <span className={'state '+status}>
        {status==='running'?'执行中':status==='completed'?'已完成':'未完成'}</span>}
      <IconButton label="收起执行轨迹" onClick={close}><X size={18}/></IconButton></header>
    {error ? <div className="notice">{error}<button onClick={retry}>重试</button></div> :
      record && current ? <>
        <div className="metrics">
          <div><span><Clock3/>总耗时</span><strong>{elapsed(current.duration_ms)}</strong></div>
          <div title="主流程的决策次数，摘要调用单独列在压缩步骤中"><span><Waypoints/>模型轮次</span><strong>{current.step_count}</strong></div>
          <div title={`输入 ${current.input_tokens} · 输出 ${current.output_tokens}${demo?'（估算）':''}`}>
            <span><Coins/>{demo ? '预估 Token':'Token'}</span><strong>{number(current.input_tokens+current.output_tokens)}</strong>
          </div>
        </div>
        <div className="steps">
          <ol>{visibleEvents(record).map(e=><Step key={e.id} event={e}/>)}</ol>
          {current.error_message && <p className="error">{current.error_message}</p>}
          {!record.events.length && <p>此轮没有记录详细步骤。</p>}
        </div>
        <footer><button onClick={()=>setRaw(true)}><Braces size={17}/>原始日志</button>
          <span>{record.events.length} 条事件</span></footer>
        {raw && <Dialog title="原始日志" close={()=>setRaw(false)}>
          <div className="json"><CopyButton text={json}/><pre>{json}</pre></div>
        </Dialog>}
      </> :
      <div className="trace-empty">{(runId || request) ? <><LoaderCircle className="spin"/>正在获取执行记录…</> :
        <><Activity size={30}/>发送消息后，在这里查看执行过程</>}</div>}
  </aside>
}
