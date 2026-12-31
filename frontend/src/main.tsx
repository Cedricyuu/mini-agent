import { useCallback, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Boxes, ChevronDown, CircleHelp, LoaderCircle, MessageSquare, PanelLeft, PanelRight, Plus, Search, X } from 'lucide-react'
import { agent, errorText, toolTitles, type Config, type Message, type Pending, type Session } from './api'
import { Dialog, IconButton, ToolIcon, tools } from './common'
import { Composer, Conversation, turns } from './Conversation'
import Trace from './Trace'
import avatar from './avatar.svg'
import './style.css'
import './panels.css'

const mobile = matchMedia('(max-width: 760px)')
const narrow = matchMedia('(max-width: 1100px)')
function route() {
  const segment = location.pathname.match(/^\/chat\/([^/]+)/)?.[1] || ''
  try { return decodeURIComponent(segment) } catch { return segment }
}
const path = (sid:string) => sid ? '/chat/'+encodeURIComponent(sid) : '/'

function period(when:string) {
  const now = new Date(), date = new Date(when)
  if (date.toDateString()===now.toDateString()) return '今天'
  now.setDate(now.getDate()-1)
  if (date.toDateString()===now.toDateString()) return '昨天'
  now.setDate(now.getDate()-6)
  return date>=now?'最近七天':'更早'
}

function Sidebar({sessions,active,select,create,collapse,about,search,creating}:{
  sessions: Session[];active:string;select:(id:string)=>void;create:()=>void;collapse:()=>void;about:()=>void
  search: React.RefObject<HTMLInputElement|null>;creating:boolean
}) {
  const [query, setQuery] = useState('')
  const items = sessions.filter(s=>s.title.toLowerCase().includes(query.trim().toLowerCase()))
  return <aside aria-label="会话列表" className="sidebar">
    <header><img alt="" src="/favicon.svg"/><strong>Mini Agent</strong>
      <IconButton label="收起会话列表" onClick={collapse}><PanelLeft/></IconButton>
    </header>
    <button className="new-chat" onClick={()=>{setQuery('');create()}} disabled={creating}><Plus size={18}/>新建会话</button>
    <div className="search">
      <Search size={16}/><input ref={search} aria-label="搜索会话" placeholder="搜索会话" value={query} onChange={e=>setQuery(e.target.value)}/>
      {query ? <IconButton label="清空搜索" onClick={()=>setQuery('')}><X size={14}/></IconButton> : <kbd>Ctrl K</kbd>}
    </div>
    <nav>
      {!items.length && <p>{query?'没有匹配的会话':'暂无会话'}</p>}
      {items.map((item,i)=>{
        const group = period(item.updated_at)
        return <div key={item.id}>
          {(!i || period(items[i-1].updated_at)!==group) && <h3>{group}</h3>}
          <button aria-label={item.title} title={item.title} aria-current={item.id===active?'page':undefined}
            onClick={()=>{setQuery('');select(item.id)}}>
            <MessageSquare size={16}/><span>{item.title}</span>
          </button>
        </div>
      })}
    </nav>
    <footer>
      <button onClick={about} aria-label="关于工作台"><img src={avatar} alt=""/>
        <strong>本地用户</strong><CircleHelp size={17}/></button>
    </footer>
  </aside>
}

function App() {
  const [config, setConfig] = useState<Config>()
  const [sessions,setSessions] = useState<Session[]>([])
  const [sid,setSid] = useState(route)
  const [pending,setPending] = useState<Record<string,Pending|undefined>>({})
  const [drafts,setDrafts] = useState<Record<string,string>>({})
  const [error,setError] = useState('')
  const [creating,setCreating] = useState(false)
  const [panel,setPanel] = useState(!narrow.matches)
  const [sidebar,setSidebar] = useState(!mobile.matches)
  const [dialog,setDialog] = useState<'about'|'tools'>()
  const [selected,setSelected] = useState('')
  const search = useRef<HTMLInputElement>(null)
  const channel = useRef<BroadcastChannel>(null)
  const current = sessions.find(s=>s.id===sid)
  const [log,setLog] = useState<{sid:string;messages:Message[]}>()
  const [historyError,setHistoryError] = useState('')
  const [revision,refresh] = useState(0)
  const syncId = useRef(0)
  const sync = useCallback(async ()=>{
    const id = ++syncId.current
    try {
      const list = await agent.sessions()
      if (id===syncId.current) setSessions(list)
    } catch(e) { setError(errorText(e)) }
  },[])
  function navigate(id:string) {
    if (route()!==id) history.pushState(null,'',path(id))
    setSid(id)
    setSelected('')
    setHistoryError('')
    if (mobile.matches) setSidebar(false)
    if (narrow.matches) setPanel(false)
  }
  useEffect(()=>{
    Promise.all([agent.config(),agent.sessions()]).then(([info,list])=>{
      const first = route() || list[0]?.id || ''
      if (first) history.replaceState(null,'',path(first))
      setSessions(list)
      setSid(first)
      setConfig(info)
    }).catch(e=>setError(errorText(e)))
    const back = ()=>navigate(route())
    function shortcuts(e:KeyboardEvent) {
      if (document.querySelector('dialog[open]')) return
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase()==='k'){
        e.preventDefault()
        setSidebar(true)
        if (narrow.matches) setPanel(false)
        requestAnimationFrame(()=>search.current?.focus())
      }
      if (e.key==='Escape'){
        if(mobile.matches) setSidebar(false)
        if(narrow.matches) setPanel(false)
        search.current?.blur()
      }
    }
    const adapt = ()=>{setSidebar(!mobile.matches);setPanel(!narrow.matches)}
    if ('BroadcastChannel' in window) {
      channel.current = new BroadcastChannel('mini-agent-sessions')
      channel.current.onmessage = sync
    }
    window.addEventListener('popstate',back)
    window.addEventListener('focus',sync)
    window.addEventListener('keydown',shortcuts)
    narrow.addEventListener('change',adapt)
    mobile.addEventListener('change',adapt)
    return ()=>{
      window.removeEventListener('popstate',back)
      window.removeEventListener('focus',sync)
      window.removeEventListener('keydown',shortcuts)
      narrow.removeEventListener('change',adapt)
      mobile.removeEventListener('change',adapt)
      channel.current?.close()
    }
  },[sync])

  const outgoing = Object.hasOwn(pending,sid) ? pending[sid] : undefined
  const draft = Object.hasOwn(drafts,sid) ? drafts[sid] : ''
  const messages = log?.sid===sid ? log.messages : undefined
  const historyItems = turns(messages || [])
  const last = historyItems.at(-1)
  const loading = !!sid && !messages && !historyError
  const disabled = !!outgoing || creating || loading || !!historyError

  useEffect(()=>{
    if (!sid || !config) return
    let stopped = false
    let timer = 0
    async function load() {
      try {
        const rows = await agent.history(sid)
        if (stopped) return
        setHistoryError('')
        // When revisiting an in-flight session, keep only one copy of its optimistic turn.
        if (outgoing && rows.length) {
          const saved = await agent.request(sid,outgoing.request_id).catch(()=>null)
          if (stopped) return
          if (saved) {
            setLog({sid,messages:rows.filter(m=>m.run_id!==saved.id)})
            return
          }
        }
        setLog({sid,messages:rows})
        if (rows.at(-1)?.status==='running') timer = window.setTimeout(load,900)
      } catch(e) { if(!stopped) setHistoryError(errorText(e)) }
    }
    if (!outgoing || !messages) load()
    return ()=>{stopped = true; clearTimeout(timer)}
  },[sid,config,current?.updated_at,outgoing,revision])

  async function create() {
    if (creating) return
    setCreating(true)
    try {
      const session = await agent.create()
      ++syncId.current
      setSessions(list=>[session,...list.filter(item=>item.id!==session.id)])
      setLog({sid:session.id,messages:[]})
      navigate(session.id)
      channel.current?.postMessage(session.id)
      return session.id
    } catch(e) {setError(errorText(e))}
    finally {setCreating(false)}
  }

  async function send(text:string,previous?:Pending) {
    if (!text.trim() || (disabled && !previous)) return
    const id = sid || await create()
    if (!id) return
    const request = {request_id:previous?.request_id || crypto.randomUUID(),message:text}
    if (!previous) setDrafts(all=>({...all,[sid]:''}))
    setSelected('')
    setPending(all=>({...all,[id]:request}))
    try {
      await agent.chat(id,request)
      setPending(all=>({...all,[id]:undefined}))
      channel.current?.postMessage(id)
      sync()
    } catch(e) {
      setPending(all=>({...all,[id]:{...request,error:errorText(e)}}))
    }
  }

  if(!config) return <div className="startup">{error ? <>{error}<button onClick={()=>location.reload()}>重新加载</button></> :
    <><LoaderCircle className="spin"/>正在连接 Mini Agent…</>}</div>

  const request = !selected && !outgoing?.error ? outgoing?.request_id : undefined
  const runId = selected || (request ? undefined : last?.user.run_id)
  const close = ()=>setDialog(undefined)
  return <div className="app">
    {sidebar && <><div className="shade left" onClick={()=>setSidebar(false)}/>
      <Sidebar sessions={sessions} active={sid} create={create} select={navigate} creating={creating} search={search}
        collapse={()=>setSidebar(false)} about={()=>setDialog('about')}/></>}
    <main>
      <header className="top">
        {!sidebar && <IconButton label="打开会话列表" onClick={()=>setSidebar(true)}><PanelLeft/></IconButton>}
        <h1>{current?.title || '新会话'}</h1>
        <button className="model" onClick={()=>setDialog('about')}>{config.model}<ChevronDown size={13}/></button>
        <IconButton label={panel?'隐藏轨迹面板':'打开执行轨迹'} aria-pressed={panel} onClick={()=>{setPanel(!panel);if(!panel) setSelected('')}}><PanelRight/></IconButton>
      </header>
      {error && <div className="notice" role="alert">{error}<button onClick={()=>{setError('');sync()}}>重新连接</button></div>}
      {historyError ? <div className="notice">{historyError}<button onClick={()=>refresh(n=>n+1)}>重新加载</button></div> :
        loading ? <div className="startup"><LoaderCircle className="spin"/>加载对话…</div> :
          <Conversation key={sid} history={historyItems} pending={outgoing} send={send} active={panel?runId:undefined}
            inspect={id=>{setSelected(id);setPanel(true)}}
            retry={()=>outgoing && send(outgoing.message,outgoing)}
            discard={()=>{
              setDrafts(all=>({...all,[sid]:[outgoing?.message,draft].filter(Boolean).join('\n')}))
              setPending(all=>({...all,[sid]:undefined}))
            }}/>}
      <Composer key={'draft-'+sid} config={config} draft={draft} last={last} disabled={disabled}
        update={value=>setDrafts(all=>({...all,[sid]:value}))}
        openTools={()=>setDialog('tools')} send={send}/>
    </main>
    {panel && <><div className="shade right" onClick={()=>setPanel(false)}/>
      <Trace key={runId||request||sid} sid={sid} runId={runId} request={request} demo={config.demo} close={()=>setPanel(false)}/></>}
    {dialog==='about' && <Dialog title="关于工作台" close={close}>
      <div className="info">
        <strong>Mini Agent · {config.model}</strong>
        <p>{config.demo?'当前使用本地脚本和模拟天气，仅支持预设问题。计算、知识库和待办工具会实际执行，Token 用量为估算值。':
          '模型通过后端调用。每个会话分别保留对话历史、工具结果和待办。'}</p>
        {config.demo && <p>在后端环境中设置 <code>OPENAI_API_KEY</code>，重启服务后即可自由对话。演示数据与正式会话分开保存。</p>}
        <button onClick={()=>setDialog('tools')}><Boxes size={16}/>查看可用工具和示例</button>
      </div>
    </Dialog>}
    {dialog==='tools' && <Dialog title="可用工具" close={close}>
      <div className="tool-list"><p>选择工具，将示例填入输入框</p>
        {config.tools.map(name=><button key={name} disabled={!tools[name]} onClick={()=>{
          setDrafts(all=>({...all,[sid]:tools[name][2]}));close()
        }}><ToolIcon name={name}/><strong>{toolTitles[name]||name}</strong><code>{name}</code></button>)}
      </div>
    </Dialog>}
  </div>
}

createRoot(document.getElementById('root')!).render(<App/>)
