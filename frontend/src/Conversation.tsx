import { useLayoutEffect, useRef } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Activity, ArrowUp, ArrowUpRight, Boxes, Calculator, CalendarDays, Check, CircleCheckBig, Cloud, CloudRain, CornerDownLeft, ListChecks, MapPin, MessageSquare, RotateCcw, Search } from 'lucide-react'
import { examples, time, type Config, type Message, type Pending } from './api'
import { CopyButton, ToolIcon } from './common'
import avatar from './avatar.svg'
import rain from './rain.svg'

type Turn = {user:Message; answer?:Message; results:Message[]}

export function turns(messages: Message[]) {
  const groups = new Map<string,Turn>()
  for (const m of messages) {
    if (m.role==='user') groups.set(m.run_id,{user:m,results:[]})
    const group = groups.get(m.run_id)
    if (!group) continue
    if (m.role==='tool') group.results.push(m)
    if (m.role==='assistant' && !m.tool_name) group.answer = m
  }
  return Array.from(groups.values())
}

function day(iso:string, week=false) {
  const date = new Date(iso+'T12:00:00')
  if (!Number.isFinite(date.getTime())) return iso
  const label = date.toLocaleDateString('zh-CN',{month:'long',day:'numeric'})
  return week ? label+'  '+date.toLocaleDateString('zh-CN',{weekday:'short'}) : label
}

function ResultCard({message}: {message:Message}) {
  const tool = message.tool_name
  if (tool!=='weather' && tool!=='todo_add' && tool!=='todo_complete') return null
  let output
  try { output = JSON.parse(message.content) } catch { return null }
  if (!output?.success || !output.data || output.truncated) return null
  const data = output.data
  if (tool==='weather') {
    return <section className={'weather '+(data.city==='上海'?'shanghai':'')} aria-label="天气预报">
      <div className="place"><MapPin size={16}/><b>{data.city}</b><span>{day(data.date,true)}</span></div>
      <div className="temperature">{data.has_rain ? <img src={rain} alt=""/> : <Cloud size={38}/>}
        <strong>{data.temp_min_c}–{data.temp_max_c}<sup>°C</sup></strong></div>
      <div className="forecast"><b>{data.condition}</b><i/>降雨量 {data.rain_mm} mm</div>
      {data.mock && <span className="mock">模拟天气</span>}
    </section>
  }
  return <section className="todo">
    <span className="todo-check"><Check size={17} strokeWidth={2.6}/></span>
    <div><strong>{data.title}</strong><span>{tool==='todo_add'?'待办已添加':'待办已完成'}</span></div>
    {data.due_date && <time dateTime={data.due_date}><CalendarDays size={15}/>{day(data.due_date)}</time>}
  </section>
}

function Question({text}: {text:string}) {
  return <div className="question"><div>{text}</div><img alt="我" src={avatar}/></div>
}

function Waiting() {
  return <div className="waiting" role="status"><img alt="Mini Agent" src="/favicon.svg"/>正在处理<span><i/><i/><i/></span></div>
}

function Welcome({send}: {send:(text:string)=>void}) {
  return <div className="welcome">
    <img src="/favicon.svg" alt=""/><h1>今天想做点什么？</h1>
    <p>选择一个示例开始对话，或在下方输入消息</p>
    <div>{[['weather','天气与提醒',examples.umbrella],['calculator','快速计算',examples.calc],
      ['search','周报与待办',examples.weekly],['chat','对话记忆',examples.intro]].map(([name,title,text])=>
      <button key={name} onClick={()=>send(text)}><span>
        {name==='chat'?<span className="stamp purple"><MessageSquare size={18}/></span>:<ToolIcon name={name}/>}
        <b>{title}</b><ArrowUpRight size={16}/></span>{text}</button>)}
    </div>
  </div>
}

export function Conversation({history,pending,inspect,retry,discard,send,active}:{
  history:Turn[];pending?:Pending;inspect:(id:string)=>void;retry:()=>void;discard:()=>void;send:(text:string)=>void;active?:string
}) {
  const scroll = useRef<HTMLDivElement>(null)
  const latest = history.at(-1)
  useLayoutEffect(()=>{
    if(scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight
  }, [latest?.user.run_id,latest?.user.status,pending])
  return <div className="conversation" ref={scroll}>
    <div className="thread">
      {!history.length && !pending && <Welcome send={send}/>}
      {history.map(({user,answer,results})=>
        <div className="turn" key={user.run_id}>
          <Question text={user.content}/>
          {user.status==='running' ? <Waiting/> :
            <article className="answer">
              <img src="/favicon.svg" alt=""/>
              <div className="response">
                <div className="byline"><strong>Mini Agent</strong><time>{time((answer||user).created_at)}</time></div>
                {answer ? <div className="md">
                  <Markdown remarkPlugins={[remarkGfm]} components={{
                    img:({alt})=><span>{alt}</span>, a:({href,children})=><a href={href} target="_blank" rel="noopener noreferrer">{children}</a>,
                  }}>{answer.content}</Markdown>
                </div> : <p className="error">本轮未能完成，请查看执行轨迹了解原因。</p>}
                {results.map(result=><ResultCard key={result.seq} message={result}/>)}
                <div className="answer-actions">
                  <button aria-label="查看执行轨迹" title="查看执行轨迹" aria-pressed={active===user.run_id} onClick={()=>inspect(user.run_id)}>
                    <Activity size={15}/>{results.length ? `调用了 ${results.length} 个工具` : '执行轨迹'}</button>
                  {answer && <CopyButton text={answer.content}/>}
                </div>
              </div>
            </article>}
        </div>)}
      {pending && <div className="turn"><Question text={pending.message}/>
        {pending.error ? <div className="send-error" role="alert"><span>{pending.error}</span>
          <button onClick={retry}><RotateCcw size={14}/>重试发送</button><button onClick={discard}>撤回到输入框</button></div> : <Waiting/>}
      </div>}
    </div>
  </div>
}

function suggestions(last?:Turn) {
  if (last?.user.content===examples.intro) return [examples.recall,examples.report,examples.calc]
  const tool = last?.results.at(-1)?.tool_name
  if (tool==='calculator') return [examples.follow,examples.allowance,examples.report]
  if (tool==='todo_add') return [examples.todos,examples.complete,examples.rain]
  if (tool==='todo_list') return [examples.complete,examples.umbrella]
  return [examples.rain,examples.todos,examples.allowance]
}

function SuggestionIcon({text}:{text:string}) {
  if (text===examples.recall) return <MessageSquare/>
  if (text===examples.todos) return <ListChecks/>
  if (text===examples.complete) return <CircleCheckBig/>
  if (text===examples.rain || text===examples.umbrella) return <CloudRain/>
  if (text===examples.report) return <Search/>
  return <Calculator/>
}

export function Composer({config,draft,update,openTools,send,disabled,last}:{
  config:Config;draft:string;update:(s:string)=>void;openTools:()=>void;send:(s:string)=>void;disabled:boolean;last?:Turn
}) {
  const ref = useRef<HTMLTextAreaElement>(null)
  useLayoutEffect(()=>{
    if (ref.current) {
      ref.current.style.height = 'auto'
      ref.current.style.height = ref.current.scrollHeight+'px'
    }
  },[draft])
  function submit() {
    if (!disabled && draft.trim()) send(draft.trim())
  }
  return <div className="composer-wrap">
    {last && !disabled && !draft && <div className="suggestions">
      {suggestions(last).map(text=><button key={text} onClick={()=>send(text)}>
        <SuggestionIcon text={text}/>{text===examples.umbrella?'查天气并提醒带伞':text}</button>)}
    </div>}
    <div className="composer">
      <textarea ref={ref} rows={1} aria-label="输入消息" maxLength={64000}
        placeholder="给 Mini Agent 发送消息…" value={draft} onChange={event=>update(event.target.value)}
        onKeyDown={event=>{
          if(event.key==='Enter' && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode!==229){
            event.preventDefault()
            submit()
          }
        }}/>
      <div className="composer-bar">
        <button className="tool-btn" onClick={openTools}><Boxes size={16}/>可用工具 <span>{config.tools.length}</span></button>
        <div className="send-hint"><CornerDownLeft size={12}/> 发送，Shift + Enter 换行</div>
        <button className="send" aria-label="发送消息" title="发送消息" disabled={disabled||!draft.trim()} onClick={submit}><ArrowUp size={20} strokeWidth={2.3}/></button>
      </div>
    </div>
    <p className="footnote">{config.demo?'本地演示仅支持预设示例，天气为模拟数据':'AI 生成内容仅供参考，请核实重要信息'}</p>
  </div>
}
