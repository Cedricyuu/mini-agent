import { useEffect, useRef, useState, type ReactNode, type ComponentProps } from 'react'
import { Calculator, Check, CircleCheckBig, ClipboardCheck, CloudRain, Copy, ListChecks, ListPlus, Search, X, type LucideIcon } from 'lucide-react'
import { examples } from './api'

export const tools: Record<string, [LucideIcon, string, string]> = {
  weather: [CloudRain, 'blue', examples.rain],
  calculator: [Calculator, 'orange', examples.calc],
  search: [Search, 'blue', examples.report],
  todo_add: [ListPlus, 'green', examples.umbrella],
  todo_complete: [CircleCheckBig, 'green', examples.complete],
  todo_list: [ListChecks, 'green', examples.todos],
}
export function ToolIcon({ name }: {name: string}) {
  const [Icon, color] = tools[name] || [ClipboardCheck, 'purple']
  return <span className={'stamp ' + color}><Icon size={18}/></span>
}

export function IconButton({label, children, ...props}: ComponentProps<'button'> & {label: string}) {
  return <button type="button" className="icon" title={label} aria-label={label} {...props}>{children}</button>
}

export function CopyButton({text}: {text: string}) {
  const [state, update] = useState('')
  async function copy() {
    try { await navigator.clipboard.writeText(text); update('已复制') }
    catch { update('复制失败，请手动选择文本') }
    window.setTimeout(() => update(''), 1800)
  }
  return <span className="copy"><IconButton label={state || '复制'} onClick={copy}>
    {state === '已复制' ? <Check/> : <Copy/>}
  </IconButton>{state && <span role="status">{state}</span>}</span>
}

export function Dialog({title, children, close}: {title:string;children:ReactNode;close:()=>void}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => { ref.current?.showModal() }, [])
  return <dialog aria-label={title} ref={ref} onCancel={close} onClick={event=>{
    if (event.target === ref.current) close()
  }}>
    <section><header><h2>{title}</h2><IconButton label="关闭" onClick={close}><X/></IconButton></header>
      {children}
    </section>
  </dialog>
}
