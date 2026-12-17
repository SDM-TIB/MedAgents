import React, {useLayoutEffect, useRef, useState} from "react";
import {X} from "lucide-react";
import {PageFocus} from "./PageFocus";
import "./sourcePane.css";

export const Citation = React.createContext(null);

// Keep the path in the gutter, outside the question, answer and page text.
function Connector({anchor, panel}) {
  const [path, draw] = useState(null);
  useLayoutEffect(() => {
    const pane = panel.current;
    const shell = pane.closest(".shell");
    const viewport = shell.querySelector(".chatStream");
    let frame;
    function measure() {
      const area = pane.querySelector(".pageSurface");
      const target = area?.querySelector(".pageOverlay rect");
      const start = anchor.querySelector(".citedTail")?.getBoundingClientRect();
      if (!area || !start?.width || !anchor.isConnected) return draw(null);
      const base = shell.getBoundingClientRect(), clip = viewport.getBoundingClientRect();
      const bounds = area.getBoundingClientRect();
      const mark = target?.getBoundingClientRect();
      const y = start.top + start.height/2;
      if (y < clip.top || y > clip.bottom || start.right >= bounds.left - 10) return draw(null);
      const endY = mark ? mark.top + mark.height/2 : bounds.top + bounds.height/2;
      if (endY < bounds.top || endY > bounds.bottom) return draw(null);
      const x = start.right - base.left + 5, a = y - base.top;
      const end = (mark && mark.left >= bounds.left && mark.left < bounds.right ? mark.left : bounds.left) - base.left;
      const b = endY - base.top, mid = pane.getBoundingClientRect().left - base.left;
      const d = Math.min(16, Math.abs(b-a)/2, Math.max(0,mid-x), end-mid);
      const dy = Math.sign(b-a)*d;
      draw({x,a,end,b,d:`M${x} ${a} H${mid-d} Q${mid} ${a} ${mid} ${a+dy} V${b-dy} Q${mid} ${b} ${mid+d} ${b} H${end}`});
    }
    function schedule(){cancelAnimationFrame(frame);frame=requestAnimationFrame(measure)}
    const resize = new ResizeObserver(schedule);
    [anchor,pane,shell,viewport,viewport.querySelector(".streamInner")].filter(Boolean).forEach(el=>resize.observe(el));
    const changes = new MutationObserver(schedule);
    changes.observe(pane,{childList:true,subtree:true,attributes:true,attributeFilter:["viewBox","class","hidden","x","y"]});
    shell.addEventListener("scroll",schedule,true);
    pane.addEventListener("load",schedule,true);
    window.addEventListener("resize",schedule);
    schedule();
    return ()=>{
      changes.disconnect();resize.disconnect();cancelAnimationFrame(frame);
      shell.removeEventListener("scroll",schedule,true);
      pane.removeEventListener("load",schedule,true);
      window.removeEventListener("resize",schedule);
    };
  },[anchor,panel]);
  return path && <svg className="citationWire" aria-hidden="true" fill="none">
    <path d={path.d} stroke="white" strokeWidth="4"/>
    <path d={path.d} stroke="#b48b2d" strokeWidth="1.4"/>
    <circle cx={path.x} cy={path.a} r="3" fill="#d39a1e"/>
    <circle cx={path.end} cy={path.b} r="4" fill="#efb621" stroke="white"/>
  </svg>;
}

export function SourcePane({selection, change}) {
  const {turn,claim,pid,anchor} = selection;
  const panel = useRef(null);
  const pages = [...new Set(claim.pages)];
  const page = turn.r.sources[pid];
  function close(){
    change(null);
    anchor.querySelector(".cite")?.focus({preventScroll:true});
  }
  useLayoutEffect(()=>{
    const onKey = e=>{
      if(e.key==="Escape" && !document.querySelector("dialog[open]")) close();
    };
    document.addEventListener("keydown",onKey);
    anchor.scrollIntoView({block:"nearest"});
    return ()=>document.removeEventListener("keydown",onKey);
  },[anchor]);
  return <>
    <aside className="sourcePane" ref={panel} aria-label="Guideline source">
      <header><div><small>{page.issuer || "Guideline"} {page.year}</small>
        <strong title={page.title}>{page.title}</strong></div>
        <button aria-label="Close source" onClick={close}><X/></button>
      </header>
      {pages.length>1 && <nav aria-label="Cited pages">{pages.map(p=>
        <button key={p} aria-pressed={p===pid} onClick={()=>change({...selection,pid:p})}>
          PDF {turn.r.sources[p].sheet}
        </button>)}</nav>}
      <PageFocus key={pid} board={turn} pid={pid} claim={claim}/>
    </aside>
    <Connector anchor={anchor} panel={panel}/>
  </>;
}
