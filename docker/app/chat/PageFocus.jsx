import React, { useEffect, useState } from "react";
import { ZoomIn, ZoomOut, ArrowUpRight } from "lucide-react";
import { api, view } from "./viewer";

// Wrap the actual pixels of a single wide source line at blank word gaps.
// Never retype the source, split a glyph, or reflow multi-column material.
function Magnifier({image, box}) {
  const ref = React.useRef(null);
  React.useLayoutEffect(() => {
    const canvas = ref.current;
    if (!image?.naturalWidth || !canvas || !window.CanvasRenderingContext2D) return;
    const w=image.naturalWidth,h=image.naturalHeight;
    const x=Math.max(0,Math.floor(box[0]*w)-3),y=Math.max(0,Math.floor(box[1]*h)-2);
    const width=Math.min(w-x,Math.ceil(box[2]*w)+6),height=Math.min(h-y,Math.ceil(box[3]*h)+4);
    if(width<height*14 || height<7) return;
    const ctx=canvas.getContext("2d");
    if (!ctx) return;
    canvas.width=width;canvas.height=height;
    ctx.drawImage(image,x,y,width,height,0,0,width,height);
    const pixels=ctx.getImageData(0,0,width,height).data;
    const gaps=[];
    let blank=0;
    for(let i=0;i<width;i++){
      let empty=true;
      for(let j=0;j<height;j++){
        const k=4*(j*width+i);
        if(Math.min(pixels[k],pixels[k+1],pixels[k+2])<180){empty=false;break}
      }
      if(empty) blank++;
      else {
        if(blank>=3) gaps.push(i-Math.ceil(blank/2));
        blank=0;
      }
    }
    const cuts=[0], lines=Math.min(5,Math.ceil(width/(height*13)));
    for(let i=1;i<lines;i++){
      const target=width*i/lines;
      const best=gaps.filter(v=>Math.abs(v-target)<width/lines*.3)
        .sort((a,b)=>Math.abs(a-target)-Math.abs(b-target))[0];
      if(!best) return;
      cuts.push(best);
    }
    cuts.push(width);
    const step=height+6;
    canvas.width=Math.max(...cuts.slice(1).map((v,i)=>v-cuts[i]));
    canvas.height=lines*step-6;
    const out=ctx.createImageData(canvas.width,canvas.height);
    for(let i=0;i<lines;i++) for(let j=0;j<height;j++) for(let k=cuts[i];k<cuts[i+1];k++){
      const src=(j*width+k)*4,dst=((i*step+j)*canvas.width+k-cuts[i])*4;
      out.data[dst]=pixels[src];out.data[dst+1]=pixels[src+1];out.data[dst+2]=pixels[src+2];
      out.data[dst+3]=255;
    }
    ctx.putImageData(out,0,0);
    canvas.hidden=false;
  },[image,box]);
  return <canvas ref={ref} className="sourceLens" hidden aria-hidden="true"/>;
}

function EvidenceLink({surface}) {
  const [line,setLine] = useState(null);
  React.useLayoutEffect(()=>{
    const panel=surface.current?.closest(".pagePanel");
    const lens=panel?.querySelector(".multiLens,.sourceLens");
    const mark=panel?.querySelector(".pageOverlay rect");
    if (!lens || !mark) return;
    function measure(){
      const base=panel.getBoundingClientRect(), a=lens.getBoundingClientRect(), b=mark.getBoundingClientRect();
      if (!a.width || !b.width) return setLine(null);
      const ratio=panel.offsetWidth/base.width;
      const x=(a.left-base.left)*ratio+22, y=(a.bottom-base.top)*ratio-1;
      const end=Math.max(9,(b.left-base.left)*ratio-2), bottom=(b.top-base.top+b.height/2)*ratio;
      const bend=Math.min(11,(bottom-y)/3);
      if (bend<=0) return setLine(null);
      setLine({path:`M${x} ${y} C${x} ${y+bend*1.6} 5 ${y} 5 ${y+bend*1.6} L5 ${bottom-bend} Q5 ${bottom} ${end} ${bottom}`,end,bottom});
    }
    const observer=new ResizeObserver(measure);
    [panel,lens,surface.current,mark].forEach(el=>observer.observe(el));
    measure();
    return ()=>observer.disconnect();
  },[surface]);
  return line && <svg className="evidenceLink" aria-hidden="true">
    <path d={line.path} stroke="#fff" fill="none" strokeWidth="4"/>
    <path d={line.path} stroke="#b37a07" fill="none" strokeWidth="1.5"/>
    <circle cx={line.end} cy={line.bottom} r="3.3" fill="#efb621" stroke="#fff"/>
  </svg>;
}

function frame(rects, width, height) {
  if (!rects.length) return [0,0,width,height];
  const x = Math.min(...rects.map(r => r[0]));
  const y = Math.min(...rects.map(r => r[1]));
  const right = Math.max(...rects.map(r => r[0]+r[2]));
  const bottom = Math.max(...rects.map(r => r[1]+r[3]));
  const w = Math.min(1,Math.max(.38,right-x+.08));
  const h = Math.min(1,Math.max(.32,bottom-y+.09));
  return [Math.max(0,Math.min(1-w,(x+right-w)/2))*width,
    Math.max(0,Math.min(1-h,(y+bottom-h)/2))*height,w*width,h*height];
}

export function PageFocus({board,pid,claim}) {
  const [data,setData] = useState(null);
  const [choice,choose] = useState("page");
  const [zoom,setZoom] = useState(false);
  const original = React.useRef(null);
  const surface = React.useRef(null);
  const [size,resize] = useState(null);
  const url = "/result/"+encodeURIComponent(board.key)+"/"+encodeURIComponent(pid);
  const index = board.r.claims.indexOf(claim);
  useEffect(()=>{
    let live=true;
    setData(null); choose("page"); setZoom(false);
    api(url+"?mode=focus&claim="+index).then(result=>{
      if(!live || !Array.isArray(result?.regions) || !Array.isArray(result?.marks)) return;
      setData(result);
      const region = result.selected == null ? null : result.regions[result.selected];
      // A table caption often accompanies a precise quote. Prefer its actual
      // lines unless the speaker explicitly asks for a column or figure.
      if(result.marks.length && !result.column && region?.kind !== "figure") choose("text");
      else if(region) choose(result.selected+":"+(result.column||0));
    }).catch(()=>{});
    return ()=>{live=false};
  },[url,index]);
  const [region,col] = choice.split(":").map(Number);
  const selected = data?.regions[region];
  const boxes = selected ? [col ? selected.columns[col-1] : selected.box]
    : choice==="text" ? data.marks : [];
  const [width,height] = size || [1,1];
  const viewport = frame(boxes,width,height);
  // Wide passages keep their side columns in view. Tall columns scroll vertically.
  if (boxes.length && viewport[2] > width*.64 && !zoom) {
    viewport[0] = 0;
    viewport[2] = width;
  }
  if (choice==="text" && !zoom && boxes.length>1 && boxes.every(b=>b[0]>=.5)) {
    viewport[0]=width*.5;
    viewport[2]=width*.5;
  }
  const reading = zoom || (col > 0 && viewport[3] > viewport[2]*1.8);
  React.useLayoutEffect(() => {
    const el = surface.current;
    if (!el) return;
    el.scrollTop = 0;
    el.scrollLeft = zoom ? Math.max(0,(el.scrollWidth-el.clientWidth)/2) : 0;
  }, [choice,zoom,size]);
  const controls = data && (data.marks.length>0 || data.regions.length>0);
  const page = board.r.sources[pid];
  return <section className="pagePanel" aria-label={page.title + ", PDF " + page.sheet}>
    <div className="pageTools">
    <button className="originalLink" onClick={()=>view(board,pid,claim,true)}
      title={page.title} aria-label={"Open original page " + page.sheet + ", " + page.title}>
      <span>Original page</span>
      <strong>PDF {page.sheet}</strong><ArrowUpRight size={16}/>
    </button>
    <button className="detailZoom" aria-label={zoom?"Fit detail":"Zoom detail"}
      aria-pressed={zoom} onClick={()=>setZoom(!zoom)}>
      {zoom ? <ZoomOut/> : <ZoomIn/>}
    </button>
    </div>
    {size && choice==="text" && boxes.length>1 && boxes.length<=5 && !zoom && (
      <svg className="multiLens" aria-hidden="true" viewBox={[Math.min(...boxes.map(b=>b[0]))*width-4, Math.min(...boxes.map(b=>b[1]))*height-5, (Math.max(...boxes.map(b=>b[0]+b[2]))-Math.min(...boxes.map(b=>b[0])))*width+8,(Math.max(...boxes.map(b=>b[1]+b[3]))-Math.min(...boxes.map(b=>b[1])))*height+10].join(" ")}>
        <image href={url} width={width} height={height}/>
      </svg>
    )}
    {size && !selected && boxes.length===1 && !zoom && (
      <Magnifier image={original.current} box={boxes[0]}/>
    )}
    <div ref={surface} className={"pageSurface"+(reading?" reading":"")+(zoom?" enlarged":"")}
      tabIndex={reading?0:-1}>
    <button className="sourceHead callPage" aria-label={"Open original page "+board.r.sources[pid].sheet}
      onClick={()=>view(board,pid,claim,true)}>
      <img ref={original} src={url} alt={"PDF "+board.r.sources[pid].sheet} hidden={!!size && (!!boxes.length || zoom)}
        onLoad={e=>resize([e.target.naturalWidth,e.target.naturalHeight])}/>
      {size && (boxes.length>0 || zoom) && <svg className="pageOverlay" viewBox={viewport.join(" ")} aria-hidden="true">
        <image href={url} width={width} height={height}/>
        {boxes.map(([x,y,w,h],i)=><rect key={i} x={x*width} y={y*height}
          width={w*width} height={h*height} fill="#ffda16" fillOpacity={selected?.kind==="figure" ? 0 : selected ? .18 : .60}
          stroke="#eba600" strokeWidth={selected?2:1} vectorEffect="non-scaling-stroke"/>)}
      </svg>}
    </button>
    </div>
    {size && choice==="text" && !zoom && <EvidenceLink surface={surface}/>}
    {controls && <div className="focusChoices">
      <select aria-label="Page detail" value={choice} onChange={e=>{setZoom(false);choose(e.target.value)}}>
        <option value="page">Full page</option>
        {!!data.marks.length && <option value="text">Highlight</option>}
        {data.regions.map((r,i)=><optgroup key={i} label={r.label}>
          <option value={i+":0"}>{r.label}</option>
          {r.columns.map((_,j)=><option key={j} value={i+":"+(j+1)}>{r.label} · Column {j+1}</option>)}
        </optgroup>)}
      </select>
      {selected?.columns.length>0 && <div className="focusColumns">
        {selected.columns.map((_,i)=><button key={i} aria-label={"Column "+(i+1)}
          aria-pressed={col===i+1} onClick={()=>choose(region+":"+(i+1))}>{i+1}</button>)}
      </div>}
    </div>}
  </section>;
}
