'use strict';
const $=s=>document.querySelector(s);
const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n};
const icon=name=>{const ns="http://www.w3.org/2000/svg",s=document.createElementNS(ns,'svg'),u=document.createElementNS(ns,'use');u.setAttribute('href','#'+name);s.append(u);s.setAttribute('aria-hidden','true');return s};
const button=(text,action,cls)=>{const b=el('button',text,cls);b.onclick=action;return b};
const historyItems=[],field=$('#question'),output=$('#answer');
let current=null,busy=false,ready=false,selected='';
async function api(url,data){
 const r=await fetch(url,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{});
 if(!r.ok)throw Error(String(r.status));return r.json()
}
function show(id){
 for(const s of document.querySelectorAll('main>section'))s.hidden=s.id!==id;
 $('nav').hidden=id==='gate'; window.scrollTo(0,0);
}
function input(){
 field.style.height='auto';field.style.height=Math.min(240,field.scrollHeight)+'px';
 $('#submit').disabled=!ready||busy||!field.value.trim();
}
// A login never provisions compute. Only the explicit start button does.
let machine={phase:'checking'},syncId=0,poll,changed=0;
function paint(){
 const phase=machine.phase,waiting=phase==='loading',online=phase==='ready';
 const delta=Math.floor((Date.now()-changed)/1000);
 const left=Math.max(0,(machine.remaining||0)-delta);
 ready=online&&(left>0||busy);
 const labels={
  off:'Guidelines only',checking:'Connecting…',failed:'Unable to start',
  finishing:'Finishing search',unavailable:'Disconnected',
  loading:'Starting…',
  ready:busy?'Research in progress':left?'Ready':'Session ended'
 };
 $('#phase').textContent=labels[phase];
 $('#model').dataset.phase=phase;
 $('#submit').hidden=!online;
 $('#submit').disabled=!ready||busy||!field.value.trim();
 $('#activate').hidden=online||waiting;
 $('#activate').disabled=['checking','finishing'].includes(phase)||busy;
 $('#activate').textContent=phase==='failed'?'Retry':phase==='unavailable'?'Reconnect':'Start agent';
 $('#startup').hidden=!waiting;
 for(const b of document.querySelectorAll('.end'))b.hidden=busy||!(online||waiting);
 $('#session').hidden=busy||!(online||waiting);
 $('#session span').textContent='CardioCite · '+labels[phase];
 const notice=busy?'Research in progress. You can follow it in History.':
  waiting?'Loading guidelines. You can start typing.':
  online?'Do not enter patient data.':
  phase==='unavailable'?'Connection lost. Your question is still here.':
  phase==='failed'?'Search could not start. Please try again.':
  phase==='finishing'?'Finishing your previous request.':
  'Do not enter patient data.';
 if($('#notice').textContent!==notice)$('#notice').textContent=notice;
}
function setMachine(state){
 machine=state;changed=Date.now();paint();clearTimeout(poll);
 if(['loading','ready','finishing'].includes(state.phase))
  poll=setTimeout(()=>sync(),state.phase==='ready'?5000:2000);
}
async function sync(action){
 const id=++syncId;
 clearTimeout(poll);
 if(action)setMachine({phase:'checking'});
 try{
  const state=await api('/agent',action?{action}:undefined);
  if(id===syncId)setMachine(state);
 }catch(e){
  if(id!==syncId)return;
  setMachine({phase:'unavailable'});
  if(e.message==='401'){show('gate');$('#issue').textContent='Please sign in again.'}
 }
}
setInterval(()=>{
 if(machine.phase==='loading'||machine.phase==='ready'){
  if(machine.phase==='ready'&&!busy&&Date.now()-changed>=machine.remaining*1000){
   setMachine({phase:'checking'});sync();
  }else paint();
 }
},1000);
$('#activate').onclick=()=>machine.phase==='unavailable'?sync():sync('start');
document.querySelectorAll('.end').forEach(b=>b.onclick=()=>sync('stop'));
document.addEventListener('visibilitychange',()=>{
 if(!document.hidden&&$('#gate').hidden&&machine.phase!=='checking')sync();
});
function home(q=''){
 current=null;show('home');field.value=q;input();paint();
 if(q)field.focus();
}
async function init(){
 try{
  const code=location.hash.slice(1);
  if(code){history.replaceState(null,'',location.pathname);await api('/login',{code})}
  const s=await api('/health');
  if(s.demo){
   $('#home .eyebrow').lastChild.textContent='Demo · Cardiology';
   $('#home>p').textContent='This demo searches a short excerpt from Kramer et al. (2020).';
   $('#gate p').textContent='This demo uses one short excerpt.';
  }
  $('.privacy').textContent='Do not enter patient data.';
  if(s.demo)field.placeholder='Are congenital heart disease protocols covered in the same document?';
  if(s.demo){document.querySelectorAll('#starters button').forEach((b,i)=>{b.hidden=i>0;if(!i)b.firstChild.textContent=field.placeholder})}
  if(code&&s.authenticated)await api('/agent',{action:'start'});
  if(s.authenticated){home(field.value);await sync()}else show('gate');
 }catch{show('gate');$('#issue').textContent='CardioCite is currently unavailable.'}
}
$('#signin').onsubmit=async e=>{
 e.preventDefault();const submit=$('#signin button');submit.disabled=true;
 try{await api('/login',{code:$('#pass').value.trim()});$('#pass').value='';await init()}
 catch{$('#issue').textContent='Check your access code and try again.'}
 finally{submit.disabled=false}
};
$('#new').onclick=()=>home();
$('#recent').onclick=()=>{
 const panel=$('#items');panel.replaceChildren();
 if(!historyItems.length)panel.append(el('p','Your questions will appear here.'));
 historyItems.forEach(item=>panel.append(button(item.q,()=>{$('#history').close();display(item)})));
 $('#history').showModal()
};
document.querySelectorAll('.x').forEach(b=>b.onclick=()=>b.closest('dialog').close());
document.querySelectorAll('#starters button').forEach(b=>b.onclick=()=>home(b.textContent));
field.oninput=input;
field.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&matchMedia('(pointer:fine)').matches){e.preventDefault();if(!$('#submit').disabled)$('#composer').requestSubmit()}};
const phases={starting:'Preparing text search',search:'Searching guidelines',reading:'Checking sources'};
const errors={409:'Session ended. Start the agent again.',format:'The answer was incomplete. Please try again.',citation:'The answer was withheld because a citation could not be verified.',service:'The search could not finish. Please try again later.',429:'CardioCite is busy. Please try again in a moment.',401:'Please sign in again.'};
$('#composer').onsubmit=async e=>{
 e.preventDefault();const q=field.value.trim();if(!q||busy||!ready)return;
 busy=true;paint();$('#recent').classList.add('busy');input();const item={q,started:performance.now(),r:{status:'starting'}};historyItems.unshift(item);display(item);
 try{
  item.key=(await api('/ask',{question:q})).id;
  for(;;){
   const r=await api('/result/'+item.key+'?after='+encodeURIComponent(item.r.status+'-'+(item.r.activity?.length||0)));
   if(item.r.status!==r.status||item.r.activity?.length!==r.activity?.length){item.r=r;if(item===current)render(item)}
   if(!Object.hasOwn(phases,r.status))break;

  }
 }catch(err){
  item.r={status:'error',reason:err.message};if(item===current)render(item);
  if(err.message==='401')await init();else if(err.message==='409')home(q)
 }finally{busy=false;$('#recent').classList.remove('busy');input();await sync()}
};
function display(item){current=item;show('detail');$('#asked').textContent=item.q;render(item)}
function meta(p){return [p.issuer,p.year,p.printed? 'p. '+p.printed:null,'PDF page '+p.sheet].filter(Boolean).join(' · ')}
function activity(r,live){
 const rows=r.activity||[];
 if(!rows.length)return;
 const list=el('ol',null,'steps');
 for(const a of rows){
  const skill=a.name==='writing-for-experts'?'clinicians':'patients';
  const label=a.tool==='skill'?'Loaded writing skill for '+skill:
   a.tool==='search_corpus'?'Searched guidelines · '+a.hits+(a.hits===1?' match':' matches'):
   a.image?'Opened page image':'Opened page text';
  list.append(el('li',label))
 }
 if(live){output.append(list);return}
 const details=el('details',null,'research');
 const skills=rows.filter(a=>a.tool==='skill');
 const suffix=skills.length===1?' · '+(skills[0].name==='writing-for-experts'?'Clinician writing skill':'Patient writing skill'):'';
 details.append(el('summary','Research steps'+suffix),list);output.append(details)
}
function render(item){
 const r=item.r;output.replaceChildren();
 if(phases[r.status]){
  activity(r,true);
  output.append(el('div',phases[r.status]+' …','loading'));
  return
 }
 if(r.status!=='answered'){
  activity(r,false);
  output.append(el('p',r.status==='insufficient'?'The available guidelines do not provide enough evidence to answer this question.':errors[r.reason]||errors.service),button('Edit question',()=>home(item.q),'utility'));return
 }
 const ids=Object.keys(r.sources);
 const head=el('div',null,'bar');head.append(el('h2','CardioCite'));
 const copy=button('Copy',async()=>{
  const text=r.claims.map(c=>c.text+' '+c.pages.map(pid=>'['+(ids.indexOf(pid)+1)+']').join(' ')).join('\n\n');
  try{await navigator.clipboard.writeText(text+'\n\n'+ids.map((pid,i)=>'['+(i+1)+'] '+r.sources[pid].title+' · '+meta(r.sources[pid])).join('\n'));copy.textContent='Copied'}catch{copy.textContent='Copy unavailable'}
 },'utility');copy.prepend(icon('copy'));head.append(copy);output.append(head,el('small','Select a statement to check its source.'));
 for(const c of r.claims){
  const first=c.pages.find(pid=>c.passages?.[pid])||c.pages[0];
  const p=el('p',null,'claim');
  const sentence=button(c.text,()=>{if(!window.getSelection()?.toString())view(item,first,c)},'sentence');
  sentence.title='View guideline evidence';
  sentence.setAttribute('aria-haspopup','dialog');p.append(sentence);
  for(const pid of new Set(c.pages)){
   const n=ids.indexOf(pid)+1,ref=button(n,()=>view(item,pid,c),'ref');
   ref.title=r.sources[pid].title+' · '+meta(r.sources[pid]);ref.setAttribute('aria-label','Open source '+n);p.append(ref)
  }
  output.append(p)
 }
 activity(r,false);
 const sources=el('div',null,'sources');sources.append(el('h2','Sources'));
 ids.forEach((pid,i)=>{
  const page=r.sources[pid],b=button(null,()=>view(item,pid,r.claims.find(c=>c.passages?.[pid])||r.claims.find(c=>c.pages.includes(pid))),'source'),title=el('span',page.title);
  title.append(el('small',meta(page)));b.append(el('span',i+1),title,icon('arrow'));sources.append(b)
 });
 output.append(sources)
}
// Only the quoted substring returned by the server can become a highlight.
// Keep the surrounding page intact so qualifiers remain visible.
let version=0,activePassage=null;
function jump(){
 const hit=$('#transcript mark');
 if(hit)hit.scrollIntoView({block:'center',inline:'nearest'});
}
function mode(text){
 $('#image').hidden=text;$('#transcript').hidden=!text;$('#zoom').hidden=text;
 $('#scan').setAttribute('aria-pressed',String(!text));$('#ocr').setAttribute('aria-pressed',String(text));
 $('#jump').hidden=!text||!$('#transcript mark');
 $('#paper').scrollTo(0,0);
 $('#sourceHint').textContent=!activePassage?'No unique match found. Check the original page.':
 text?'The highlight is from OCR text. Check figures and tables on the original page.':'Original guideline page. Switch to page text to see the highlight.';
 if(text)requestAnimationFrame(jump);
}
async function transcript(){
 const token=version,area=$('#transcript');
 if(area.dataset.ready==='yes'){mode(true);return}
 area.textContent='Loading page text…';mode(true);
 try{
  const {text}=await api(selected+'?mode=text');
  if(token!==version)return;
  const quote=activePassage?.quote,at=quote?text.indexOf(quote):-1;
  if(at>=0){
   area.replaceChildren(text.slice(0,at),el('mark',quote),text.slice(at+quote.length));
  }else{
   activePassage=null;$('#context').hidden=true;area.textContent=text;
  }
  area.dataset.ready='yes';
  if(!area.hidden)mode(true);
 }catch{
  if(token!==version)return;
  area.textContent='Page text unavailable.';
  $('#sourceHint').textContent='Open the original page or try again.';
 }
}
function view(item,pid,c){
 const viewer=$('#viewer'),page=item.r.sources[pid],ids=Object.keys(item.r.sources);
 version++;selected='/result/'+item.key+'/'+encodeURIComponent(pid);
 activePassage=c?.passages?.[pid]||null;
 $('#tabs').replaceChildren();
 for(const key of c?.pages||[pid]){
  const n=ids.indexOf(key)+1,tab=button( 'Source '+n,()=>view(item,key,c));
  tab.setAttribute('aria-pressed',String(key===pid));
  tab.title=item.r.sources[key].title+' · '+meta(item.r.sources[key]);
  $('#tabs').append(tab);
 }
 $('#claimPanel').hidden=!c;$('#claimText').textContent=c?.text||'';
 $('#why').textContent=activePassage?.why||'';$('#context').hidden=!activePassage?.why;
 $('#pageTitle').textContent=page.title;$('#pageMeta').textContent=meta(page);
 $('#section').textContent=Array.isArray(page.section)?page.section.filter(Boolean).join(' › '):'';
 $('#found').hidden=typeof page.initial!=='boolean';
 $('#found').textContent=page.initial?'Found in the initial search':'Opened during follow-up research';
 $('#image').className='';$('#image').src=selected;$('#zoom').textContent='Zoom in';
 $('#transcript').dataset.ready='no';$('#transcript').replaceChildren();
 if(!viewer.open)viewer.showModal();
 const chosen=$('#tabs [aria-pressed=true]');
 chosen.focus({preventScroll:true});chosen.scrollIntoView({block:'nearest',inline:'nearest'});
 $('#reading').scrollTop=0;
 if(activePassage)transcript();else mode(false);
}
$('#viewer').onclose=()=>{version++;selected='';activePassage=null};
$('#image').onerror=()=>{if(!$('#image').hidden)$('#sourceHint').textContent='Original page unavailable.'};
$('#zoom').onclick=()=>{$('#zoom').textContent=$('#image').classList.toggle('big')?'Fit to page':'Zoom in'};
$('#scan').onclick=()=>mode(false);
$('#ocr').onclick=transcript;
$('#jump').onclick=jump;
init();
