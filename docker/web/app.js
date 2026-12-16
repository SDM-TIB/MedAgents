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
  off:'Nur Leitlinien',checking:'Verbinde …',failed:'Start fehlgeschlagen',
  finishing:'Suche läuft aus',unavailable:'Nicht verbunden',
  loading:'Startet …',
  ready:busy?'Recherche läuft':left?'Bereit':'Sitzung beendet'
 };
 $('#phase').textContent=labels[phase];
 $('#model').dataset.phase=phase;
 $('#submit').hidden=!online;
 $('#submit').disabled=!ready||busy||!field.value.trim();
 $('#activate').hidden=online||waiting;
 $('#activate').disabled=['checking','finishing'].includes(phase)||busy;
 $('#activate').textContent=phase==='failed'?'Erneut starten':phase==='unavailable'?'Neu verbinden':'Agent starten';
 $('#startup').hidden=!waiting;
 for(const b of document.querySelectorAll('.end'))b.hidden=busy||!(online||waiting);
 $('#session').hidden=busy||!(online||waiting);
 $('#session span').textContent='TB Agent · '+labels[phase];
 const notice=busy?'Eine Recherche läuft. Sie finden sie im Verlauf.':
  waiting?'Die Leitliniensuche wird geladen. Sie können Ihre Frage schon schreiben.':
  online?'Bitte keine Patientendaten eingeben.':
  phase==='unavailable'?'Verbindung unterbrochen. Ihre Eingabe bleibt erhalten.':
  phase==='failed'?'Die Suche konnte nicht geladen werden. Bitte versuchen Sie es erneut.':
  phase==='finishing'?'Eine Recherche wird noch abgeschlossen.':
  'Bitte keine Patientendaten eingeben.';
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
  if(e.message==='401'){show('gate');$('#issue').textContent='Bitte melden Sie sich erneut an.'}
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
   $('#home .eyebrow').lastChild.textContent='Demo · Kardiologie';
   $('#home>p').textContent='Diese Demo durchsucht einen kurzen Auszug aus Kramer et al. (2020).';
   $('#gate p').textContent='Diese Demo verwendet einen einzelnen Textauszug.';
  }
  $('.privacy').textContent='Bitte keine Patientendaten eingeben.';
  if(s.demo)field.placeholder='Sind Protokolle für angeborene Herzfehler im selben Dokument enthalten?';
  if(s.demo){document.querySelectorAll('#starters button').forEach((b,i)=>{b.hidden=i>0;if(!i)b.firstChild.textContent=field.placeholder})}
  if(code&&s.authenticated)await api('/agent',{action:'start'});
  if(s.authenticated){home(field.value);await sync()}else show('gate');
 }catch{show('gate');$('#issue').textContent='Der Dienst ist gerade nicht erreichbar.'}
}
$('#signin').onsubmit=async e=>{
 e.preventDefault();const submit=$('#signin button');submit.disabled=true;
 try{await api('/login',{code:$('#pass').value.trim()});$('#pass').value='';await init()}
 catch{$('#issue').textContent='Anmeldung fehlgeschlagen. Bitte prüfen Sie den Zugangscode.'}
 finally{submit.disabled=false}
};
$('#new').onclick=()=>home();
$('#recent').onclick=()=>{
 const panel=$('#items');panel.replaceChildren();
 if(!historyItems.length)panel.append(el('p','Sie haben noch keine Frage gestellt.'));
 historyItems.forEach(item=>panel.append(button(item.q,()=>{$('#history').close();display(item)})));
 $('#history').showModal()
};
document.querySelectorAll('.x').forEach(b=>b.onclick=()=>b.closest('dialog').close());
document.querySelectorAll('#starters button').forEach(b=>b.onclick=()=>home(b.textContent));
field.oninput=input;
field.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&matchMedia('(pointer:fine)').matches){e.preventDefault();if(!$('#submit').disabled)$('#composer').requestSubmit()}};
const phases={starting:'Textsuche wird vorbereitet',search:'Leitlinien werden durchsucht',reading:'Quellen werden geprüft'};
const errors={409:'Die Sitzung ist beendet. Starten Sie den Agenten erneut.',format:'Die Antwort war unvollständig. Bitte starten Sie die Recherche erneut.',citation:'Mindestens eine Quellenangabe ließ sich nicht verifizieren. Die Antwort wird deshalb nicht angezeigt.',service:'Die Recherche konnte nicht abgeschlossen werden. Bitte versuchen Sie es später erneut.',429:'Der Dienst ist gerade ausgelastet. Bitte warten Sie einen Moment.',401:'Bitte melden Sie sich erneut an.'};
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
function meta(p){return [p.issuer,p.year,p.printed?'S. '+p.printed:null,'PDF-Seite '+p.sheet].filter(Boolean).join(' · ')}
function activity(r,live){
 const rows=r.activity||[];
 if(!rows.length)return;
 const list=el('ol',null,'steps');
 for(const a of rows){
  const skill=a.name==='writing-for-experts'?'Fachpublikum':'Patientinnen und Patienten';
  const label=a.tool==='skill'?'Skill für '+skill+' geladen':
   a.tool==='search_corpus'?'Leitlinien durchsucht · '+a.hits+' Treffer':
   a.image?'Seitenbild geöffnet':'Seitentext geöffnet';
  list.append(el('li',label))
 }
 if(live){output.append(list);return}
 const details=el('details',null,'research');
 const skills=rows.filter(a=>a.tool==='skill');
 const suffix=skills.length===1?' · '+(skills[0].name==='writing-for-experts'?'Experten-Skill':'Patienten-Skill'):'';
 details.append(el('summary','Recherche'+suffix),list);output.append(details)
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
  output.append(el('p',r.status==='insufficient'?'Der TB Agent kann diese Frage anhand der verfügbaren kardiologischen Leitlinien nicht sicher beantworten.':errors[r.reason]||errors.service),button('Frage bearbeiten',()=>home(item.q),'utility'));return
 }
 const ids=Object.keys(r.sources);
 const head=el('div',null,'bar');head.append(el('h2','TB Agent'));
 const copy=button('Kopieren',async()=>{
  const text=r.claims.map(c=>c.text+' '+c.pages.map(pid=>'['+(ids.indexOf(pid)+1)+']').join(' ')).join('\n\n');
  try{await navigator.clipboard.writeText(text+'\n\n'+ids.map((pid,i)=>'['+(i+1)+'] '+r.sources[pid].title+' · '+meta(r.sources[pid])).join('\n'));copy.textContent='Kopiert'}catch{copy.textContent='Kopieren nicht verfügbar'}
 },'utility');copy.prepend(icon('copy'));head.append(copy);output.append(head,el('small','Klicken Sie auf eine Aussage, um die passende Stelle in der Leitlinie zu sehen.'));
 for(const c of r.claims){
  const first=c.pages.find(pid=>c.passages?.[pid])||c.pages[0];
  const p=el('p',null,'claim');
  const sentence=button(c.text,()=>{if(!window.getSelection()?.toString())view(item,first,c)},'sentence');
  sentence.title='Beleg in der Leitlinie ansehen';
  sentence.setAttribute('aria-haspopup','dialog');p.append(sentence);
  for(const pid of new Set(c.pages)){
   const n=ids.indexOf(pid)+1,ref=button(n,()=>view(item,pid,c),'ref');
   ref.title=r.sources[pid].title+' · '+meta(r.sources[pid]);ref.setAttribute('aria-label','Quelle '+n+' öffnen');p.append(ref)
  }
  output.append(p)
 }
 activity(r,false);
 const sources=el('div',null,'sources');sources.append(el('h2','Quellen'));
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
 $('#sourceHint').textContent=!activePassage?'Keine eindeutige Textstelle gefunden. Bitte prüfen Sie die Originalseite.':
 text?'Markiert ist ein Auszug aus dem OCR-Text. Bitte Zahlen und Tabellen im Original prüfen.':'Originalseite der Leitlinie. Die Markierung finden Sie im Seitentext.';
 if(text)requestAnimationFrame(jump);
}
async function transcript(){
 const token=version,area=$('#transcript');
 if(area.dataset.ready==='yes'){mode(true);return}
 area.textContent='Seitentext wird geladen …';mode(true);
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
  area.textContent='Der Seitentext konnte nicht geladen werden.';
  $('#sourceHint').textContent='Bitte öffnen Sie das Original oder versuchen Sie es erneut.';
 }
}
function view(item,pid,c){
 const viewer=$('#viewer'),page=item.r.sources[pid],ids=Object.keys(item.r.sources);
 version++;selected='/result/'+item.key+'/'+encodeURIComponent(pid);
 activePassage=c?.passages?.[pid]||null;
 $('#tabs').replaceChildren();
 for(const key of c?.pages||[pid]){
  const n=ids.indexOf(key)+1,tab=button('Quelle '+n,()=>view(item,key,c));
  tab.setAttribute('aria-pressed',String(key===pid));
  tab.title=item.r.sources[key].title+' · '+meta(item.r.sources[key]);
  $('#tabs').append(tab);
 }
 $('#claimPanel').hidden=!c;$('#claimText').textContent=c?.text||'';
 $('#why').textContent=activePassage?.why||'';$('#context').hidden=!activePassage?.why;
 $('#pageTitle').textContent=page.title;$('#pageMeta').textContent=meta(page);
 $('#section').textContent=Array.isArray(page.section)?page.section.filter(Boolean).join(' › '):'';
 $('#found').hidden=typeof page.initial!=='boolean';
 $('#found').textContent=page.initial?'Bei der ersten Suche gefunden':'Im Verlauf der Recherche geöffnet';
 $('#image').className='';$('#image').src=selected;$('#zoom').textContent='Vergrößern';
 $('#transcript').dataset.ready='no';$('#transcript').replaceChildren();
 if(!viewer.open)viewer.showModal();
 const chosen=$('#tabs [aria-pressed=true]');
 chosen.focus({preventScroll:true});chosen.scrollIntoView({block:'nearest',inline:'nearest'});
 $('#reading').scrollTop=0;
 if(activePassage)transcript();else mode(false);
}
$('#viewer').onclose=()=>{version++;selected='';activePassage=null};
$('#image').onerror=()=>{if(!$('#image').hidden)$('#sourceHint').textContent='Originalseite nicht verfügbar.'};
$('#zoom').onclick=()=>{$('#zoom').textContent=$('#image').classList.toggle('big')?'Einpassen':'Vergrößern'};
$('#scan').onclick=()=>mode(false);
$('#ocr').onclick=transcript;
$('#jump').onclick=jump;
init();
