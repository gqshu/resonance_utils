"""The portal's page (factory/portal.py): one HTML file, no build step, no external requests."""

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Soundscape factory · resonance</title>
<style>
:root{--bg:#0f1117;--card:#171a23;--line:#262b38;--text:#e6e8ee;--muted:#8a91a3;--accent:#8b7cf6;--ok:#3fb27f;--bad:#e5677a;--warn:#e0a84a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{position:sticky;top:0;z-index:5;background:rgba(15,17,23,.97);border-bottom:1px solid var(--line);padding:10px 20px}
.hrow{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:3px 0}
h1{font-size:16px;margin:0 8px 0 0;font-weight:600}
.tabs,.filters{display:flex;gap:6px;flex-wrap:wrap}
button{font:inherit;color:var(--text);background:#20242f;border:1px solid var(--line);border-radius:8px;padding:5px 11px;cursor:pointer}
button:hover{border-color:#3a4152}button.on{background:var(--accent);border-color:var(--accent);color:#fff}
button:disabled{opacity:.5;cursor:default}
button.ok{border-color:var(--ok);color:var(--ok)}button.bad{border-color:var(--bad);color:var(--bad)}
button.ok:hover{background:var(--ok);color:#fff}button.bad:hover{background:var(--bad);color:#fff}
button.job{border-style:dashed}
.n{font-size:11px;color:var(--muted);margin-left:5px}button.on .n{color:#e8e4ff}
.stage{display:flex;gap:0}.stage button{border-radius:0}.stage button:first-child{border-radius:8px 0 0 8px}.stage button:last-child{border-radius:0 8px 8px 0}
.arrow{color:var(--muted);padding:0 2px}
main{max-width:1060px;margin:0 auto;padding:16px 20px 120px}
.summary{color:var(--muted);margin:0 0 10px}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:0 0 14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:0 0 14px}
.card.rejected,.card.archived{opacity:.55}
.top{display:flex;justify-content:space-between;gap:12px;align-items:flex-start}
.title{font-size:15px;font-weight:600}.id{color:var(--muted);font:12px ui-monospace,Menlo,monospace}
.badges{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}
.b{font-size:11px;padding:2px 8px;border-radius:99px;border:1px solid var(--line);color:var(--muted)}
.b.kind{color:#c7bfff;border-color:#4b4380}.b.ship{color:var(--ok);border-color:#2b6b50}.b.noship{color:var(--bad);border-color:#7a3340}
.b.status{color:var(--warn);border-color:#6b5226}.b.kv{color:#c9cdd8}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:8px 0}
label{color:var(--muted);font-size:12px}
select,input,textarea{font:inherit;color:var(--text);background:#10131a;border:1px solid var(--line);border-radius:8px;padding:5px 8px}
textarea{width:100%;min-height:92px;resize:vertical;line-height:1.4}
textarea[readonly]{min-height:60px;color:#c9cdd8}
audio{width:100%;height:36px;margin:2px 0}
.stars span{cursor:pointer;font-size:19px;color:#3a4152;padding:0 1px}.stars span.on{color:#f3c24f}
.chips{display:flex;gap:6px;flex-wrap:wrap}.chip{background:#252a37;border-radius:99px;padding:2px 9px;font-size:12px}
.chip i{cursor:pointer;color:var(--muted);font-style:normal;margin-left:5px}
.sugg .chip{cursor:pointer;opacity:.6}.sugg .chip:hover{opacity:1}
.notes{margin:6px 0 0;padding:0;list-style:none}.notes li{color:#c9cdd8;font-size:13px;margin:3px 0}.notes time{color:var(--muted);font-size:11px;margin-right:6px}
details{margin-top:8px}summary{cursor:pointer;color:var(--muted);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:12px;margin-top:6px}td,th{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;color:#c9cdd8}th{color:var(--muted);font-weight:500}
.prov{white-space:pre-wrap;color:#aab0bf;font:12px ui-monospace,Menlo,monospace;margin-top:6px}
.actions{display:flex;gap:8px}.saved{color:var(--ok);font-size:12px;margin-left:6px}
.empty{color:var(--muted);padding:40px;text-align:center}
.samples{margin:8px 0;border:1px solid var(--line);border-radius:10px;padding:8px 10px;background:#13161e}
.samp{display:grid;grid-template-columns:110px 1fr auto;gap:10px;align-items:center}
.samp .stars span{font-size:15px}.hint{color:var(--muted);font-size:12px}.warn{color:var(--warn);font-size:11px}
#toast{position:fixed;bottom:64px;left:50%;transform:translateX(-50%);background:#252a37;border:1px solid var(--line);padding:8px 14px;border-radius:10px;display:none;z-index:9}
#jobs{position:fixed;right:16px;bottom:16px;width:440px;max-width:calc(100vw - 32px);background:#141720;border:1px solid var(--line);border-radius:12px;z-index:8;box-shadow:0 6px 24px rgba(0,0,0,.4)}
#jobs .jh{display:flex;justify-content:space-between;align-items:center;padding:8px 12px;cursor:pointer}
#jobs .jl{max-height:46vh;overflow:auto;padding:0 12px 10px;display:none}#jobs.open .jl{display:block}
.job{border-top:1px solid var(--line);padding:6px 0;font-size:12px}.job .s{font-weight:600}
.s.running{color:var(--accent)}.s.queued{color:var(--muted)}.s.done{color:var(--ok)}.s.failed,.s.lost{color:var(--bad)}
.job pre{white-space:pre-wrap;background:#0c0e13;border-radius:6px;padding:6px;margin:4px 0 0;max-height:220px;overflow:auto;font-size:11px;color:#aab0bf}
</style></head><body>
<header>
 <div class="hrow"><h1>Soundscape factory</h1><div class="tabs" id="tabs"></div></div>
 <div class="hrow"><div class="stage" id="stages"></div><div class="filters" id="filters"></div></div>
</header>
<main><p class="summary" id="summary"></p><div class="bar" id="bar"></div><div id="list"></div></main>
<div id="jobs"><div class="jh" id="jh"><span id="jt">Jobs</span><span class="hint">click to show</span></div><div class="jl" id="jl"></div></div>
<div id="toast"></div>
<script>
const STAGES=[["seeds","Seeds"],["builds","Builds"],["pack","Pack"]];
const FILTERS=[["new","Candidates"],["seeds","Accepted"],["rejected","Rejected"],["all","All"]];
let types=[],type=null,stage="seeds",filter="new",data=null,jobs=[],openLog=null,lastRunning=0,seedFilter=null;
const $=s=>document.querySelector(s), el=(t,a={},...k)=>{const e=document.createElement(t);for(const[x,y]of Object.entries(a)){if(x.startsWith("on"))e.addEventListener(x.slice(2),y);else if(x==="cls")e.className=y;else e.setAttribute(x,y)}for(const c of k.flat())if(c!=null&&c!==false)e.append(c.nodeType?c:document.createTextNode(c));return e};
function toast(m,bad){const t=$("#toast");t.textContent=m;t.style.color=bad?"var(--bad)":"var(--text)";t.style.display="block";clearTimeout(t._h);t._h=setTimeout(()=>t.style.display="none",3000)}
async function api(path,body){const r=await fetch(path,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({type,...body})}:{});const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
const media=p=>"/media/"+p.split("/").map(encodeURIComponent).join("/");
const T=()=>types.find(t=>t.id===type);
function go(){location.hash=type+"/"+stage}
async function loadTypes(){types=await api("/api/types")}
async function load(){data=await api(`/api/stage?type=${type}&stage=${stage}`);render()}
async function refresh(){await loadTypes();await load()}

// ---- header ----
function header(){
 $("#tabs").replaceChildren(...types.map(t=>el("button",{cls:t.id===type?"on":"",onclick:()=>{type=t.id;seedFilter=null;go();load()}},t.label.en,t.counts.waiting?el("span",{cls:"n"},t.counts.waiting+" new"):null)));
 const c=T().counts;
 $("#stages").replaceChildren(...STAGES.map(([k,l])=>el("button",{cls:k===stage?"on":"",onclick:()=>{stage=k;seedFilter=null;go();load()}},l,el("span",{cls:"n"},String(k==="seeds"?c.seeds+(c.waiting?"+"+c.waiting:""):c[k])))));
 const showF=stage==="seeds"&&T().seeded;
 $("#filters").replaceChildren(...(showF?FILTERS.map(([k,l])=>el("button",{cls:k===filter?"on":"",onclick:()=>{filter=k;render()}},l)):[]))}

// ---- job buttons ----
async function job(argv,label,confirmText){if(confirmText&&!confirm(confirmText))return;try{await api("/api/jobs",{argv,label});toast("started: "+label);$("#jobs").classList.add("open");pollJobs()}catch(x){toast(x.message,1)}}
function bar(){const t=T(),b=[];
 if(stage==="seeds"&&t.seeded){
  b.push(el("button",{cls:"job",onclick:()=>job(["seed",type,"scout","--source","bnb,deezer"],`${type}: scout bnb + Deezer`)},"Scout bnb + Deezer"));
  b.push(el("button",{cls:"job",onclick:()=>job(["seed",type,"scout","--source","freesound"],`${type}: scout Freesound`)},"Scout Freesound"));
  b.push(el("button",{cls:"job",onclick:()=>job(["seed",type,"render"],`${type}: render missing samples`)},"Render missing samples"));}
 if(stage==="builds"&&["nature","transit","soul","instrument"].includes(type))
  b.push(el("button",{cls:"job",onclick:()=>job(["deploy",type],`${type}: deploy ready builds`,`Deploy every ready ${type} build into deploy/packs/${type}? This writes a new pack version.`)},"Deploy ready builds → pack"));
 if(stage==="pack"){b.push(el("button",{cls:"job",onclick:()=>job(["pack","validate"],"validate packs")},"Validate packs"));
  if(data&&data.n_excluded)b.push(el("button",{cls:"job bad",onclick:()=>job(["lineage",type,"prune"],`${type}: remove ${data.n_excluded} excluded track(s)`,`Remove the ${data.n_excluded} excluded track(s) from deploy/packs/${type}? This writes a new pack version.`)},`Remove ${data.n_excluded} excluded track(s) from the pack`))}
 if(stage==="builds"&&seedFilter)b.push(el("button",{onclick:()=>{seedFilter=null;render()}},"Show all builds ×"));
 if(stage==="builds"&&t.seeded){b.push(el("button",{cls:"job",onclick:()=>job(["gen",type,"--accepted"],`${type}: generate every accepted seed`)},"Generate every accepted seed"));
  b.push(el("span",{cls:"hint"},"3 passing 5-minute takes per accepted seed (Stable Audio 3 on this Mac; cached takes are reused)."))}
 if(stage==="seeds"&&!t.seeded)b.push(el("span",{cls:"hint"},t.id==="instrument"?"Instrument beds are procedural: no seeds.":`${t.label.en} keeps its seeds with its generator (read-only here); rate and note them all the same.`));
 $("#bar").replaceChildren(...b)}

// ---- feedback widgets (any item) ----
function allTags(){const n={};for(const f of Object.values(data.feedback||{}))for(const t of f.tags||[])n[t]=(n[t]||0)+1;return Object.keys(n).sort((a,b)=>n[b]-n[a]).slice(0,14)}
function stars(id,small){const f=(data.feedback||{})[id]||{};return el("span",{cls:"stars"},...[1,2,3,4,5].map(n=>el("span",{cls:(f.rating||0)>=n?"on":"",style:small?"font-size:15px":"",title:"rate "+n,onclick:async()=>{await api("/api/feedback",{id,rating:f.rating===n?0:n});load()}},"★")))}
function feedbackRows(id){const fb=(data.feedback||{})[id]||{tags:[],notes:[]};
 const setTags=async tags=>{await api("/api/feedback",{id,tags});load()};
 const tagIn=el("input",{placeholder:"add tag ⏎",size:12,onkeydown:e=>{if(e.key==="Enter"&&e.target.value.trim())setTags([...(fb.tags||[]),...e.target.value.split(",")])}});
 const chips=el("span",{cls:"chips"},...(fb.tags||[]).map(t=>el("span",{cls:"chip"},t,el("i",{onclick:()=>setTags(fb.tags.filter(x=>x!==t))},"×"))));
 const sugg=el("span",{cls:"chips sugg"},...allTags().filter(t=>!(fb.tags||[]).includes(t)).slice(0,8).map(t=>el("span",{cls:"chip",onclick:()=>setTags([...(fb.tags||[]),t])},"+"+t)));
 const noteIn=el("input",{placeholder:"note for Claude — what works, what doesn't ⏎",style:"flex:1;min-width:240px",onkeydown:async e=>{if(e.key==="Enter"&&e.target.value.trim()){await api("/api/feedback",{id,note:e.target.value});load()}}});
 return [el("div",{cls:"row"},stars(id),chips,tagIn,sugg),el("div",{cls:"row"},noteIn),el("ul",{cls:"notes"},...(fb.notes||[]).map(n=>el("li",{},el("time",{},n.at.replace("T"," ")),n.text)))]}
const kv=o=>Object.entries(o||{}).filter(([k,v])=>v!==null&&v!==""&&typeof v!=="object").slice(0,10).map(([k,v])=>el("span",{cls:"b kv",title:String(v)},`${k}: ${typeof v==="number"?+v.toFixed(3):String(v).length>70?String(v).slice(0,70)+"…":v}`));
function lic(l){l=l||{};const ship=l.shippable;return el("span",{cls:"b "+(ship?"ship":"noship")},(l.name||l.source||"?").slice(0,60)+(ship?" · shippable":" · not shippable"))}

// ---- lineage and exclusion ----
async function exclude(id,on){let note=null;if(on){note=prompt(`Exclude ${id}?\nEverything that came from it is excluded too, and deploys skip it.\nWhy (optional):`);if(note===null)return}
 try{await api("/api/exclude",{ids:[id],excluded:on,note});toast(on?"excluded":"included again");refresh()}catch(x){toast(x.message,1)}}
function exBadge(why){return why?el("span",{cls:"b noship",title:why},"excluded"):null}
function exBtn(id,why,small){return why&&!why.startsWith("seed ")||why&&why.startsWith("seed "+id)||!why?el("button",{cls:why?"":"bad",style:small?"padding:1px 7px;font-size:11px":"",onclick:()=>exclude(id,!why)},why?"Include":"Exclude"):null}
function seedLine(r){const l=r.lineage;if(!l||!(l.builds||l.tracks))return null;
 return el("div",{cls:"row hint"},"→ ",el("a",{href:"#",style:"color:var(--accent)",onclick:e=>{e.preventDefault();seedFilter=r.id;stage="builds";go();load()}},`${l.builds} build(s) · ${l.takes} take(s)`),` · ${l.tracks} pack track(s)`)}
function fromLine(lin){if(!lin)return null;const p=[];if(lin.seed)p.push("seed "+lin.seed);if(lin.build)p.push("build "+lin.build.split(".build.")[1]);if(lin.tracks&&lin.tracks.length)p.push(`→ ${lin.tracks.length} pack track(s)`);
 return p.length||lin.excluded?el("div",{cls:"hint"},p.length?"from "+p.join(" · "):"",lin.excluded?el("span",{cls:"warn"}," · excluded: "+lin.excluded):null):null}

// ---- seeded types: the seed store ----
function storeItems(){const c=data.candidates.map(x=>({...x,_where:"candidate"})),s=data.seeds.map(x=>({...x,_where:"seed"}));
 if(filter==="new")return c.filter(x=>x.status==="new");if(filter==="seeds")return s.filter(x=>x.status==="active");
 if(filter==="rejected")return [...c.filter(x=>x.status==="rejected"),...s.filter(x=>x.status==="archived")];return [...s,...c.filter(x=>x.status!=="accepted")]}
async function renderSamples(r,btn){btn&&(btn.disabled=true,btn.textContent="rendering…");toast("rendering 3 samples with Stable Audio 3…");
 try{await api("/api/render",{id:r.id});toast("samples ready");refresh()}catch(x){toast(x.message,1);btn&&(btn.disabled=false,btn.textContent="Render samples")}}
function sampleBlock(r){if(!r.prompt)return null;const all=r.samples||[],cur=all.filter(s=>s.prompt_hash===r._hash),old=all.length-cur.length;
 const rows=cur.map(s=>{const sid=r.id+"#"+s.file.split("/").pop().replace(/\.[^.]+$/,""),m=s.metrics||{};
  const warn=[m.quiet_s>=3?`${m.quiet_s}s near-silent`:null,m.low_share>=0.6?`${Math.round(m.low_share*100)}% sub-bass`:null].filter(Boolean).join(" · ");
  return el("div",{cls:"samp"},el("span",{cls:"hint",title:JSON.stringify(m)},"take "+s.seed,warn?el("div",{cls:"warn"},warn):null),el("audio",{controls:"",preload:"none",src:media(`sources/${type}/seeds/files/${s.file}`)}),stars(sid,1))});
 const btn=el("button",{onclick:e=>renderSamples(r,e.target)},"Render samples");
 return el("div",{cls:"samples"},el("div",{cls:"row",style:"margin:0 0 4px"},el("label",{},cur.length?`samples of this prompt (Stable Audio 3, ${cur[0].seconds}s each)`:"no samples of this prompt yet"),cur.length?null:btn,old?el("span",{cls:"hint"},`· ${old} sample(s) of earlier prompts`):null),...rows)}
function seedCard(r){const t=T(),st=r.status;
 const audio=r.file?media(`sources/${type}/seeds/files/${r.file}`):r.preview_url;
 const tgt=el("div",{cls:"row"},...t.dims.filter(d=>d.bound_by!=="driver").map(d=>el("label",{},d.id+" ",(()=>{const s=el("select",{onchange:async e=>{const x={...r.target};if(e.target.value)x[d.id]=e.target.value;else delete x[d.id];try{await api("/api/update",{id:r.id,target:x});toast("target saved");load()}catch(z){toast(z.message,1)}}},el("option",{value:""},"any"),...d.values.map(v=>{const o=el("option",{value:v},String(v));if(String(r.target[d.id])===String(v))o.selected=true;return o}));return s})())));
 let prompt=null;if(r.prompt!=null||r.kind==="prompt"){const ta=el("textarea",{},r.prompt||"");const saved=el("span",{cls:"saved"});
  prompt=el("div",{},el("label",{},"prompt"+(r.prompt_history&&r.prompt_history.length?` · ${r.prompt_history.length} earlier version(s)`:"")),ta,
   el("div",{cls:"row"},el("button",{onclick:async()=>{try{await api("/api/update",{id:r.id,prompt:ta.value});saved.textContent="saved";setTimeout(load,400)}catch(x){toast(x.message,1)}}},"Save prompt"),
    el("button",{onclick:async e=>{try{await api("/api/update",{id:r.id,prompt:ta.value});await renderSamples({...r,prompt:ta.value},e.target)}catch(x){toast(x.message,1)}}},"Save & render"),saved))}
 const decide=async d=>{try{toast(d==="accept"&&r.preview_url&&!r.file?"downloading…":d+"…");await api("/api/decide",{ids:[r.id],decision:d});toast(d+"ed: "+r.id);refresh()}catch(x){toast(x.message,1)}};
 const genBtn=r._where==="seed"&&st==="active"&&r.kind!=="adopted"?el("button",{cls:"job",onclick:()=>job(["gen",type,r.id],`${type}: generate ${r.name||r.id}`)},"Generate full takes"):null;
 const acts=el("div",{cls:"actions"},genBtn,...(r._where==="candidate"&&st==="new"?[el("button",{cls:"ok",onclick:()=>decide("accept")},"Accept"),el("button",{cls:"bad",onclick:()=>decide("reject")},"Reject")]:
   r._where==="candidate"?[el("button",{onclick:()=>decide("reopen")},"Reopen")]:st==="active"?[el("button",{cls:"bad",onclick:()=>decide("reject")},"Archive")]:[el("button",{onclick:()=>decide("reopen")},"Restore")]));
 const src=r.source||{};const srcLink=src.url?el("a",{href:src.url,target:"_blank",rel:"noopener",style:"color:var(--muted)"},src.name):src.name;
 const tracks=(r.tracks||[]).length?el("details",{},el("summary",{},`${r.tracks.length} popular tracks this was drawn from (metadata only)`),el("table",{},el("tr",{},el("th",{},"title"),el("th",{},"artist"),el("th",{},"rank"),el("th",{},"bpm"),el("th",{},"tags")),...r.tracks.map(x=>el("tr",{},el("td",{},x.title),el("td",{},x.artist),el("td",{},x.rank??""),el("td",{},x.bpm??""),el("td",{},(x.tags||[]).slice(0,5).join(", ")))))):null;
 const prov=el("details",{},el("summary",{},"provenance"),el("div",{cls:"prov"},JSON.stringify({source:r.source,license:r.license,provenance:r.provenance},null,1)));
 return el("div",{cls:"card "+st},el("div",{cls:"top"},el("div",{},el("div",{cls:"title"},r.name||r.id),el("div",{cls:"id"},r.id)),acts),
  el("div",{cls:"badges"},el("span",{cls:"b kind"},r.kind),el("span",{cls:"b"},srcLink),lic(r.license),st!=="new"&&st!=="active"?el("span",{cls:"b status"},st):null,exBadge(r.lineage&&r.lineage.excluded)),
  seedLine(r),audio?el("audio",{controls:"",preload:"none",src:audio}):null,sampleBlock(r),tgt,prompt,...feedbackRows(r.id),tracks,prov)}

// ---- every other item: read-only seed, build, pack track ----
function itemCard(r){const aud=(r.audio||[]),lin=r.lineage||{};
 return el("div",{cls:"card"+(lin.excluded?" rejected":"")},el("div",{cls:"top"},el("div",{},el("div",{cls:"title"},r.name||r.id),el("div",{cls:"id"},r.id),stage!=="seeds"?fromLine(lin):seedLine(r)),el("div",{cls:"actions"},exBtn(r.id,lin.excluded))),
  el("div",{cls:"badges"},r.kind?el("span",{cls:"b kind"},r.kind):null,r.source?el("span",{cls:"b"},r.source.name):null,r.license?lic(r.license):null,
   ...kv(r.target),...kv(r.variation),r.instance?el("span",{cls:"b kv"},"instance: "+r.instance):null,r.seconds?el("span",{cls:"b kv"},r.seconds+" s"):null,...kv(r.report)),
  aud.length?el("div",{cls:"samples"},...aud.map(a=>el("div",{cls:"samp"},el("span",{cls:"hint",title:a.path+(a.metrics?"\n"+JSON.stringify(a.metrics):"")},a.label.slice(-28),
     a.qc?el("div",{cls:a.qc.pass?"":"warn",style:a.qc.pass?"color:var(--ok);font-size:11px":""},a.qc.pass?`QC pass · ${a.seconds}s`:"QC fail: "+a.qc.problems.join("; ")):null),el("audio",{controls:"",preload:"none",src:media(a.path)}),el("span",{style:"display:flex;gap:6px;align-items:center"},aud.length>1?stars(r.id+"#"+a.label,1):null,a.take_id?(a.excluded?el("span",{cls:"warn",title:a.excluded},"excluded"):null):null,a.take_id&&(!a.excluded||a.excluded.startsWith("take"))?exBtn(a.take_id,a.excluded,1):null)))):null,
  (r.missing||[]).length?el("div",{cls:"warn"},`${r.missing.length} reference recording(s) not on this machine (python -m resonance_utils.nature.freesound_refs fetches them)`):null,
  r.prompt?el("div",{},el("label",{},"prompt"),el("textarea",{readonly:""},r.prompt)):null,...feedbackRows(r.id),
  r.provenance?el("details",{},el("summary",{},"provenance"),el("div",{cls:"prov"},JSON.stringify(r.provenance,null,1))):null)}

function render(){header();bar();const t=T();let list,sum;
 if(stage==="builds"&&seedFilter&&data.items)data={...data,items:data.items.filter(i=>(i.lineage||{}).seed&&(i.lineage.seed===seedFilter||seedFilter.startsWith(i.lineage.seed+".")))};
 if(stage==="seeds"&&data.mode==="store"){list=storeItems().map(seedCard);const nNew=data.candidates.filter(x=>x.status==="new").length,nSeed=data.seeds.filter(x=>x.status==="active").length;
  sum=`${t.label.en} · ${t.layer} · dimensions: ${t.dims.map(d=>d.id).join(", ")} — ${nSeed} accepted seeds, ${nNew} candidates waiting`}
 else{list=(data.items||[]).map(itemCard);sum=`${t.label.en} · ${stage} · ${list.length} item(s)`+(stage==="builds"&&seedFilter?` from ${seedFilter}`:"")+(stage==="pack"&&data.n_excluded?` · ${data.n_excluded} excluded`:"")+(stage==="pack"&&data.version?` · pack v${data.version} (${(data.generated_at||"").slice(0,10)})`:"")}
 $("#summary").textContent=sum;
 $("#list").replaceChildren(...(list.length?list:[el("div",{cls:"empty"},stage==="seeds"?"No seeds here yet.":stage==="builds"?`Nothing in build/${type}/ yet.`:`No ${type} pack in deploy/packs/ yet.`)]))}

// ---- jobs ----
async function pollJobs(){try{jobs=await api("/api/jobs")}catch(x){return}
 const running=jobs.filter(j=>j.status==="running"||j.status==="queued").length;
 $("#jt").textContent=running?`Jobs · ${running} running`:`Jobs · ${jobs.length?jobs[0].status+": "+jobs[0].label:"none yet"}`;
 const rows=[];for(const j of jobs.slice(0,12)){const open=openLog===j.id;let pre=null;
  if(open){pre=el("pre",{},"…");api("/api/jobs?log="+encodeURIComponent(j.id)).then(r=>{pre.textContent=r.log||"(no output yet)";pre.scrollTop=1e9})}
  rows.push(el("div",{cls:"job"},el("div",{style:"cursor:pointer",onclick:()=>{openLog=open?null:j.id;pollJobs()}},el("span",{cls:"s "+j.status},j.status)," ",j.label,el("span",{cls:"hint"}," · "+(j.ended||j.started||j.queued||"").slice(11))),pre))}
 $("#jl").replaceChildren(...(rows.length?rows:[el("div",{cls:"hint"},"Buttons with a dashed border start ss commands here.")]));
 if(lastRunning&&!running)refresh();lastRunning=running;
 clearTimeout(pollJobs._t);pollJobs._t=setTimeout(pollJobs,running?1500:openLog?3000:8000)}
$("#jh").onclick=()=>{$("#jobs").classList.toggle("open")};

(async()=>{await loadTypes();const [h,s]=location.hash.slice(1).split("/");type=(types.find(t=>t.id===h)||types.find(t=>t.seeded)||types[0]).id;stage=STAGES.some(x=>x[0]===s)?s:"seeds";await load();pollJobs()})();
</script></body></html>
"""
