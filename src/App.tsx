import {useCallback,useEffect,useMemo,useRef,useState} from "react";
import {prepare,vectorize,type Mode,type ProcessParams,type ProcessResult} from "./lib/lineart/pipeline";
const modes:{id:Mode;name:string;desc:string}[]=[
{id:"outline",name:"极简轮廓",desc:"提取主体外形，适合 Logo 与图案"},
{id:"detail",name:"精细结构",desc:"保留内部线条与细节"},
{id:"bw",name:"黑白稿",desc:"生成黑白填充矢量图形"},
{id:"simplify",name:"自动简化",desc:"减少杂线，让线条更干净"},
{id:"invert",name:"反白轮廓",desc:"适合深色底图与反白线稿"}];
const defaults:ProcessParams={mode:"detail",threshold:50,detail:55,smoothing:42,lineStyle:"auto"};
export default function App(){
const [image,setImage]=useState<{url:string;name:string;width:number;height:number}|null>(null);
const [params,setParams]=useState(defaults);const [result,setResult]=useState<ProcessResult|null>(null);
const [busy,setBusy]=useState(false);const [progress,setProgress]=useState(0);const [status,setStatus]=useState("上传图片，开始制作你的线稿");
const [error,setError]=useState("");const [original,setOriginal]=useState(false);
const input=useRef<HTMLInputElement>(null);const canvas=useRef<HTMLCanvasElement>(null);const runId=useRef(0);
const load=useCallback((file?:File)=>{if(!file)return;if(!file.type.startsWith("image/")){setError("请选择图片文件。");return;}if(file.size>25*1024*1024){setError("图片不能超过 25MB。");return;}
const url=URL.createObjectURL(file);const img=new Image();img.onload=()=>{const max=1800,scale=Math.min(1,max/Math.max(img.naturalWidth,img.naturalHeight));const c=canvas.current;if(c){c.width=Math.round(img.naturalWidth*scale);c.height=Math.round(img.naturalHeight*scale);c.getContext("2d")?.drawImage(img,0,0,c.width,c.height);}setImage({url,name:file.name,width:img.naturalWidth,height:img.naturalHeight});setResult(null);setError("");setStatus("图片已载入");URL.revokeObjectURL(url);};img.onerror=()=>{URL.revokeObjectURL(url);setError("图片读取失败，请换一张图片。");};img.src=url;
},[]);
const run=useCallback(()=>{if(!image)return;const id=++runId.current;setBusy(true);setError("");setProgress(2);setStatus("正在分析图片…");window.setTimeout(()=>{try{const c=canvas.current;if(!c)throw Error("图片尚未准备好");const ctx=c.getContext("2d",{willReadFrequently:true});if(!ctx)throw Error("浏览器不支持图像处理");const prep=prepare(ctx.getImageData(0,0,c.width,c.height).data,c.width,c.height);const out=vectorize(prep,params,(pct,label)=>{if(id===runId.current){setProgress(pct);setStatus(label);}});if(id!==runId.current)return;setResult(out);setProgress(100);setStatus(out.paths.length?"转换完成 · "+out.paths.length+" 条路径":"未识别到线条，请调整阈值");}catch(e){if(id===runId.current)setError(e instanceof Error?e.message:"转换失败");}finally{if(id===runId.current)setBusy(false);}},30);},[image,params]);
useEffect(()=>{if(image)run();},[image,params.mode,params.threshold,params.detail,params.smoothing,params.lineStyle]);
const svg=useMemo(()=>{if(!result)return "";const color=params.mode==="invert"?"#fff":"#111";const shapes=result.paths.map(p=>p.kind==="fill"?'<path d="'+p.d+'" fill="'+color+'" fill-rule="evenodd"/>':'<path d="'+p.d+'" fill="none" stroke="'+color+'" stroke-width="'+Math.max(1,Math.max(result.width,result.height)/700)+'" stroke-linecap="round" stroke-linejoin="round"/>').join("");return '<svg xmlns="http://www.w3.org/2000/svg" width="'+result.width+'" height="'+result.height+'" viewBox="0 0 '+result.width+' '+result.height+'">'+shapes+'</svg>';},[result,params.mode]);
const save=(blob:Blob,name:string)=>{const u=URL.createObjectURL(blob);const a=document.createElement("a");a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1500);};
const download=(kind:"svg"|"png")=>{if(!result||!svg)return;if(kind==="svg"){save(new Blob([svg],{type:"image/svg+xml;charset=utf-8"}),"line-art.svg");return;}const u=URL.createObjectURL(new Blob([svg],{type:"image/svg+xml"}));const img=new Image();img.onload=()=>{const c=document.createElement("canvas");c.width=result.width;c.height=result.height;const x=c.getContext("2d");if(x){x.drawImage(img,0,0);c.toBlob(b=>{if(b)save(b,"line-art.png");URL.revokeObjectURL(u);},"image/png");}};img.onerror=()=>{URL.revokeObjectURL(u);setError("PNG 导出失败");};img.src=u;};
const reset=()=>{setImage(null);setResult(null);setParams(defaults);setError("");setProgress(0);setStatus("上传图片，开始制作你的线稿");if(input.current)input.current.value="";};
const change=(key:keyof ProcessParams,value:number|string)=>setParams(p=>({...p,[key]:value}));
return <main className="shell"><header><a className="brand"><b>L</b><span>线稿工坊<small>LINE ART STUDIO</small></span></a><span className="privacy">● 图片仅在本地处理，不上传服务器</span></header>
<section className="hero"><label>IMAGE TO VECTOR · FREE ONLINE TOOL</label><h1>让每一笔轮廓，<em>清晰呈现。</em></h1><p>将手绘图、Logo、图案与平面图形，快速转换为可编辑的矢量线稿。</p></section>
<section className="layout"><div className="panel"><div className="heading"><b>01</b><h2>导入图片</h2><small>JPG · PNG · WEBP</small></div>
<div className="upload" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();load(e.dataTransfer.files[0]);}} onClick={()=>input.current?.click()}><input ref={input} hidden type="file" accept="image/*" capture="environment" onChange={e=>load(e.target.files?.[0])}/><strong>↑</strong><b>{image?image.name:"点击上传或拖拽图片至此"}</b><small>{image?image.width+" × "+image.height+" px":"也可用手机相机拍摄 · 最大 25MB"}</small><span>选择图片</span></div>
<div className="heading section"><b>02</b><h2>选择线稿模式</h2></div><div className="modes">{modes.map(m=><button key={m.id} className={params.mode===m.id?"chosen":""} onClick={()=>change("mode",m.id)}><b>{m.name}</b><small>{m.desc}</small></button>)}</div>
<div className="heading section"><b>03</b><h2>细节调整</h2><button className="link" onClick={()=>setParams(defaults)}>恢复默认</button></div>
<Slider label="识别阈值" value={params.threshold} onChange={v=>change("threshold",v)} left="更少线条" right="更多线条"/>
<Slider label="细节保留" value={params.detail} onChange={v=>change("detail",v)} left="简洁" right="精细"/>
<Slider label="线条平滑" value={params.smoothing} onChange={v=>change("smoothing",v)} left="保留原始" right="更平滑"/>
<label className="field">线条提取方式</label><div className="segments">{(["auto","center","contour"] as const).map((v,i)=><button className={params.lineStyle===v?"active":""} onClick={()=>change("lineStyle",v)}>{["智能识别","中心线","轮廓线"][i]}</button>)}</div>
<button className="primary" disabled={!image||busy} onClick={run}>{busy?"正在生成线稿…":"重新生成线稿 ↗"}</button><div className="status"><span>{status}</span><b>{progress}%</b></div><div className="bar"><i style={{width:progress+"%"}}/></div>{error&&<p className="error">{error}</p>}</div>
<div className="panel preview"><div className="heading"><b>04</b><h2>实时预览</h2><button className="link" onClick={()=>setOriginal(v=>!v)}>{original?"查看线稿":"查看原图"}</button><button className="link" onClick={reset}>重置</button></div>
<div className="stage">{!image?<div className="empty"><strong>◌　⌁　◇</strong><b>你的线稿将在这里呈现</b><small>上传图片后，转换结果会显示在此区域</small></div>:original?<canvas ref={canvas} className="source"/>:result?<svg className="art" viewBox={"0 0 "+result.width+" "+result.height} preserveAspectRatio="xMidYMid meet">{result.paths.map((p,i)=>p.kind==="fill"?<path key={i} d={p.d} fill={params.mode==="invert"?"#fff":"#151515"} fillRule="evenodd"/>:<path key={i} d={p.d} fill="none" stroke={params.mode==="invert"?"#fff":"#151515"} strokeWidth={Math.max(1,Math.max(result.width,result.height)/700)} strokeLinecap="round" strokeLinejoin="round"/>)}</svg>:<b>正在处理图片…</b>}</div>
<div className="meta"><span>{result?result.width+" × "+result.height+" px":"等待生成结果"}</span><span>{result?result.nodeCount.toLocaleString()+" 个路径节点":"支持透明背景导出"}</span></div>
<div className="exports"><button disabled={!result||busy} onClick={()=>download("png")}>↓ 导出 PNG<small>透明背景</small></button><button disabled={!result||busy} onClick={()=>download("svg")}>⌁ 导出 SVG<small>可编辑矢量路径</small></button></div>
<p className="tip">✦ Logo 与平面图形建议使用「极简轮廓」；手绘稿可尝试「精细结构」。SVG 包含真实 path 路径，并非嵌入式位图。</p></div></section><footer>LINE ART STUDIO　·　本地浏览器处理　·　PNG + SVG</footer></main>;
}
function Slider({label,value,onChange,left,right}:{label:string;value:number;onChange:(v:number)=>void;left:string;right:string}){return <div className="slider"><div><label>{label}</label><b>{value}</b></div><input type="range" min="0" max="100" value={value} onChange={e=>onChange(Number(e.target.value))}/><small><span>{left}</span><span>{right}</span></small></div>}