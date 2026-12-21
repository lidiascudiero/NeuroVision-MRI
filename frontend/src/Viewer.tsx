import {useState,useRef,useEffect,useMemo} from "react"
import {Niivue} from "@niivue/niivue"
import {Surface} from "./Surface"
import {transform,type Point} from "./cursor.ts"
import "./style.css"

type Case = {
  id:string,label?:string,assets:string[],center:Point,affine:number[][],
  metrics:Record<string,Record<string,string>>,prediction:boolean,
  aggregate?:{n:number,min_count:number,min_support:number}
}
export type Index = {banner:string,run:string,split:string,cases:Case[]}
const palette:Record<string,string>={Reference:"#50c3ff",Prediction:"#ffb455",TP:"#27dbc3",FP:"#ff913f",FN:"#bf92ff"}
const layers:Record<string,string[]>={MRI:[],Reference:["Reference"],Prediction:["Prediction"],Compare:["Reference","Prediction"],Errors:["TP","FP","FN"],Atlas:[]}
const names:Record<string,string>={TP:"True positive",FP:"False positive",FN:"False negative"}
const regions:Record<string,string>={WT:"Whole tumour",TC:"Tumour core",ET:"Enhancing tumour"}
const fmt=(n:string|undefined)=>n?Number(n).toFixed(3):"—"

export function Viewer({index,assetRoot}:{index:Index,assetRoot:string}){
  const [item,select]=useState(index.cases[0])
  const [region,setRegion]=useState("WT")
  const [sequence,setSequence]=useState("FLAIR")
  const [mode,setMode]=useState(item.prediction?"Errors":"Reference")
  const [point,setPoint]=useState<Point>(item.center)
  const [opacity,setOpacity]=useState(.75)
  const [reset,setReset]=useState(0)
  const [error,setError]=useState("")
  const canvas=useRef<HTMLCanvasElement>(null)
  const view=useRef<Niivue|null>(null)
  const lastPoint=useRef(point)
  lastPoint.current=point
  const path=assetRoot+item.id+"/"
  const visible=layers[mode]
  const files=useMemo(()=>visible.filter(layer=>item.assets.includes(region+"_"+layer+".ply"))
    .map(layer=>({url:path+region+"_"+layer+".ply",color:palette[layer]})),[region,visible,item,path])
  const metrics=item.metrics[region]
  useEffect(()=>{
    const nv=new Niivue({isSliceMM:true,isRadiologicalConvention:false,backColor:[.026,.041,.067,1],
      crosshairWidth:1,
      crosshairColor:[1,1,1,.6],isNearestInterpolation:true,multiplanarShowRender:0,
      multiplanarLayout:3,sliceType:3,isOrientCube:false})
    let live=true
    setError("")
    async function init(){
      await nv.attachToCanvas(canvas.current!)
      if(!live)return
      for(const [key,color] of Object.entries(palette)){
        const [r,g,b]=[1,3,5].map(i=>parseInt(color.slice(i,i+2),16))
        nv.addColormap(key.toLowerCase(),{R:[0,r],G:[0,g],B:[0,b],I:[0,255],A:[0,255]})
      }
      const overlays=visible.map(layer=>({url:path+region+"_"+layer+".nii.gz",colormap:layer.toLowerCase(),opacity:.65,cal_min:0,cal_max:1}))
      await nv.loadVolumes([{url:path+sequence+".nii.gz"},...overlays,...(mode==="Atlas"?[{url:path+"atlas.nii.gz",colormap:"turbo",opacity:.5,cal_min:1,cal_max:80}]:[])])
      if(!live)return
      nv.setSliceType(3)
      nv.scene.crosshairPos=nv.mm2frac(lastPoint.current)
      nv.drawScene()
      view.current=nv
      nv.onLocationChange=()=>{
        if(!live)return
        const mm=nv.frac2mm(nv.scene.crosshairPos)
        setPoint(p=>p.every((v,i)=>Math.abs(v-mm[i])<.001)?p:[mm[0],mm[1],mm[2]])
      }
    }
    init().catch(err=>live&&setError(String(err)))
    return ()=>{live=false;view.current=null;nv.cleanup()}
  },[path,sequence,region,mode,visible,reset])
  useEffect(()=>{
    const nv=view.current
    if(nv){
      nv.scene.crosshairPos=nv.mm2frac(point)
      nv.drawScene()
    }
  },[point])
  const voxel=transform(item.affine,point,true)
  return <main>
    <header><div className="logo">✳</div><h1>NeuroVision</h1><span> MRI review</span><small>{index.run} / {index.split}</small></header>
    <aside>{index.banner}</aside>
    {item.aggregate&&<aside>
      Group masks include voxels present in at least {item.aggregate.min_count} of
      {" "}{item.aggregate.n} scans. Error surfaces compare the thresholded group maps.
      Metrics are means of the original scan-level measurements.
    </aside>}
    <nav>
      <label>{item.aggregate?"Study group":"Case"}<select value={item.id} onChange={e=>{
        const next=index.cases.find(x=>x.id===e.target.value)!
        select(next);setPoint(next.center);setMode(next.prediction?"Errors":"Reference")
      }}>{index.cases.map(c=><option key={c.id} value={c.id}>{c.label||c.id}</option>)}</select></label>
      <label>Sequence<select value={sequence} onChange={e=>setSequence(e.target.value)}>
        {["FLAIR","T1","T1gd","T2"].map(x=><option key={x}>{x}</option>)}</select></label>
      <label>Region<select value={region} onChange={e=>setRegion(e.target.value)}>
        {Object.keys(regions).map(k=><option key={k} value={k}>{k} · {regions[k]}</option>)}</select></label>
      <div className="modes">{Object.keys(layers).map(k=><button key={k} aria-pressed={mode===k}
        disabled={k==="Atlas"?!item.assets.includes("atlas.nii.gz"):!item.prediction&&["Compare","Prediction","Errors"].includes(k)}
        onClick={()=>setMode(k)}>{k}</button>)}</div>
    </nav>
    <section className="panes"><canvas key={[path,sequence,region,mode,reset].join("/")} ref={canvas}/>{error&&<aside>{error}</aside>}</section>
    <div className="legend">{visible.map(k=><span key={k}><i style={{background:palette[k]}}/>
      {item.aggregate?({TP:"Group overlap",FP:"Prediction only",FN:"Reference only"} as Record<string,string>)[k]||k:names[k]||k}</span>)}
      {mode==="Atlas"&&"Approximate atlas location"}
      <code>RAS mm &nbsp; {point.map(x=>x.toFixed(1)).join(" / ")} &nbsp; · &nbsp; IJK &nbsp; {voxel.map(Math.round).join(" / ")}</code>
    </div>
    <article>
      <section><div className="bar"><h2>3D surface</h2><label>Opacity<input type="range" min=".05" max="1" step=".05" value={opacity} onChange={e=>setOpacity(+e.target.value)}/></label>
        <button onClick={()=>{setPoint(item.center);setReset(r=>r+1)}}>Reset view</button></div>
        <Surface {...{files,point,opacity,reset}} center={item.center} onPick={setPoint}/>
        <footer>Drag to rotate · Scroll to zoom · Select a surface point to move all three planes</footer>
      </section>
      <section className="stats"><h2>{regions[region]}</h2>
      {item.aggregate&&<p>Scan-level means · n={item.aggregate.n}</p>}
      {!item.prediction?<p>Prediction unavailable</p>:<div>{[["Dice","dice",""],["HD95","hd95_mm","mm"],["Reference","ref_ml","mL"],["Prediction","pred_ml","mL"]].map(([label,key,unit])=>
        <p key={key}>{label}<strong>{fmt(metrics?.[key])} <small>{unit}</small></strong></p>)}</div>}
        <footer>{item.aggregate?"Thresholded group maps · SRI24 grid":"Independent masks · Fixed threshold · Native MRI grid"}</footer>
      </section>
    </article>
  </main>
}
