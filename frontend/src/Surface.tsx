import {useEffect,useRef,useState} from "react"
import * as T from "three"
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js"
import {PLYLoader} from "three/examples/jsm/loaders/PLYLoader.js"
import type {Point} from "./cursor.ts"

type Props = {
  files: {url:string,color:string}[], center:Point, point:Point,
  onPick:(point:Point)=>void, opacity:number, reset:number
}

export function Surface({files,center,point,onPick,opacity,reset}:Props){
  const host=useRef<HTMLDivElement>(null)
  const marker=useRef<T.Mesh|null>(null)
  const materials=useRef<T.MeshStandardMaterial[]>([])
  const [message,setMessage]=useState("")
  const latest=useRef({opacity,point})
  latest.current={opacity,point}
  useEffect(()=>{
    marker.current?.position.set(...point)
    for (const m of materials.current) m.opacity=opacity
  },[point,opacity])
  useEffect(()=>{
    const box=host.current!
    let renderer:T.WebGLRenderer
    try { renderer=new T.WebGLRenderer({antialias:true,alpha:true}) }
    catch { setMessage("A WebGL 2 browser is required for 3D surfaces.");return }
    box.appendChild(renderer.domElement)
    renderer.setPixelRatio(Math.min(2,window.devicePixelRatio))
    const scene=new T.Scene()
    const camera=new T.PerspectiveCamera(38,1,0.05,3000)
    camera.up.set(0,0,1)
    camera.position.set(center[0]+30,center[1]-65,center[2]+30)
    const controls=new OrbitControls(camera,renderer.domElement)
    controls.target.set(...center)
    controls.update()
    const light=new T.DirectionalLight(0xffffff,2.4)
    light.position.set(1,-2,3)
    scene.add(light,new T.HemisphereLight(0xffffff,0x617083,1.7))
    const cursor=new T.Mesh(new T.SphereGeometry(.55,16,16),new T.MeshBasicMaterial({color:0xffffff,depthTest:false}))
    marker.current=cursor
    cursor.position.set(...latest.current.point)
    cursor.renderOrder=10
    scene.add(cursor)
    const meshes:T.Mesh[]=[]
    const bounds=new T.Box3()
    let active=true
    setMessage(files.length?"Loading surfaces…":"No surface for this selection")
    const loader=new PLYLoader()
    files.forEach(({url,color})=>loader.load(url,geometry=>{
      if(!active){geometry.dispose();return}
      geometry.computeVertexNormals()
      const material=new T.MeshStandardMaterial({color,transparent:true,opacity:latest.current.opacity,
        side:T.DoubleSide,roughness:.65,depthWrite:false})
      materials.current.push(material)
      const mesh=new T.Mesh(geometry,material)
      meshes.push(mesh)
      scene.add(mesh)
      bounds.expandByObject(mesh)
      const radius=bounds.getBoundingSphere(new T.Sphere()).radius
      const origin=bounds.getCenter(new T.Vector3())
      controls.target.copy(origin)
      camera.position.copy(origin).addScaledVector(new T.Vector3(.5,-1,.4).normalize(),Math.max(7,radius*3.4))
      cursor.scale.setScalar(Math.max(.45,radius/16))
      controls.update()
      setMessage("")
    },undefined,()=>active&&setMessage("Surface unavailable")))
    const resize=new ResizeObserver(()=>{
      const {clientWidth:w,clientHeight:h}=box
      if(!w || !h)return
      camera.aspect=w/h
      camera.updateProjectionMatrix()
      renderer.setSize(w,h)
    })
    resize.observe(box)
    const ray=new T.Raycaster()
    const start=new T.Vector2()
    renderer.domElement.onpointerdown=e=>{start.set(e.clientX,e.clientY)}
    renderer.domElement.onclick=e=>{
      if(start.distanceTo(new T.Vector2(e.clientX,e.clientY))>4)return
      const rect=renderer.domElement.getBoundingClientRect()
      ray.setFromCamera(new T.Vector2((e.clientX-rect.left)/rect.width*2-1,1-(e.clientY-rect.top)/rect.height*2),camera)
      const hit=ray.intersectObjects(meshes)[0]
      if(hit) onPick(hit.point.toArray())
    }
    renderer.setAnimationLoop(()=>renderer.render(scene,camera))
    return ()=>{
      active=false
      resize.disconnect()
      controls.dispose()
      renderer.setAnimationLoop(null)
      for(const m of [...meshes,cursor])m.geometry.dispose()
      cursor.material.dispose()
      materials.current.forEach(m=>m.dispose())
      materials.current=[]
      renderer.dispose()
      renderer.domElement.remove()
    }
  },[files,center,onPick,reset])
  return <div className="surface"><div ref={host} style={{width:"100%",height:"100%"}}/>{message&&<span>{message}</span>}</div>
}
