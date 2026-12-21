import {createRoot} from "react-dom/client"
import {Viewer,type Index} from "../../src/Viewer"
import "./explorer.css"

const root=createRoot(document.getElementById("root")!)
const demo=new URL("./demo/",document.baseURI)
root.render(<main><p>Loading the study maps…</p></main>)
fetch(new URL("index.json",demo))
  .then(response=>{
    if(!response.ok) throw new Error("Study maps unavailable")
    return response.json() as Promise<Index>
  })
  .then(index=>root.render(<Viewer index={index} assetRoot={demo.href}/>))
  .catch(()=>root.render(<main><p>The study maps could not be loaded. Please reload the page.</p></main>))
