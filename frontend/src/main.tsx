import {createRoot} from "react-dom/client"
import {Viewer,type Index} from "./Viewer"

const root=createRoot(document.getElementById("root")!)
root.render(<aside>Loading local MRI review…</aside>)
fetch("/api/cases")
  .then(r=>{if(!r.ok)throw new Error("Case list unavailable");return r.json() as Promise<Index>})
  .then(index=>root.render(<Viewer index={index} assetRoot="/api/assets/"/>))
  .catch(()=>root.render(<aside>Case list unavailable. Start the local NeuroVision server.</aside>))
