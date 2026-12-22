import {createRoot} from "react-dom/client"
import {Component,type ReactNode} from "react"
import {Viewer,type Index} from "./Viewer"

class ViewerBoundary extends Component<{children:ReactNode},{error:string}> {
  state={error:""}
  static getDerivedStateFromError(error:Error){return {error:error.message}}
  render(){
    return this.state.error
      ? <aside>NeuroVision could not render the viewer. {this.state.error}</aside>
      : this.props.children
  }
}

const root=createRoot(document.getElementById("root")!)
root.render(<aside>Loading local MRI review…</aside>)
fetch("/api/cases")
  .then(r=>{if(!r.ok)throw new Error("Case list unavailable");return r.json() as Promise<Index>})
  .then(index=>root.render(<ViewerBoundary><Viewer index={index} assetRoot="/api/assets/"/></ViewerBoundary>))
  .catch(()=>root.render(<aside>Case list unavailable. Start the local NeuroVision server.</aside>))
