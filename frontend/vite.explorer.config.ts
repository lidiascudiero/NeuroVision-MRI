import {fileURLToPath} from "node:url"
import {defineConfig} from "vite"

export default defineConfig({
  root:fileURLToPath(new URL("./explorer",import.meta.url)),
  base:"./",
  build:{
    outDir:"../explorer-dist",
    emptyOutDir:true,
    chunkSizeWarningLimit:1700,
  },
})
