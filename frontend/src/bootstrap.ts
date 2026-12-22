import("./main").catch((error: unknown) => {
  const root = document.getElementById("root")
  if (root) root.textContent = `NeuroVision could not start: ${String(error)}`
  console.error("NeuroVision startup failed", error)
})
