# Publish the interactive viewer

The explorer is a static website built from `frontend/explorer`. It displays
precomputed study group maps and scan-level summary metrics. Individual scans,
predictions and model weights stay outside the public repository. Candidate
registrations have no independent landmark approval.

## Publish with Cloudflare Pages

1. Push the NeuroVision repository to GitHub. Include the `frontend/explorer`
   directory and the other files listed in the repository copy. Keep the
   existing portfolio repository and Cloudflare project unchanged.
2. In the Cloudflare dashboard, open **Workers & Pages** and create a new
   application. Choose **Pages** and connect an existing Git repository.
3. Authorise GitHub if prompted. Select the NeuroVision repository and start
   the setup. Use the branch you pushed to GitHub, usually `main`.
4. Set the build options shown below. Leave the root directory at the
   repository root. Choose **None** for the framework preset if asked.

   | Setting | Value |
   | --- | --- |
   | Build command | `npm --prefix frontend ci && npm --prefix frontend run explorer:build` |
   | Build output directory | `frontend/explorer-dist` |
   | Node.js version | `24.15.0` |

5. Select **Save and Deploy**. Cloudflare will show the public HTTPS address
   for this new Pages project. Open it to check the MRI planes and 3D surface.
6. Add that address to the GitHub README. In GitHub, edit `README.md` and
   replace the link between `viewer-link:start` and `viewer-link:end` with
   `[Open the interactive MRI viewer](https://your-project.pages.dev/)`,
   using the actual address from Cloudflare. Commit the change. The link can
   also be added under the repository's **About → Website** field.

Cloudflare creates a separate project and address for this viewer. No change
to the existing portfolio or its custom domain is needed. Future pushes to the
production branch rebuild the explorer automatically.

## Preview locally

Install Node.js 24 and run these commands from the repository root.

```powershell
npm --prefix frontend ci
npm --prefix frontend run explorer:dev
```

Open the address printed in the terminal. The browser needs WebGL for the
MRI and 3D views. Press `Ctrl+C` to stop the server.

To link the deployed viewer from a local checkout, run the command below with
the actual address, then commit and push `README.md`.

```powershell
python -m scripts.set_viewer_url "https://your-project.pages.dev/"
```

See the [Cloudflare Pages Git integration guide](https://developers.cloudflare.com/pages/get-started/git-integration/)
for the current dashboard instructions.

## Rebuild the group maps

With the private evaluated `runs/real/final01` run, its bound dataset and the
local atlas available, generate maps into a new directory.

```powershell
.\.venv\Scripts\python.exe -m scripts.build_viewer_aggregates --out dist/group-maps
```

The command requires the saved registration transforms and evaluation records.
Review the provenance and the intended public contents before replacing
`frontend/explorer/public/demo` with the generated group maps.
