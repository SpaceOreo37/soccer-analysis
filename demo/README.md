# Static demo site (read-only)

A single page that shows the M7 results: a short compressed camera clip with the radar beside it,
the team charts, and the Team report with working ▶ time buttons. It is **static files only**: no
uploads, no processing, no backend, no requests to anything (the page's Content-Security-Policy
has `connect-src 'none'`). Match: SoccerTrack v2 test match M7 (CC BY 4.0, credited on the page).

This folder holds only the page template (`index.html`, `demo.js`, `demo.css`, `vercel.json`).
The media and data are made by a script into `outputs/demo-site/` (gitignored), because videos
never go in git (the pre-commit hook blocks them).

## 1. Build (Mac, about 20 s)
```bash
uv run python scripts/build_demo.py
```
It needs `outputs/analyses/M7-full-128057/` (the analysis) and `data/clips/128057_30s.mp4` (the
first 29 s of the M7 video). It prints the file list (about 6 MB) and runs a privacy check (home
paths, values from `configs/local.toml`, private IPs, emails); if that fails, nothing is left to deploy.

## 2. Look at it locally
Double-click `outputs/demo-site/index.html` (it works straight from the file, no server).
Don't use `python -m http.server` for this: it can't serve parts of a video, so seeking breaks.

## 3. Deploy to Vercel (by hand; needs a free Vercel account)
The Vercel CLI (npm package `vercel`, Apache-2.0) uploads the built folder as-is; there is no build
step on Vercel's side. From the repo root:
```bash
npx vercel deploy outputs/demo-site          # first time: log in, "Set up and deploy?" yes,
                                             # new project, any name; keep the detected settings
npx vercel deploy outputs/demo-site --prod   # the public address, <project-name>.vercel.app
```
- The first command gives a **preview** link. By default Vercel only lets people logged into your
  Vercel account open previews; the `--prod` address is the public one.
- The CLI saves the project link in `outputs/demo-site/.vercel/` (the build script keeps it on rebuilds).
- To update: rebuild, then run the `--prod` command again. To take it down: delete the project in
  Vercel's dashboard (Settings → Delete Project).
- Why not "Import Git repository" on Vercel: the videos aren't in git, so the site would be broken.
