# GROVEE LIGHT

Repository: [github.com/Theicd/GroVeeLight](https://github.com/Theicd/GroVeeLight)

Lightweight browser chat running **Gemma 3 1B** (`google/gemma-3-1b-it`) locally via WebGPU or WASM — optimized for phones and low-RAM devices.

## Features

- Single local model: **Gemma 3 1B** (`onnx-community/gemma-3-1b-it-ONNX`, q4).
- Text chat only (Gemma 3 1B has no vision encoder).
- Load model weights from Hugging Face (no server inference API).
- Token streaming from a Web Worker.
- WebGPU first, automatic WASM fallback.
- Static hosting (GitHub Pages).

## Tech stack

- React + TypeScript + Vite
- `@huggingface/transformers` (Transformers.js)
- ONNX Runtime Web

## Quick start

```bash
npm install
npm run dev
```

Open: `http://127.0.0.1:4173`

## Production build

```bash
npm run lint
npm run build
```

## Model

- Base: [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it)
- ONNX: `onnx-community/gemma-3-1b-it-ONNX` (~0.9GB q4)
- Constants in `app/src/App.tsx` and `app/src/model.worker.ts`

## GitHub Pages

Live demo (after enabling Pages → GitHub Actions): `https://theicd.github.io/GroVeeLight/`

Push to `main` — CI runs tests, builds with `VITE_BASE=/GroVeeLight/`, and deploys. `sync-docs-folder.yml` also keeps `docs/` in sync for branch-based hosting.
