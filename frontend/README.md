# Frontend

The browser interface allows users to type a prompt, set up two model configurations side by side, optionally add an intervention, send everything to the backend, and compare the two generated answers.

The frontend is written in HTML, CSS, and JavaScript, and uses Vite for development and production builds.

## Files

| File | Description |
|---|---|
| `index.html` | Page structure, configuration forms, intervention controls, and result panels. |
| `style.css` | Layout, styling, buttons, forms, and tooltips. |
| `app.js` | Interface behavior and communication with the backend. |
| `img/tutorial/` | Tutorial images. |
| `package.json` | Frontend dependencies and npm scripts. |
| `package-lock.json` | Locked dependency versions for reproducible installations. |

## Frontend functionality

- Reads and validates configuration and intervention inputs.
- Constructs JSON requests and sends them to the backend via `POST /generate/stream` for streamed output. For block-like output use `POST /generate`.
- Displays generated responses, latency, and token statistics.
- Manages interface controls, loading indicators, error messages, and the interactive tutorial.

## Running locally

Node.js and npm are required.

### 1. Install frontend dependencies

From the repository root:

```bash
cd frontend
npm ci
```

Repeat this step when the frontend dependencies change.

### 2. Start the backend

From the repository root, use this command for standard startup:

```bash
uv run --locked --all-packages --all-groups python -m uvicorn kernel_backend.api:app
```

Set these environment variables for the desired launch profile. Both pilot
profiles require a CUDA GPU that supports `cuda_v1`.

| Profile | `KERNEL_BACKEND_INT8_PILOT` | `KERNEL_BACKEND_GRAPH_PILOT` |
| --- | --- | --- |
| Standard startup | Unset | Unset |
| Matched eager baseline | `1` | Unset |
| Graph pilot | `1` | `1` |

Use the matched eager baseline for comparisons with the same pinned FP16 and
INT8 models. Each result shows the actual dtype, kernel, and execution mode.

### 3. Start the frontend

In a separate terminal, from the `frontend/` directory (Node.js `^22.12.0`, `^24.0.0`, or `>=26.0.0` is required by Vitest):

```bash
npm run dev
```

Open the URL displayed in the terminal.
The page starts with FP16 selections. If the API reports INT8 availability,
it enables the INT8 controls and uses INT8 as the Condition B reset default.
Sampling seed is optional and separate from the MLP unit selection seed.
A sampling seed supports repeatable runs on the same execution path and device.
Intervention scales range from -100 to 100. A scale of 0 ablates selected
components and 1 leaves them unchanged.

Vite uses port 5173 by default. When serving the frontend from another origin or connecting to a remote backend, set `VITE_API_URL` for the frontend build/dev server and `KERNEL_BACKEND_CORS_ORIGINS` on the backend.

## Testing

Run the frontend tests from the `frontend/` directory:

```bash
npm test
```

## Production build

To generate an optimized production build:

```bash
npm run build
```

The generated files are placed in `dist/`. This step is optional and not required for local development.