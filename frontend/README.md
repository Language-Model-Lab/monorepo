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

From the repository root:

```bash
uv run --locked --all-packages --all-groups python -m uvicorn kernel_backend.api:app
```

### 3. Start the frontend

In a separate terminal, from the `frontend/` directory:

```bash
npm run dev
```

Open the URL displayed in the terminal.
Vite uses port 5173 by default. If the frontend is served from a different port, update the allowed CORS origins in the backend's api.py accordingly and restart the backend.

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