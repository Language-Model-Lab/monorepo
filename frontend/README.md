# Frontend

The browser interface for Pre Trained Fast Lab. It lets you type a prompt, set up two model configurations side by side, optionally add an intervention (attention or MLP), send everything to the backend, and compare the two generated answers.

It is plain HTML, CSS, and JavaScript. There is no build step.

## Extensions needed

VSCode has a live server extension that needs to be downloaded

## Files

|File            |          What it is
|                |
|`index.html`    | 	  The page itself. It holds the prompt box, the two configuration forms, the intervention panels, the result boxes, and 
|                |     the stats. It also loads style.css, app.js, and the D3.js library.
|                |
|`style.css`     |     All the styling: layout, colors, buttons, forms, tooltips, and the tutorial.
|                |
|`app.js`        |     All the page behavior (see below).
|                |
|`img/tutorial/` |     The five images shown in the step-by-step tutorial (tutorial1.png to tutorial5.png).

## What app.js do

- Reads the inputs from the configuration forms and the intervention panels (attention heads, MLP proportion and seed, layers).

- Builds the JSON request and sends it to the backend with POST /generate.

- Shows the results: the two generated texts, plus latency and token stats.

- Handles the interface: Single/Double Model switch, Reset buttons, the system prompt toggle, the intervention toggles, input limits, the   loading animation, error messages, and the tutorial slideshow.

## How the files work together

`index.html` is the page. The browser loads `style.css` to style it and `app.js` to make it work. When you click Run Comparison, `app.js` collects what you entered, sends it to the backend at `http://127.0.0.1:8000/generate`, and writes the answers back into the result boxes on the page.

## Run it

First time (Only once and never needed again):

run 
``` bash
cd monorepo
cd frontend
npm install
```

1, Start the backend from the repository root by pasting this into terminal:

```bash
uv run --locked --all-packages --all-groups python -m uvicorn kernel_backend.api:app
```

2, Move into frontend file

```bash
cd frontend
```

3, Run Vite to copy and paste local host onto your chosen browser:

```bash
npm run dev
```
