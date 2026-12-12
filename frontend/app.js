import { parseSamplingSeed, parseScale } from "./experiment-inputs.js";
import { buildIntervention, buildRequest } from "./request.js";
import { formatConditionSummary, resolvePrecisionDefaults, terminalSummaries } from "./pilot-state.js";

const API_BASE_URL = (import.meta?.env?.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

// TUTORIAL
const fileExtension = ".png"; 
const totalImages = 5;
let currentStep = 1;

const helpBtn = document.getElementById('helpBtn');
const tutorialWrapper = document.getElementById('tutorialWrapper');
const tutorialImg = document.getElementById('tutorialImg');
const stepText = document.getElementById('stepText');
const prevBtn = document.getElementById('prevBtn');
const nextBtn = document.getElementById('nextBtn');

// 1. Core Image Swapping Function
function renderStep() {
  // Dynamically points to "tutorial1.png", "tutorial2.png", etc.
  tutorialImg.src = `img/tutorial/tutorial${currentStep}${fileExtension}`;
  stepText.textContent = `Step ${currentStep} of ${totalImages}`;
  
  // Grey out arrows if at boundaries
  prevBtn.disabled = (currentStep === 1);
  nextBtn.disabled = (currentStep === totalImages);
}

// 2. Toggle Hidden/Unhidden Logic
helpBtn.addEventListener('click', () => {
  if (tutorialWrapper.style.display === 'none' || tutorialWrapper.style.display === '') {
    currentStep = 1; // Always reset to step 1 on open
    renderStep();
    tutorialWrapper.style.display = 'block'; // Unhide
  } else {
    tutorialWrapper.style.display = 'none';  // Hide
  }
});

// 3. Arrow Click Handlers
prevBtn.addEventListener('click', () => {
  if (currentStep > 1) {
    currentStep--;
    renderStep();
  }
});

nextBtn.addEventListener('click', () => {
  if (currentStep < totalImages) {
    currentStep++;
    renderStep();
  }
});

// MODEL OPTION

const modelReset = document.getElementById("model-reset");

const form1 = document.querySelector('#input-prompt-1 .generate-form');
const form2 = document.querySelector('#input-prompt-2 .generate-form');

const max_token1 = form1.querySelector('[name="max-token1"]');
const precision1 = form1.querySelector('[name="precision1"]');
const do_sample1 = form1.querySelector('[name="do-sample1"]');
const temperature1 = form1.querySelector('[name="temperature1"]');
const top_k1 = form1.querySelector('[name="top-k1"]');
const top_p1 = form1.querySelector('[name="top-p1"]');
const repetition_penalty1 = form1.querySelector('[name="repetition-penalty1"]');
const enable_thinking1 = form1.querySelector('[name="enable-thinking1"]');

const max_token2 = form2.querySelector('[name="max-token2"]');
const precision2 = form2.querySelector('[name="precision2"]');
const do_sample2 = form2.querySelector('[name="do-sample2"]');
const temperature2 = form2.querySelector('[name="temperature2"]');
const top_k2 = form2.querySelector('[name="top-k2"]');
const top_p2 = form2.querySelector('[name="top-p2"]');
const repetition_penalty2 = form2.querySelector('[name="repetition-penalty2"]');
const enable_thinking2 = form2.querySelector('[name="enable-thinking2"]');

let defaultPrecisionB = "fp16";
let selectionLocked = false;

function setConditionSummary(condition, precision, kernel, mode, intervention, dtype = null, status = null) {
    document.getElementById(`condition-${condition}-summary`).textContent =
        formatConditionSummary({ precision, kernel, mode, intervention, dtype, status });
}

async function loadCapabilities() {
    try {
        const response = await fetch(`${API_BASE_URL}/capabilities`);
        if (!response.ok) return;
        const capabilities = await response.json();
        const choices = resolvePrecisionDefaults(capabilities, selectionLocked);
        for (const select of [precision1, precision2]) {
            select.querySelector('option[value="int8"]').disabled = !choices.int8Available;
        }
        defaultPrecisionB = choices.defaultB;
        if (choices.promoteB) {
            precision2.value = defaultPrecisionB;
            setConditionSummary("b", precision2.value, null, "pending", null);
        }
    } catch {
        // The FP16 defaults also work with servers that predate capability discovery.
    }
}

// Reset button 1 and 2 creation
const reset1 = document.createElement('button');
reset1.id = 'model-1-reset';
reset1.textContent = 'Reset settings';
reset1.addEventListener('click', function(){
    precision1.value = "fp16";
    form1.querySelector('[name="max-token1"]').value = parseInt(50);
    do_sample1.checked = false;
    resetExperimentFields("a");
    form1.querySelector('[name="temperature1"]').value = parseFloat(0.8);
    form1.querySelector('[name="top-k1"]').value = parseInt(50);
    form1.querySelector('[name="top-p1"]').value = parseFloat(0.95);
    form1.querySelector('[name="repetition-penalty1"]').value = parseFloat(1.1);
    form1.querySelector('[name="enable-thinking1"]').checked = false;

    document.querySelector('#mlp-info-a [name="proportion"]').value = parseFloat(0.65);
    document.querySelector('#mlp-info-a [name="seed"]').value = parseInt(42);

    document.querySelectorAll('.layers1 input').forEach((i)=>{
        i.checked = false;
    });

    document.querySelectorAll('.idxs1 input').forEach((i) => {
        i.checked = false;
    })
    selectInterventionA("attention");
    setConditionSummary("a", precision1.value, null, "pending", null);
})

const reset2 = document.createElement('button');
reset2.id = 'model-2-reset';
reset2.textContent = 'Reset settings';
reset2.addEventListener('click', function(){
    selectionLocked = true;
    precision2.value = defaultPrecisionB;
    form2.querySelector('[name="max-token2"]').value = parseInt(50);
    do_sample2.checked = false;
    resetExperimentFields("b");
    form2.querySelector('[name="temperature2"]').value = parseFloat(0.8);
    form2.querySelector('[name="top-k2"]').value = parseInt(50);
    form2.querySelector('[name="top-p2"]').value = parseFloat(0.95);
    form2.querySelector('[name="repetition-penalty2"]').value = parseFloat(1.1);
    form2.querySelector('[name="enable-thinking2"]').checked = false;

    document.querySelector('#mlp-info-b [name="proportion"]').value = parseFloat(0.65);
    document.querySelector('#mlp-info-b [name="seed"]').value = parseInt(42);

    document.querySelectorAll('.layers2 input').forEach((i)=>{
        i.checked = false;
    });

    document.querySelectorAll('.idxs2 input').forEach((i) => {
        i.checked = false;
    })
    selectInterventionB("attention");
    setConditionSummary("b", precision2.value, null, "pending", null);
})

// Call single button
modelReset.replaceChildren(reset1, reset2);

// Check out of bound inputs
max_token1.addEventListener('input', function(){
    const val = parseInt(max_token1.value);
    if(isNaN(val)) return;
    if(val > 100) max_token1.value = 100;
});
max_token1.addEventListener('change', function(){
    const val = parseInt(max_token1.value);
    if(isNaN(val) || val < 1) max_token1.value = 1;
});

temperature1.addEventListener('input', function(){
    const val = parseFloat(temperature1.value);
    if(isNaN(val)) return;
    if(val > 10) temperature1.value = 10;
});
temperature1.addEventListener('change', function(){
    const val = parseFloat(temperature1.value);
    if(isNaN(val) || val <= 0) temperature1.value = 0.1;
});

top_k1.addEventListener('input', function(){
    const val = parseInt(top_k1.value);
    if(isNaN(val)) return;
    if(val < 0) top_k1.value = 0;
    if(val > 100) top_k1.value = 100;
});

top_p1.addEventListener('input', function(){
    const val = parseFloat(top_p1.value);
    if(isNaN(val)) return;
    if(val < 0) top_p1.value = 0;
    if(val > 1) top_p1.value = 1;
});

repetition_penalty1.addEventListener('input', function(){
    const val = parseFloat(repetition_penalty1.value);
    if(isNaN(val)) return;
    if(val > 50) repetition_penalty1.value = 50;
});
repetition_penalty1.addEventListener('change', function(){
    const val = parseFloat(repetition_penalty1.value);
    if(isNaN(val) || val <= 0) repetition_penalty1.value = 0.1;
});

max_token2.addEventListener('input', function(){
    const val = parseInt(max_token2.value);
    if(isNaN(val)) return;
    if(val > 100) max_token2.value = 100;
});
max_token2.addEventListener('change', function(){
    const val = parseInt(max_token2.value);
    if(isNaN(val) || val < 1) max_token2.value = 1;
});

temperature2.addEventListener('input', function(){
    const val = parseFloat(temperature2.value);
    if(isNaN(val)) return;
    if(val > 10) temperature2.value = 10;
});
temperature2.addEventListener('change', function(){
    const val = parseFloat(temperature2.value);
    if(isNaN(val) || val <= 0) temperature2.value = 0.1;
});

top_k2.addEventListener('input', function(){
    const val = parseInt(top_k2.value);
    if(isNaN(val)) return;
    if(val < 0) top_k2.value = 0;
    if(val > 100) top_k2.value = 100;
});

top_p2.addEventListener('input', function(){
    const val = parseFloat(top_p2.value);
    if(isNaN(val)) return;
    if(val < 0) top_p2.value = 0;
    if(val > 1) top_p2.value = 1;
});

repetition_penalty2.addEventListener('input', function(){
    const val = parseFloat(repetition_penalty2.value);
    if(isNaN(val)) return;
    if(val > 50) repetition_penalty2.value = 50;
});
repetition_penalty2.addEventListener('change', function(){
    const val = parseFloat(repetition_penalty2.value);
    if(isNaN(val) || val <= 0) repetition_penalty2.value = 0.1;
});

precision1.addEventListener('change', function(){
    setConditionSummary("a", precision1.value, null, "pending", null);
});
precision2.addEventListener('change', function(){
    selectionLocked = true;
    setConditionSummary("b", precision2.value, null, "pending", null);
});
setConditionSummary("a", precision1.value, null, "pending", null);
setConditionSummary("b", precision2.value, null, "pending", null);
void loadCapabilities();

// TOGGLE SYSTEM PROMPT
const systemPrompt = document.getElementById('system-prompt');
const systemPromptDisplay = document.getElementById('system-prompt-display');

systemPrompt.addEventListener('click', function(){
    if(systemPromptDisplay.style.display == 'none'){
        systemPromptDisplay.style.display = '';

    }
    else{
        systemPromptDisplay.style.display = 'none';
    }
})


// TOGGLE INTERVENTION VISIBILITY
const interventionToggleA = document.getElementById("intervention-toggle-a");
const interventionVisibilityA = document.querySelector('#intervention-a .generate-form');

// Initialize visibility based on checkbox state
interventionVisibilityA.style.display = interventionToggleA.checked ? "" : "none";

interventionToggleA.addEventListener('change', function(){
    if (!interventionToggleA.checked) {
        clearFieldError(experimentFields.a.attention);
        clearFieldError(experimentFields.a.mlp);
    }
    if (interventionToggleA.checked) {
        interventionVisibilityA.style.display = '';
    } 
    else {
        interventionVisibilityA.style.display = 'none';
    }
})

const interventionToggleB = document.getElementById("intervention-toggle-b");
const interventionVisibilityB = document.querySelector('#intervention-b .generate-form');

// Initialize visibility based on checkbox state
interventionVisibilityB.style.display = interventionToggleB.checked ? "" : "none";

interventionToggleB.addEventListener('change', function(){
    if (!interventionToggleB.checked) {
        clearFieldError(experimentFields.b.attention);
        clearFieldError(experimentFields.b.mlp);
    }
    if (interventionToggleB.checked) {
        interventionVisibilityB.style.display = '';
    } 
    else {
        interventionVisibilityB.style.display = 'none';
    }
})

// TOGGLE MLP AND ATTENTION DISPLAY
const intervention_A_Display = document.getElementById("intervention-display-a");
const attention_A_Display = document.getElementById("attention-info-a");
const mlp_A_Display = document.getElementById("mlp-info-a");

const attention_a = document.getElementById("attention-a");
const mlp_a = document.getElementById("mlp-a");
const attention_noise_a = document.getElementById("attention-noise-a");
const mlp_noise_a = document.getElementById("mlp-noise-a");

const intervention_B_Display = document.getElementById("intervention-display-b");
const attention_B_Display = document.getElementById("attention-info-b");
const mlp_B_Display = document.getElementById("mlp-info-b");

const attention_b = document.getElementById("attention-b");
const mlp_b = document.getElementById("mlp-b");
const attention_noise_b = document.getElementById("attention-noise-b");
const mlp_noise_b = document.getElementById("mlp-noise-b");

//References for scaling and noise controls A
const attention_A_Scale = document.getElementById("attention-scale-controls-a");
const attention_A_Noise = document.getElementById("attention-noise-controls-a");
const mlp_A_Scale = document.getElementById("mlp-scale-controls-a");
const mlp_A_Noise = document.getElementById("mlp-noise-controls-a");

//References for scaling and noise controls B
const attention_B_Scale = document.getElementById("attention-scale-controls-b");
const attention_B_Noise = document.getElementById("attention-noise-controls-b");
const mlp_B_Scale = document.getElementById("mlp-scale-controls-b");
const mlp_B_Noise = document.getElementById("mlp-noise-controls-b");

// Hides mlpDisplay
mlp_A_Display.style.display = 'none';
mlp_B_Display.style.display = 'none';

// Hide noise controls by default
attention_A_Noise.style.display = 'none';
mlp_A_Noise.style.display = 'none';

attention_B_Noise.style.display = 'none';
mlp_B_Noise.style.display = 'none';

// Toggle
let type_A = "attention";
let type_B = "attention";

// Pre select attention
attention_a.style.backgroundColor = "black";
attention_a.style.color = "#dcdad4";

attention_b.style.backgroundColor = "black";
attention_b.style.color = "#dcdad4";

// A-side intervention selection helper
function selectInterventionA(type) {
    type_A = type;

    console.log("Selected intervention:", type_A);

    // Button highlighting
    const buttons = [
        [attention_a, "attention"],
        [mlp_a, "mlp"],
        [attention_noise_a, "attention_noise"],
        [mlp_noise_a, "mlp_noise"]
    ];

    for (const [button, buttonType] of buttons) {
        const selected = type_A === buttonType;

        button.style.backgroundColor = selected ? "black" : "";
        button.style.color = selected ? "#dcdad4" : "black";
    }

    // Determine target and mechanism
    const isAttention = type_A === "attention"
                     || type_A === "attention_noise";

    const isNoise = type_A === "attention_noise"
                 || type_A === "mlp_noise";

    console.log("isAttention:", isAttention, "isNoise:", isNoise);

    // Toggle target panels
    attention_A_Display.style.display = isAttention ? "" : "none";
    mlp_A_Display.style.display = isAttention ? "none" : "";

    // Toggle mechanism-specific controls
    attention_A_Scale.style.display = isNoise ? "none" : "";
    attention_A_Noise.style.display = isNoise ? "" : "none";

    mlp_A_Scale.style.display = isNoise ? "none" : "";
    mlp_A_Noise.style.display = isNoise ? "" : "none";

    // Clear validation errors for inactive scaling inputs
    if (type_A !== "attention") {
        clearFieldError(experimentFields.a.attention);
    }

    if (type_A !== "mlp") {
        clearFieldError(experimentFields.a.mlp);
    }
}

//A-side event listeners
attention_a.addEventListener('click', function(){
    selectInterventionA("attention");
});

mlp_a.addEventListener('click', function(){
    selectInterventionA("mlp");
});

attention_noise_a.addEventListener('click', function(){
    selectInterventionA("attention_noise");
});

mlp_noise_a.addEventListener('click', function(){
    selectInterventionA("mlp_noise");
});

// B-side intervention selection helper
function selectInterventionB(type) {
    type_B = type;

    console.log("Selected intervention:", type_B);

    // Button highlighting
    const buttons = [
        [attention_b, "attention"],
        [mlp_b, "mlp"],
        [attention_noise_b, "attention_noise"],
        [mlp_noise_b, "mlp_noise"]
    ];

    for (const [button, buttonType] of buttons) {
        const selected = type_B === buttonType;

        button.style.backgroundColor = selected ? "black" : "";
        button.style.color = selected ? "#dcdad4" : "black";
    }

    // Determine target and mechanism
    const isAttention = type_B === "attention"
                     || type_B === "attention_noise";

    const isNoise = type_B === "attention_noise"
                 || type_B === "mlp_noise";

    console.log("isAttention:", isAttention, "isNoise:", isNoise);

    // Toggle target panels
    attention_B_Display.style.display = isAttention ? "" : "none";
    mlp_B_Display.style.display = isAttention ? "none" : "";

    // Toggle mechanism-specific controls
    attention_B_Scale.style.display = isNoise ? "none" : "";
    attention_B_Noise.style.display = isNoise ? "" : "none";

    mlp_B_Scale.style.display = isNoise ? "none" : "";
    mlp_B_Noise.style.display = isNoise ? "" : "none";

    // Clear validation errors for inactive scaling inputs
    if (type_B !== "attention") {
        clearFieldError(experimentFields.b.attention);
    }

    if (type_B !== "mlp") {
        clearFieldError(experimentFields.b.mlp);
    }
}

//B-side event listeners
attention_b.addEventListener('click', function(){
    selectInterventionB("attention");
});

mlp_b.addEventListener('click', function(){
    selectInterventionB("mlp");
});

attention_noise_b.addEventListener('click', function(){
    selectInterventionB("attention_noise");
});

mlp_noise_b.addEventListener('click', function(){
    selectInterventionB("mlp_noise");
});

const experimentFields = Object.fromEntries(["a", "b"].map((condition, index) => [
    condition,
    {
        seed: document.getElementById(`sampling-seed-${index + 1}`),
        attention: document.getElementById(`attention-scale-${condition}`),
        mlp: document.getElementById(`mlp-scale-${condition}`),
    },
]));

function setFieldError(input, message) {
    const error = document.getElementById(`${input.id}-error`);
    error.textContent = message;
    error.hidden = !message;
    if (message) input.setAttribute("aria-invalid", "true");
    else input.removeAttribute("aria-invalid");
}

function clearFieldError(input) {
    setFieldError(input, "");
}

function resetExperimentFields(condition) {
    const { seed, attention, mlp } = experimentFields[condition];
    seed.value = "";
    seed.disabled = true;
    attention.value = mlp.value = "0";
    [seed, attention, mlp].forEach(clearFieldError);

    // Reset noise parameters
    for (const id of [
        `attention-sigma-${condition}`,
        `attention-noise-seed-${condition}`,
        `mlp-sigma-${condition}`,
    ]) {
        const input = document.getElementById(id);
        input.value = input.defaultValue;
    }
}

for (const [condition, checkbox] of [["a", do_sample1], ["b", do_sample2]]) {
    const fields = experimentFields[condition];
    checkbox.addEventListener("change", () => {
        fields.seed.disabled = !checkbox.checked;
        if (!checkbox.checked) clearFieldError(fields.seed);
    });
    for (const input of Object.values(fields)) {
        input.addEventListener("input", () => clearFieldError(input));
    }
}

for (const form of document.querySelectorAll(".generate-form")) {
    form.addEventListener("submit", event => event.preventDefault());
}

// RUN COMPARISON
const run = document.getElementById("run");

// Loading screen
let loadingTimer;

// Indicators for when to stop/start loading animation on each condition
const loadingConditions = {
    a: false,
    b: false
};

// DISPLAY INFO FUNCTIONS

// Returns the numbers of the ticked boxes in a group
// e.g. readChecked("layers1", "layer") gives [0, 2, 4]
function readChecked(className, prefix) {
    const numbers = [];
    const boxes = document.querySelectorAll("." + className + " input");

    boxes.forEach(function (box) {
        if (box.checked) {
            numbers.push(parseInt(box.name.replace(prefix, "")));
        }
    });

    return numbers;
}

// Returns the info for configuration 1 or 2 depending on n
function readGeneration(form, n) {
    return {
        max_new_tokens: parseInt(form.querySelector(`[name="max-token${n}"]`).value),
        do_sample: form.querySelector(`[name="do-sample${n}"]`).checked,
        temperature: parseFloat(form.querySelector(`[name="temperature${n}"]`).value),
        top_k: parseInt(form.querySelector(`[name="top-k${n}"]`).value),
        top_p: parseFloat(form.querySelector(`[name="top-p${n}"]`).value),
        repetition_penalty: parseFloat(form.querySelector(`[name="repetition-penalty${n}"]`).value),
        enable_thinking: form.querySelector(`[name="enable-thinking${n}"]`).checked
    };
}

// Reads one intervention box. Returns null when its toggle is off
function readIntervention(type, layerClass, headClass, mlpId, scale, condition) {
    const box = document.getElementById(mlpId);

    const parameters = {
        type,
        layers: readChecked(layerClass, "layer"),
        headIdxs: readChecked(headClass, "head-idxs"),
        proportion: parseFloat(box.querySelector('[name="proportion"]').value),
        selectionSeed: parseInt(box.querySelector('[name="seed"]').value),
        scale,
    };

    if (type === "attention_noise") {
        parameters.sigma = document.getElementById(`attention-sigma-${condition}`).valueAsNumber;
        parameters.noiseSeed = document.getElementById(`attention-noise-seed-${condition}`).valueAsNumber;
    }

    if (type === "mlp_noise") {
        parameters.sigma = document.getElementById(`mlp-sigma-${condition}`).valueAsNumber;
    }

    return buildIntervention(parameters);
}

// RUN FUNCTIONS
function startLoading() {
    const text1 = document.getElementById("model-1-text");
    const text2 = document.getElementById("model-2-text");
    let dots = 0;

    loadingConditions.a = true;
    loadingConditions.b = true;

    document.body.style.cursor = "wait";   // spinning cursor
    run.style.cursor = "wait";             // the button has its own cursor, so set it too
    text1.textContent = text2.textContent = "Generating";

    loadingTimer = setInterval(function () {
        dots = (dots + 1) % 4;                       // 0, 1, 2, 3, 0, ...
        const message = "Generating" + ".".repeat(dots);

        if (loadingConditions.a) {
            text1.textContent = message;
        }

        if (loadingConditions.b) {
            text2.textContent = message;
        }
    }, 400);
}

function stopLoading() {
    clearInterval(loadingTimer);           // stop the animation
    document.body.style.cursor = "";       // back to normal
    run.style.cursor = "";
}

run.addEventListener("click", async function(){
    const values = {};
    for (const [condition, sample, intervention, type] of [
        ["a", do_sample1, interventionToggleA, type_A],
        ["b", do_sample2, interventionToggleB, type_B],
    ]) {
        const fields = experimentFields[condition];
        values[condition] = {};
        for (const [key, active, input, parse] of [
            ["seed", sample.checked, fields.seed, parseSamplingSeed],
            ["scale", intervention.checked, fields[type], parseScale],
        ]) {
            // Noise interventions do not have a scale field
            if (key === "scale" && (
                type === "attention_noise" || type === "mlp_noise"
            )) {
                continue;
            }

            const result = active ? parse(input.value) : {};
            setFieldError(input, result.error ?? "");
            values[condition][key] = result.value;
        }
    }

    const firstInvalid = document.querySelector('.generate-form input[aria-invalid="true"]');
    if (firstInvalid) {
        firstInvalid.focus();
        return;
    }
    selectionLocked = true;
    // Preparing values
    const promptInput = document.getElementById('prompt-input');

    // Is the system prompt panel showing? (it also shows Intervention A)
    const systemOn = systemPromptDisplay.style.display !== 'none';

    // ----- Model 1 (A) -----
    const generationA = readGeneration(form1, 1);
    if (values.a.seed !== undefined) generationA.seed = values.a.seed;
    let systemPromptA = null;
    let interventionA = null;

    if (systemOn) {
        systemPromptA = document.getElementById('system-prompt1').value;
    }

    if (interventionToggleA.checked) {
    interventionA = readIntervention(
        type_A, "layers1", "idxs1", "mlp-info-a", values.a.scale, "a"
        );
    }

    // ----- Model 2 (B) -----
    const generationB = readGeneration(form2, 2);
    if (values.b.seed !== undefined) generationB.seed = values.b.seed;
    let systemPromptB = null;
    let interventionB = null;

    if (systemOn) {
        systemPromptB = document.getElementById('system-prompt2').value;
    }

    if (interventionToggleB.checked) {
    interventionB = readIntervention(
        type_B, "layers2", "idxs2", "mlp-info-b", values.b.scale, "b"
     );
    }

    // ----- Put it all together -----
    const selectedPrecision = {
        a: precision1.value,
        b: precision2.value,
    };
    const activeInterventions = {
        a: interventionA,
        b: interventionB,
    };
    setConditionSummary("a", selectedPrecision.a, null, "running", interventionA);
    setConditionSummary("b", selectedPrecision.b, null, "running", interventionB);

    const submit = buildRequest(
        promptInput.value,
        { generation: generationA, systemPrompt: systemPromptA, intervention: interventionA, precision: selectedPrecision.a },
        { generation: generationB, systemPrompt: systemPromptB, intervention: interventionB, precision: selectedPrecision.b }
    );
    console.log(submit);

    run.disabled = true; 

    // Clear previous generation outputs
    document.getElementById("model-1-text").textContent = "";
    document.getElementById("model-2-text").textContent = "";

    // Clear previous metrics
    for (const condition of ["a", "b"]) {
    document.getElementById(`condition-${condition}-latency`).textContent = "—";
    document.getElementById(`condition-${condition}-tokens`).textContent = "—";
    document.getElementById(`condition-${condition}-token-per-second`).textContent = "—";
    }

    // Object for tracking completion state.
    // Needed to decide where to display errors if they occur.
    const completedConditions = {
        a: false,
        b: false
    };

    function finishSummaries(status, condition, skipB) {
        for (const [key, terminal] of Object.entries(terminalSummaries(
            completedConditions, status, condition, skipB
        ))) {
            setConditionSummary(key, selectedPrecision[key], null, null, activeInterventions[key], null, terminal);
        }
    }

    //Loading icon
    startLoading();

    // Reader for the incoming HTTP response stream
    let reader;

    //Submit generation request and consume streamed response
    try {
            const response = await fetch(`${API_BASE_URL}/generate/stream`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(submit)
        });

        if (!response.ok) {
            finishSummaries("error");
            const data = await response.json().catch(() => null);
            const detail = data?.detail;
            const message = detail ? "Error: " + JSON.stringify(detail) : `Error: HTTP ${response.status}`;
            document.getElementById("model-1-text").textContent = message;
            document.getElementById("model-2-text").textContent = message;
            return;
        }

        // Stream consumption logic
        reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { done, value } = await reader.read();

            if (done) {
                break;
            }

            buffer += decoder.decode(value, { stream: true });

            const lines = buffer.split("\n");
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.trim()) {
                    continue;
                }
                const event = JSON.parse(line);
                if (event.type === "chunk") {
                    const elementId = event.condition === "a"
                        ? "model-1-text"
                        : "model-2-text";
                    
                    const element = document.getElementById(elementId);

                    if (loadingConditions[event.condition]) {
                        loadingConditions[event.condition] = false;
                        element.textContent = "";
                    }

                    element.textContent += event.text;
                }
                else if (event.type === "success") {
                    // Handle edge case where generation may have ended successfully,
                    // but with no text generated, and disable loading state manually.
                    if (loadingConditions[event.condition]) {
                        loadingConditions[event.condition] = false;

                        const elementId = event.condition === "a"
                            ? "model-1-text"
                            : "model-2-text";

                        document.getElementById(elementId).textContent = "";
                    }

                    // Populate metrics and drive summary banner from what the server actually ran
                    document.getElementById(`condition-${event.condition}-latency`).textContent =
                        Math.round(event.latency_ms) + " ms";
                    document.getElementById(`condition-${event.condition}-tokens`).textContent =
                        event.num_generated_tokens;
                    document.getElementById(`condition-${event.condition}-token-per-second`).textContent =
                        event.tokens_per_second.toFixed(2);
                    setConditionSummary(
                        event.condition,
                        event.precision ?? selectedPrecision[event.condition],
                        event.kernel ?? null,
                        event.execution_mode ?? null,
                        activeInterventions[event.condition],
                        event.dtype
                    );

                    completedConditions[event.condition] = true;
                }
                else if (event.type === "error") {
                    const skipB = event.error_type === "runtime_error" && event.condition === "a";
                    finishSummaries("error", event.condition, skipB);
                    const elementId = event.condition === "a"
                        ? "model-1-text"
                        : "model-2-text";

                    const element = document.getElementById(elementId);

                    if (loadingConditions[event.condition]) {
                        element.textContent = "";
                    }

                    loadingConditions[event.condition] = false;

                    element.textContent += "\nError: " + event.message;

                    // Handle the case where a runtime error in condition A
                    // prevents condition B from running. We need to stop its
                    // loading state manually.
                    if (skipB) {
                        loadingConditions.b = false;

                        document.getElementById("model-2-text").textContent =
                            "Generation skipped due to an error in condition A.";

                        completedConditions.b = true;
                    }

                    completedConditions[event.condition] = true;
                }
            }
        }

        buffer += decoder.decode();

        if (buffer.trim()) {
            throw new Error("Incomplete NDJSON response.");
        }

        //handles cases where the stream terminates between two valid JSON events
        // without sending the expected terminal events
        if (!completedConditions.a || !completedConditions.b) {
            throw new Error("Stream ended before the experiment completed.");
        }    
    } catch (error) {
        finishSummaries("interrupted");
        console.error(error);

        for (const condition of ["a", "b"]) {
            if (completedConditions[condition]) {
                continue;
            }

            const elementId = condition === "a"
                ? "model-1-text"
                : "model-2-text";

            const element = document.getElementById(elementId);

            if (loadingConditions[condition]) {
                element.textContent = "";
            }

            loadingConditions[condition] = false;
            element.textContent += "\nError: Generation request interrupted.";
        }
        // If frontend abandons consumption because of a parsing or rendering error, 
        // request cancellation of the underlying stream.
        if (reader) {
            try {
                await reader.cancel();
            } catch (cancelError) {
                console.error(cancelError);
            }
        }
    } finally {
        if (reader) {
            reader.releaseLock();
        }

        stopLoading();
        run.disabled = false;  
    }
})

