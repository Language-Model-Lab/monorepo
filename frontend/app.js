import { buildIntervention, buildRequest } from "./request.js";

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
const do_sample1 = form1.querySelector('[name="do-sample1"]');
const temperature1 = form1.querySelector('[name="temperature1"]');
const top_k1 = form1.querySelector('[name="top-k1"]');
const top_p1 = form1.querySelector('[name="top-p1"]');
const repetition_penalty1 = form1.querySelector('[name="repetition-penalty1"]');
const enable_thinking1 = form1.querySelector('[name="enable-thinking1"]');

const max_token2 = form2.querySelector('[name="max-token2"]');
const do_sample2 = form2.querySelector('[name="do-sample2"]');
const temperature2 = form2.querySelector('[name="temperature2"]');
const top_k2 = form2.querySelector('[name="top-k2"]');
const top_p2 = form2.querySelector('[name="top-p2"]');
const repetition_penalty2 = form2.querySelector('[name="repetition-penalty2"]');
const enable_thinking2 = form2.querySelector('[name="enable-thinking2"]');

const default_layer = [0,2,4,6,8,10,12,14]; 

// Reset button 1 and 2 creation
const reset1 = document.createElement('button');
reset1.id = 'model-1-reset';
reset1.textContent = 'Reset this model';
reset1.addEventListener('click', function(){
    form1.querySelector('[name="max-token1"]').value = parseInt(50);
    form1.querySelector('[name="do-sample1"]').checked = false;
    form1.querySelector('[name="temperature1"]').value = parseFloat(0.8);
    form1.querySelector('[name="top-k1"]').value = parseInt(50);
    form1.querySelector('[name="top-p1"]').value = parseFloat(0.95);
    form1.querySelector('[name="repetition-penalty1"]').value = parseFloat(1.1);
    form1.querySelector('[name="enable-thinking1"]').checked = false;

    document.querySelector('#mlp-info-a [name="proportion"]').value = parseFloat(0.65);
    document.querySelector('#mlp-info-a [name="seed"]').value = parseInt(42);

    document.querySelectorAll('.layers1 input').forEach((i)=>{
        if(default_layer.includes(parseInt(i.name.slice(5)))){
            i.checked = true;
        }
        else{
            i.checked = false;
        }
    })

    document.querySelectorAll('.idxs1 input').forEach((i) => {
        i.checked = true;
    })
})

const reset2 = document.createElement('button');
reset2.id = 'model-2-reset';
reset2.textContent = 'Reset this model';
reset2.addEventListener('click', function(){
    form2.querySelector('[name="max-token2"]').value = parseInt(50);
    form2.querySelector('[name="do-sample2"]').checked = false;
    form2.querySelector('[name="temperature2"]').value = parseFloat(0.8);
    form2.querySelector('[name="top-k2"]').value = parseInt(50);
    form2.querySelector('[name="top-p2"]').value = parseFloat(0.95);
    form2.querySelector('[name="repetition-penalty2"]').value = parseFloat(1.1);
    form2.querySelector('[name="enable-thinking2"]').checked = false;

    document.querySelector('#mlp-info-b [name="proportion"]').value = parseFloat(0.65);
    document.querySelector('#mlp-info-b [name="seed"]').value = parseInt(42);

    document.querySelectorAll('.layers2 input').forEach((i)=>{
        if(default_layer.includes(parseInt(i.name.slice(5)))){
            i.checked = true;
        }
        else{
            i.checked = false;
        }
    })

    document.querySelectorAll('.idxs2 input').forEach((i) => {
        i.checked = true;
    })
})

// Call single button
modelReset.replaceChildren(reset1, reset2);

// Check out of bound inputs
max_token1.addEventListener('input', function(){
    const val = parseInt(max_token1.value);
    if(isNaN(val)) return;
    if(val < 0) max_token1.value = 0;
    if(val > 100) max_token1.value = 100;
});

temperature1.addEventListener('input', function(){
    const val = parseFloat(temperature1.value);
    if(isNaN(val)) return;
    if(val < 0) temperature1.value = 0;
    if(val > 10) temperature1.value = 10;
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
    if(val > 50) top_p1.value = 50;
})

repetition_penalty1.addEventListener('input', function(){
    const val = parseFloat(repetition_penalty1.value);
    if(isNaN(val)) return;
    if(val < 0) repetition_penalty1.value = 0;
    if(val > 1) repetition_penalty1.value = 1;
})

max_token2.addEventListener('input', function(){
    const val = parseInt(max_token2.value);
    if(isNaN(val)) return;
    if(val < 0) max_token2.value = 0;
    if(val > 100) max_token2.value = 100;
});

temperature2.addEventListener('input', function(){
    const val = parseFloat(temperature2.value);
    if(isNaN(val)) return;
    if(val < 0) temperature2.value = 0;
    if(val > 10) temperature2.value = 10;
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
})

repetition_penalty2.addEventListener('input', function(){
    const val = parseFloat(repetition_penalty2.value);
    if(isNaN(val)) return;
    if(val < 0) repetition_penalty2.value = 0;
    if(val > 50) repetition_penalty2.value = 50;
})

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


// TOGGLE INTERVENTION VISABILITY
const interventionToggleA = document.getElementById("intervention-toggle-a");
const interventionVisibilityA = document.querySelector('#intervention-a .generate-form');
interventionToggleA.addEventListener('change', function(){
    if (interventionToggleA.checked) {
        interventionVisibilityA.style.display = '';
    } 
    else {
        interventionVisibilityA.style.display = 'none';
    }
})

const interventionToggleB = document.getElementById("intervention-toggle-b");
const interventionVisibilityB = document.querySelector('#intervention-b .generate-form');
interventionToggleB.addEventListener('change', function(){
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

const intervention_B_Display = document.getElementById("intervention-display-b");
const attention_B_Display = document.getElementById("attention-info-b");
const mlp_B_Display = document.getElementById("mlp-info-b");

const attention_b = document.getElementById("attention-b");
const mlp_b = document.getElementById("mlp-b");

// Hides mlpDisplay
mlp_A_Display.style.display = 'none';
mlp_B_Display.style.display = 'none';

// Toggle
let type_A = "attention";
let type_B = "attention";

// Pre select attention
attention_a.style.backgroundColor = "black";
attention_a.style.color = "#dcdad4";

attention_b.style.backgroundColor = "black";
attention_b.style.color = "#dcdad4";

attention_a.addEventListener('click', function(){
    attention_a.style.backgroundColor = "black";
    attention_a.style.color = "#dcdad4";
    mlp_a.style.backgroundColor = "";
    mlp_a.style.color = "black";
    type_A = "attention";
    mlp_A_Display.style.display = "none";
    attention_A_Display.style.display = "";
})

mlp_a.addEventListener('click', function(){
    mlp_a.style.backgroundColor = "black";
    mlp_a.style.color = "#dcdad4";
    attention_a.style.backgroundColor = "#dcdad4";
    attention_a.style.color = "black";
    type_A = "mlp";
    mlp_A_Display.style.display = "";
    attention_A_Display.style.display = "none";
})

attention_b.addEventListener('click', function(){
    attention_b.style.backgroundColor = "black";
    attention_b.style.color = "#dcdad4";
    mlp_b.style.backgroundColor = "";
    mlp_b.style.color = "black";
    type_B = "attention";
    mlp_B_Display.style.display = "none";
    attention_B_Display.style.display = "";
})

mlp_b.addEventListener('click', function(){
    mlp_b.style.backgroundColor = "black";
    mlp_b.style.color = "#dcdad4";
    attention_b.style.backgroundColor = "#dcdad4";
    attention_b.style.color = "black";
    type_B = "mlp";
    mlp_B_Display.style.display = "";
    attention_B_Display.style.display = "none";
})

// RUN COMPARISON
const run = document.getElementById("run");

// Loading screen
let loadingTimer;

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
function readIntervention(type, layerClass, headClass, mlpId) {
    const box = document.getElementById(mlpId);
    return buildIntervention(
        type,
        readChecked(layerClass, "layer"),
        readChecked(headClass, "head-idxs"),
        parseFloat(box.querySelector('[name="proportion"]').value),
        parseInt(box.querySelector('[name="seed"]').value)
    );
}

// RUN FUNCTIONS
function startLoading() {
    const text1 = document.getElementById("model-1-text");
    const text2 = document.getElementById("model-2-text");
    let dots = 0;

    document.body.style.cursor = "wait";   // spinning cursor
    run.style.cursor = "wait";             // the button has its own cursor, so set it too
    text1.textContent = text2.textContent = "Generating";

    loadingTimer = setInterval(function () {
        dots = (dots + 1) % 4;                       // 0, 1, 2, 3, 0, ...
        const message = "Generating" + ".".repeat(dots);
        text1.textContent = message;
        text2.textContent = message;
    }, 400);
}

function stopLoading() {
    clearInterval(loadingTimer);           // stop the animation
    document.body.style.cursor = "";       // back to normal
    run.style.cursor = "";
}

run.addEventListener("click", async function(){
    // Preparing values
    const promptInput = document.getElementById('prompt-input');

    // Is the system prompt panel showing? (it also shows Intervention A)
    const systemOn = systemPromptDisplay.style.display !== 'none';

    // ----- Model 1 (A) -----
    const generationA = readGeneration(form1, 1);
    let systemPromptA = null;
    let interventionA = null;

    if (systemOn) {
        systemPromptA = document.getElementById('system-prompt1').value;
    }

    if(interventionToggleA.checked){
        interventionA = readIntervention(type_A, "layers1", "idxs1", "mlp-info-a");
    }

    // ----- Model 2 (B) -----
    const generationB = readGeneration(form2, 2);
    let systemPromptB = null;
    let interventionB = null;

    if (systemOn) {
        systemPromptB = document.getElementById('system-prompt2').value;
    }

    if (interventionToggleB.checked) {
        interventionB = readIntervention(type_B, "layers2", "idxs2", "mlp-info-b");
    }

    // ----- Put it all together -----
    const submit = buildRequest(
        promptInput.value,
        { generation: generationA, systemPrompt: systemPromptA, intervention: interventionA },
        { generation: generationB, systemPrompt: systemPromptB, intervention: interventionB }
    );
    console.log(submit);

    // FETCH JSON FILE
    run.disabled = true; 
    //Loading icon
    startLoading();
    //retrieves Json files
    try {
        const response = await fetch("http://127.0.0.1:8000/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(submit)
        });

        const data = await response.json();
        console.log(data);

        if (!response.ok) {
            // errors come back as { detail: [...] }
            const message = "Error: " + JSON.stringify(data.detail);
            document.getElementById("model-1-text").textContent = message;
            document.getElementById("model-2-text").textContent = message;
            return;
        }

        document.getElementById("model-1-text").textContent = data.condition_a.text;
        document.getElementById("model-2-text").textContent = data.condition_b.text;
        document.getElementById("condition-a-latency").textContent = Math.round(data.condition_a.latency_ms) + " ms";
        document.getElementById("condition-b-latency").textContent = Math.round(data.condition_b.latency_ms) + " ms";
        document.getElementById("condition-a-tokens").textContent = Math.round(data.condition_a.num_generated_tokens);
        document.getElementById("condition-a-token-per-second").textContent = Math.round(data.condition_a.tokens_per_second);
        document.getElementById("condition-b-tokens").textContent = Math.round(data.condition_b.num_generated_tokens);
        document.getElementById("condition-b-token-per-second").textContent = Math.round(data.condition_b.tokens_per_second);
    } catch (error) {
        console.error(error);
        document.getElementById("model-1-text").textContent = "Could not reach the backend.";
        document.getElementById("model-2-text").textContent = "Could not reach the backend.";
    } finally {
        stopLoading();
        run.disabled = false;  
    }
})

