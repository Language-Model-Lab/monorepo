import { driver } from "driver.js";
import "driver.js/dist/driver.css";

const tour = driver({
    showProgress: true,
    overlayOpacity: 0.8,
    stagePadding: 10,           // space around the highlighted element
    stageRadius: 10,           // rounded corners on the highlight
    animate: true,
    smoothScroll: true,
    steps: [
        { element: "#prompt", popover: { title: "Prompt", description: "Type the question or instruction you want Qwen3 to respond to. The same prompt is sent to both Condition A and Condition B so you can compare their outputs." } },
        { element: "#system-prompt", popover: { title: "System prompt", description: "An optional instruction that sets each run's overall tone. Leave blank or disable using this button to run without one." } },
        { element: "#model", popover: { title: "Output", description: "This is where the output from each condition will display." } },
        { element: "#model-reset", popover: { title: "Reset", description: "Restores each condition to default settings, so you can start a fresh comparison." } },
        { element: ".word-info", popover: { title: "Settings", description: "Generation settings for each condition. <strong>Max new tokens</strong> caps the response length. <strong>Temperature</strong>, <strong>top-k</strong> and <strong>top-p</strong> control how random the output is when sampling is on. <strong>Repetition penalty</strong> discourages repeated words." } },
        { element: "#intervention", popover: { title: "Intervention", description: "Optionally modify the model's internals before it generates text. <strong>Scaling</strong> applies a multiplicative scaling factor to the activations of the attention heads or MLP units in specific layers. <strong>Noise</strong> adds Gaussian noise to a proportion of the MLP units or attention heads in chosen layers. Random seed selection allows for reproducibility. Leaving this empty runs the model unmodified." } },
        { element: "#stats", popover: { title: "Metrics", description: "Metrics for each condition are displayed here." } },
        { element: "#run", popover: { title: "Run", description: "Sends your prompt to Qwen3 using your settings for each condition." } },
    ],
});

document.getElementById("start-tour").addEventListener("click", () => {
    tour.drive();
});