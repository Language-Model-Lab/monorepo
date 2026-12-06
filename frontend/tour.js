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
        { element: "#model", popover: { title: "Output", description: "This is where the output from each condition will display." } },
        { element: "#model-reset", popover: { title: "Reset", description: "Restores each condition to default settings, so you can start a fresh comparison." } },
        { element: ".word-info", popover: { title: "Settings", description: "Generation settings for each condition. <strong>Max new tokens</strong> caps the response length. <strong>Temperature</strong>, <strong>top-k</strong> and <strong>top-p</strong> control how random the output is when sampling is on. <strong>Repetition penalty</strong> discourages repeated words." } },
        { element: "#intervention", popover: { title: "Intervention", description: "Optionally modify the model's internals before it generates text. <strong>Attention</strong> ablates attention heads in specific layers. <strong>MLP</strong> ablates a proportion of the MLP units in chosen layers at random. Random seed selection allows for reproducibility. Leaving this empty runs the model unmodified. You can also disable this by unchecking the box next to 'Intervention.'" } },
        { element: "#system-prompt", popover: { title: "System prompt", description: "An optional instruction that sets each run's overall tone, for example \"talk like you are tired\". Leave blank or disable using this button to run without one." } },
        { element: "#run", popover: { title: "Run", description: "Sends your prompt to Qwen3 using your settings for each condition." } },
        { element: "#stats", popover: { title: "Metrics", description: "Metrics for each condition are displayed here." } },
    ],
});

document.getElementById("start-tour").addEventListener("click", () => {
    tour.drive();
});