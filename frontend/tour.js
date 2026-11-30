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
        { element: "#prompt", popover: { title: "Prompt", description: "Type the question or instruction you want the model to respond to. The same prompt is sent to both Configuration A and Configuration B so you can compare their outputs." } },
        { element: "#model", popover: { title: "Models", description: "Choose which language model to run. Both configurations use this model, so any difference in the outputs comes from the settings you change below." } },
        { element: "#model-reset", popover: { title: "Reset", description: "Restores the model to its original state and clears any changes applied to it, so you can start a fresh comparison." } },
        { element: ".word-info", popover: { title: "Configuration", description: "Generation settings for this configuration. <strong>Max new tokens</strong> caps the response length. <strong>Temperature</strong>, <strong>top-k</strong> and <strong>top-p</strong> control how random the output is when sampling is on. <strong>Repetition penalty</strong> discourages repeated words." } },
        { element: "#intervention", popover: { title: "Intervention", description: "Optionally modify the model's internals while it generates. <strong>Attention</strong> targets specific layers and attention heads. <strong>MLP</strong> targets chosen layers using a proportion and a seed. Leave it empty to run the model unmodified. You can also click on the checked box next to intervention to not use it when producing models" } },
        { element: "#system-prompt-display", popover: { title: "System prompt", description: "Optional instructions that set the model's behavior or tone before it sees your prompt, for example \"talk like you are tired\". Leave it blank to run without one." } },
        { element: "#run", popover: { title: "Run", description: "Sends your prompt and both configurations to the model and shows the two responses side by side." } },
        { element: "#stats", popover: { title: "Statistics", description: "Compares the results of the two runs so you can see how the settings and intervention changed the output." } },
    ],
});

document.getElementById("start-tour").addEventListener("click", () => {
    tour.drive();
});