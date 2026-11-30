// Empty or whitespace-only text becomes null
function emptyToNull(text) {
    if (text === undefined || text === null){
        return null;
    }
    if(text.trim() === ""){
        return null;
    }
    else{
        return text;
    }
}

// Create intervention
export function buildIntervention(type, layers, headIdxs, proportion, seed) {
    if (type === "attention") {
        return { type: type, layers: layers, head_idxs: headIdxs };
    }
    return { type: type, layers: layers, proportion: proportion, seed: seed };
}

// Create Configuration (One for configuration A and B)
export function buildConfiguration(generation, systemPrompt, intervention) {
    return {
        generation: generation,
        system_prompt: emptyToNull(systemPrompt),
        intervention: intervention ?? null     // undefined also becomes null
    };
}

// Create JSON file for submittion
export function buildRequest(prompt, configA, configB) {
    return {
        prompt: prompt,
        configuration_a: buildConfiguration(configA.generation, configA.systemPrompt, configA.intervention),
        configuration_b: buildConfiguration(configB.generation, configB.systemPrompt, configB.intervention)
    };
}