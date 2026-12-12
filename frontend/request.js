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
export function buildIntervention({
    type,
    layers,
    headIdxs,
    proportion,
    selectionSeed,
    scale,
    sigma,
    noiseSeed,
}) {
    const scaling = scale === undefined ? {} : { scale };

    if (type === "attention") {
        return {
            type,
            layers,
            head_idxs: headIdxs,
            ...scaling,
        };
    }

    if (type === "attention_noise") {
        return {
            type,
            layers,
            head_idxs: headIdxs,
            sigma,
            seed: noiseSeed,
        };
    }

    if (type === "mlp") {
        return {
            type,
            layers,
            proportion,
            seed: selectionSeed,
            ...scaling,
        };
    }

    if (type === "mlp_noise") {
        return {
            type,
            layers,
            proportion,
            seed: selectionSeed,
            sigma,
        };
    }

    return null;
}

// Create Configuration (One for configuration A and B)
export function buildConfiguration(generation, systemPrompt, intervention, precision = "fp16") {
    return {
        precision: precision ?? "fp16",
        generation: generation,
        system_prompt: emptyToNull(systemPrompt),
        intervention: intervention ?? null     // undefined also becomes null
    };
}

// Create JSON file for submission
export function buildRequest(prompt, configA, configB) {
    return {
        prompt: prompt,
        configuration_a: buildConfiguration(
            configA.generation,
            configA.systemPrompt,
            configA.intervention,
            configA.precision
        ),
        configuration_b: buildConfiguration(
            configB.generation,
            configB.systemPrompt,
            configB.intervention,
            configB.precision
        )
    };
}