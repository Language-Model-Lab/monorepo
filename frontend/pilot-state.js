export function resolvePrecisionDefaults(capabilities, selectionLocked) {
    const precisions = capabilities?.available_precisions;
    const int8Available = Array.isArray(precisions)
        && precisions.includes("fp16")
        && precisions.includes("int8")
        && precisions.every(value => value === "fp16" || value === "int8");
    return {
        int8Available,
        defaultB: int8Available ? "int8" : "fp16",
        promoteB: int8Available && !selectionLocked,
    };
}

export function terminalSummaries(completed, status, condition, skipB = false) {
    if (!condition) {
        return Object.fromEntries(
            ["a", "b"].filter(key => !completed[key]).map(key => [key, status])
        );
    }
    const changes = completed[condition] ? {} : { [condition]: status };
    if (condition === "a" && skipB && !completed.b) changes.b = "skipped";
    return changes;
}

export function formatConditionSummary({ precision, kernel, mode, intervention, dtype, status }) {
    const parts = [];
    if (precision === "int8") {
        parts.push("INT8 weights");
        if (dtype) parts.push(`${dtype} activations`);
    } else {
        parts.push(dtype ?? precision?.toUpperCase() ?? "Unknown precision");
    }
    if (kernel) parts.push(kernel);
    if (mode) parts.push(mode);
    if (status) parts.push(status);

    if (!intervention) {
        parts.push("no intervention");
    } else {
        if (intervention.type === "attention" ||
            intervention.type === "attention_noise") {
            parts.push(`${intervention.head_idxs.length} heads · attention`);
        } else {
            parts.push(`mlp (${intervention.proportion})`);
        }

        if (intervention.scale !== undefined) {
            parts.push(`scale ${intervention.scale}`);
        }

        if (intervention.sigma !== undefined) {
            parts.push(`noise σ=${intervention.sigma}`);
        }
    }

    return parts.join(" · ");
}
