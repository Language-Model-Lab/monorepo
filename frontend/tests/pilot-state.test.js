import { expect, test } from "vitest";
import { formatConditionSummary, resolvePrecisionDefaults, terminalSummaries } from "../pilot-state.js";

test("INT8 is available only with a valid capability response", () => {
    const fallback = { int8Available: false, defaultB: "fp16", promoteB: false };
    for (const response of [null, {}, { available_precisions: "int8" }, { available_precisions: ["fp16"] },
        { available_precisions: ["fp16", "int8", "unknown"] }]) {
        expect(resolvePrecisionDefaults(response, false)).toEqual(fallback);
    }
    expect(resolvePrecisionDefaults({ available_precisions: ["fp16", "int8"] }, false))
        .toEqual({ int8Available: true, defaultB: "int8", promoteB: true });
});

test("a late capability response changes the reset default while preserving an existing choice", () => {
    expect(resolvePrecisionDefaults({ available_precisions: ["fp16", "int8"] }, true))
        .toEqual({ int8Available: true, defaultB: "int8", promoteB: false });
});

test("terminal summaries preserve success and mark skipped conditions", () => {
    expect(terminalSummaries({}, "error")).toEqual({ a: "error", b: "error" });
    expect(terminalSummaries({ a: true }, "interrupted")).toEqual({ b: "interrupted" });
    expect(terminalSummaries({}, "error", "a", true)).toEqual({ a: "error", b: "skipped" });
    expect(terminalSummaries({}, "error", "a")).toEqual({ a: "error" });
});

test("runtime summaries distinguish weights from activation dtype", () => {
    expect(formatConditionSummary({ precision: "int8", dtype: "float16", kernel: "cuda_v1", mode: "eager" }))
        .toBe("INT8 weights · float16 activations · cuda_v1 · eager · no intervention");
    expect(formatConditionSummary({ precision: "fp16", dtype: "bfloat16", kernel: "transformers", mode: "eager" }))
        .toBe("bfloat16 · transformers · eager · no intervention");
});
