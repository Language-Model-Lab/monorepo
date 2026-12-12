import { describe, expect, test } from "vitest";
import { parseSamplingSeed, parseScale } from "../experiment-inputs.js";
import { buildIntervention, buildRequest } from "../request.js";
import { formatConditionSummary } from "../pilot-state.js";

describe("experiment inputs", () => {
    test.each([[" ", undefined], ["0", 0], [" 42 ", 42], ["9007199254740991", Number.MAX_SAFE_INTEGER]])(
        "parses sampling seed %s", (text, value) => expect(parseSamplingSeed(text).value).toBe(value),
    );
    test.each(["9007199254740992", "9007199254740993", "-1", "1.5", "1e5", "abc"])(
        "rejects sampling seed %s", text => expect(parseSamplingSeed(text).error).toBeTruthy(),
    );
    test.each([["0", 0], ["-0", 0], ["-100", -100], ["100", 100], ["-.3", -0.3], [".5", 0.5]])(
        "parses scale %s", (text, value) => expect(parseScale(text).value).toBe(value),
    );
    test.each(["", "100.1", "-100.1", "1e2", "0xff", "Infinity", "noise"])(
        "rejects scale %s", text => expect(parseScale(text).error).toBeTruthy(),
    );
});

test("builds independent scaled and seeded conditions", () => {
    const a = buildIntervention({
        type: "attention",
        layers: [2],
        headIdxs: [1, 2],
        scale: -0.3,
    });

    const b = buildIntervention({
        type: "mlp",
        layers: [3],
        proportion: 0.65,
        selectionSeed: 17,
        scale: 0,
    });

    const request = buildRequest(
        "Hello",
        { generation: { do_sample: true, seed: 0 }, intervention: a },
        { generation: { do_sample: false }, intervention: b, precision: "int8" }
    );

    expect(request.configuration_a.generation.seed).toBe(0);
    expect(request.configuration_b.generation).not.toHaveProperty("seed");

    expect(request.configuration_a.intervention).toEqual({
        type: "attention", layers: [2], head_idxs: [1, 2], scale: -0.3
    });

    expect(request.configuration_b.intervention).toEqual({
        type: "mlp", layers: [3], proportion: 0.65, seed: 17, scale: 0
    });

    expect(buildIntervention({
        type: "attention",
        layers: [2],
        headIdxs: [1],
    })).not.toHaveProperty("scale");
});

test("builds attention noise intervention payload", () => {
    expect(buildIntervention({
        type: "attention_noise",
        layers: [2],
        headIdxs: [1, 3],
        sigma: 0.5,
        noiseSeed: 42,
    })).toEqual({
        type: "attention_noise",
        layers: [2],
        head_idxs: [1, 3],
        sigma: 0.5,
        seed: 42,
    });
});

test("builds MLP noise intervention payload", () => {
    expect(buildIntervention({
        type: "mlp_noise",
        layers: [3],
        proportion: 0.65,
        sigma: 0.5,
        selectionSeed: 17,
    })).toEqual({
        type: "mlp_noise",
        layers: [3],
        proportion: 0.65,
        sigma: 0.5,
        seed: 17,
    });
});

test("formats resolved metadata and submitted scales", () => {
    expect(formatConditionSummary({
        precision: "fp16", dtype: "float16", kernel: "fp16", mode: "graph",
        intervention: { type: "attention", head_idxs: [1, 2], scale: -0.3 },
    })).toBe("float16 · fp16 · graph · 2 heads · attention · scale -0.3");
    expect(formatConditionSummary({
        precision: "int8", dtype: "float16", kernel: "cuda_v1", mode: "eager",
        intervention: { type: "mlp", proportion: 0.65, scale: -0.3 },
    })).toBe("INT8 weights · float16 activations · cuda_v1 · eager · mlp (0.65) · scale -0.3");
});
