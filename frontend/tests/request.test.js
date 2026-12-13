import { describe, test, expect } from "vitest";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { buildIntervention, buildConfiguration, buildRequest } from "../request.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const data = JSON.parse(fs.readFileSync(path.join(__dirname, "test.json"), "utf-8"));


// ---------- Data Setup ----------
const configs = [
  ["Configuration A", data.configuration_a ?? {}],
  ["Configuration B", data.configuration_b ?? {}],
];


// ---------- Reference shapes: only the TYPES matter, not the values ----------
const GENERATION = {
  max_new_tokens: 50,
  do_sample: false,
  temperature: 0.8,
  top_k: 50,
  top_p: 0.95,
  repetition_penalty: 1.1,
  enable_thinking: false,
};

const ATTENTION = { type: "attention", layers: [0], head_idxs: [0] };
const MLP = { type: "mlp", layers: [0], proportion: 0.5, seed: 42 };
const INTERVENTIONS = { attention: ATTENTION, mlp: MLP };

// Max values 
const MIN_LAYERS = 1;
const MIN_HEAD_INDEX = 1;
const MAX_LAYERS = 28;
const MAX_HEAD_INDEX = 16;


// ---------- Tests ----------
describe.each(configs)("%s", (name, config) =>{
    const gen = config.generation ?? {};
    const sysPrompt = config.system_prompt ?? null;
    const intervention = config.intervention ?? null;

    // Intervention test
    describe("Build Intervention", ()=>{
        test("intervention is either attention or mlp or null", ()=>{
            expect(["attention", "mlp", null]).toContain(intervention ? intervention.type : null);
        })
        describe.runIf(intervention?.type === "attention")("attention property", ()=>{
            // Layers
            test("layers exist", ()=>{
                expect(intervention.layers).toBeDefined();
            })
            test("at least one layer", ()=>{
                expect(intervention.layers.length).toBeGreaterThanOrEqual(1);
            })
            test("no more than 28 layers", ()=>{
                expect(intervention.layers.length).toBeLessThanOrEqual(28);
            })
            test("none of the layers are not numbers", ()=>{
                for(const value of intervention.layers){
                    expect(value).toBeTypeOf('number');
                }
            })
            test("none of the layers are out of bounds", ()=>{
                for(const value of intervention.layers){
                    expect(value).toBeGreaterThanOrEqual(0);
                    expect(value).toBeLessThanOrEqual(27);
                }
            })
            // Head Index
            test("head index exist", ()=>{
                expect(intervention.head_idxs).toBeDefined();
            })
            test("at least one head index", ()=>{
                expect(intervention.head_idxs.length).toBeGreaterThanOrEqual(1);
            })
            test("no more than 16 head index", ()=>{
                expect(intervention.head_idxs.length).toBeLessThanOrEqual(16);
            })
            test("none of the head index are not numbers", ()=>{
                for(const value of intervention.head_idxs){
                    expect(value).toBeTypeOf('number');
                }
            })
            test("none of the head index are out of bounds", ()=>{
                for(const value of intervention.head_idxs){
                    expect(value).toBeGreaterThanOrEqual(0);
                    expect(value).toBeLessThanOrEqual(15);
                }
            })
            test("attention property", ()=>{
                const result = buildIntervention("attention", [0, 2], [1, 3], 0.5, 42); // EXAMPLES
                expect(result).toEqual({ type: "attention", layers: [0, 2], head_idxs: [1, 3] });
                expect(result).not.toHaveProperty("proportion");
                expect(result).not.toHaveProperty("seed");
            })
        })
        describe.runIf(intervention?.type === "mlp")("mlp property", ()=>{
            test("mlp layers exist when mlp intervention is configured", ()=>{
                expect(Array.isArray(intervention.layers)).toBe(true);
            })
        })
    })

    // Generation test
    describe.runIf(Object.keys(gen).length > 0)("generation", ()=>{
        // max_new_tokens
        test("max new token exist", ()=>{
            expect(gen.max_new_tokens).toBeDefined();
        })
        describe.runIf(gen.max_new_tokens != null)("Max Token", ()=>{
            test("max_new_tokens is an integer", ()=>{
                expect(gen.max_new_tokens).toBeTypeOf("number");
                expect(Number.isInteger(gen.max_new_tokens)).toBe(true);
            })
            test("max_new_tokens is not out of bounds", ()=>{
                expect(gen.max_new_tokens).toBeGreaterThanOrEqual(1);
                expect(gen.max_new_tokens).toBeLessThanOrEqual(100);
            })
        })
        
        // do_sample
        test("do sample exist", ()=>{
            expect(gen.do_sample).toBeDefined();
        })
        // temperature
        test("temperature is a number", ()=>{
            expect(gen.temperature).toBeTypeOf("number");
        })
        test("temperature is not out of bounds", ()=>{
            expect(gen.temperature).toBeGreaterThan(0);
            expect(gen.temperature).toBeLessThanOrEqual(10);
        })
        // top_k
        test("top k exist", ()=>{
            expect(gen.top_k).toBeDefined();
        })
        test("top_k is not out of bounds", ()=>{
            expect(gen.top_k).toBeGreaterThanOrEqual(0);
            expect(gen.top_k).toBeLessThanOrEqual(100);
        })
        // top_p
        test("top p exist", ()=>{
            expect(gen.top_p).toBeDefined();
        })
        describe.runIf(gen.top_p != null)("Top P", ()=>{
            test("top_p is a number", ()=>{
                expect(gen.top_p).toBeTypeOf("number");
            })
            test("top_p is not out of bounds", ()=>{
                expect(gen.top_p).toBeGreaterThanOrEqual(0);
                expect(gen.top_p).toBeLessThanOrEqual(1);
            })
        })
        // repetition_penalty
        test("repetition penalty exist", ()=>{
            expect(gen.repetition_penalty).toBeDefined();
        })
        test("repetition_penalty is not out of bounds", ()=>{
            expect(gen.repetition_penalty).toBeGreaterThan(0);
            expect(gen.repetition_penalty).toBeLessThanOrEqual(50);
        })
        // enable_thinking
        test("enable thinking exist", ()=>{
            expect(gen.enable_thinking).toBeDefined();
        })
        describe.runIf(gen.enable_thinking != null)("Enable Thinking", ()=>{
            test("enable_thinking is a boolean", ()=>{
                expect(gen.enable_thinking).toBeTypeOf("boolean");
            })
        })
    })

    // System Prompt test
    describe.runIf(sysPrompt != null)("system prompt", ()=>{
        test("is a string", ()=>{
            expect(sysPrompt).toBeTypeOf("string");
        })
        test("whitespace-only prompt becomes null in buildConfiguration", ()=>{
            expect(buildConfiguration(gen, "   ", null).system_prompt).toBeNull();
        })
    })
})

describe("Precision Configuration", () => {
    test("buildIntervention builds attention and mlp payloads", () => {
        const attn = buildIntervention({
            type: "attention",
            layers: [0, 2],
            headIdxs: [1, 3],
        });

        expect(attn).toEqual({ type: "attention", layers: [0, 2], head_idxs: [1, 3] });
        expect(attn).not.toHaveProperty("proportion");
        expect(attn).not.toHaveProperty("seed");

        const mlp = buildIntervention({
            type: "mlp",
            layers: [5],
            proportion: 0.25,
            selectionSeed: 7,
        });

        expect(mlp).toEqual({ type: "mlp", layers: [5], proportion: 0.25, seed: 7 });
        expect(mlp).not.toHaveProperty("head_idxs");
    });

    test("buildConfiguration defaults precision to fp16 and honors explicit int8", () => {
        expect(buildConfiguration(GENERATION, null, null).precision).toBe("fp16");
        expect(buildConfiguration(GENERATION, null, null, "int8").precision).toBe("int8");
    });

    test("buildRequest forwards condition precisions", () => {
        const req = buildRequest(
            "Hello",
            { generation: GENERATION, systemPrompt: null, intervention: null, precision: "fp16" },
            { generation: GENERATION, systemPrompt: null, intervention: null, precision: "int8" }
        );
        expect(req.configuration_a.precision).toBe("fp16");
        expect(req.configuration_b.precision).toBe("int8");
    });
});