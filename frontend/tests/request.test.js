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
    if(intervention != null){
        describe("Build Intervention", ()=>{
            // attention or mlp
            test("intervention is either attention or mlp", ()=>{
                expect(["attention", "mlp"]).toContain(intervention.type);
            })
            // Layers
            test("layers exist", ()=>{
                expect(intervention.layers).toBeDefined();
            })
            if(intervention.layers != null){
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
            }

            if(intervention.type == "attention"){
                describe("attention property", ()=>{
                    // Head Index
                    test("head index exist", ()=>{
                        expect(intervention.head_idxs).toBeDefined();
                    })
                    if(intervention.head_idxs != null){
                        test("at least one head index", ()=>{
                            expect(intervention.head_idxs.length).toBeGreaterThanOrEqual(1);
                        })
                        test("no more than 16 head index", ()=>{
                            expect(intervention.head_idxs.length).toBeLessThanOrEqual(15);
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
                        test("not have mlp property", ()=>{
                            expect(intervention).not.toHaveProperty("proportion");
                            expect(intervention).not.toHaveProperty("seed");
                        })
                    }
                })
            }
            else if(intervention.type == "mlp"){
                describe("mlp property", ()=>{
                    // proportion
                    test("proportion exist", ()=>{
                        expect(intervention).toHaveProperty("proportion");
                    })
                    if(intervention.proportion != null){
                        test("proportion is a number", ()=>{
                            expect(intervention.proportion).toBeTypeOf('number');
                        })
                        test("proportion within minimum value (0)", ()=>{
                            expect(intervention.proportion).toBeGreaterThanOrEqual(0);
                        })
                        test("proportion within maximum value (1)", ()=>{
                            expect(intervention.proportion).toBeLessThanOrEqual(1);
                        })
                    }
                    //seed
                    test("seed exist", ()=>{
                        expect(intervention).toHaveProperty("seed");
                    })
                    if(intervention.seed != null){
                        test("seed is a number", ()=>{
                            expect(intervention.seed).toBeTypeOf('number');
                        })
                        test("seed within minimum value (0)", ()=>{
                            expect(intervention.seed).toBeGreaterThanOrEqual(0);
                        })
                        test("seed within maximum value (100)", ()=>{
                            expect(intervention.seed).toBeLessThanOrEqual(100);
                        })
                        test("not have attention property", ()=>{
                            expect(intervention).not.toHaveProperty("head_idxs");
                        })
                    }
                })
            }
        })
    }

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
        describe.runIf(gen.do_sample != null)("Do Sample", ()=>{
            test("do_sample is a boolean", ()=>{
                expect(gen.do_sample).toBeTypeOf("boolean");
            })
            // temperature
            test("temperature is a number", ()=>{
                expect(gen.temperature).toBeTypeOf("number");
            })
            test("temperature is not out of bounds", ()=>{
                expect(gen.temperature).toBeGreaterThanOrEqual(0);
                expect(gen.temperature).toBeLessThanOrEqual(2);
            })
        })
        // top_k
        test("top k exist", ()=>{
            expect(gen.top_k).toBeDefined();
        })
        describe.runIf(gen.top_k != null)("Top K", ()=>{
            test("top_k is an integer", ()=>{
                expect(gen.top_k).toBeTypeOf("number");
                expect(Number.isInteger(gen.top_k)).toBe(true);
            })
            test("top_k is not out of bounds", ()=>{
                expect(gen.top_k).toBeGreaterThanOrEqual(1);
                expect(gen.top_k).toBeLessThanOrEqual(100);
            })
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
        describe.runIf(gen.repetition_penalty != null)("Repetition Penalty", ()=>{
            test("repetition_penalty is a number", ()=>{
                expect(gen.repetition_penalty).toBeTypeOf("number");
            })
            test("repetition_penalty is not out of bounds", ()=>{
                expect(gen.repetition_penalty).toBeGreaterThanOrEqual(1);
                expect(gen.repetition_penalty).toBeLessThanOrEqual(2);
            })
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