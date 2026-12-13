export function parseSamplingSeed(raw) {
    const text = raw.trim();
    if (!text) return {};
    if (!/^\d+$/.test(text) || BigInt(text) > BigInt(Number.MAX_SAFE_INTEGER)) {
        return { error: "Enter a whole number from 0 to 9007199254740991." };
    }
    return { value: Number(text) };
}

export function parseScale(raw) {
    const text = raw.trim();
    const value = Number(text);
    if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/.test(text) || !Number.isFinite(value)
        || value < -100 || value > 100) {
        return { error: "Enter a decimal from -100 to 100." };
    }
    return { value: value === 0 ? 0 : value };
}
