// Count ordinary UTF-8 output tokens offline. This is not a model usage meter.
// o200k_base segmentation and rank file identity are specified in
// https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/tiktoken_ext/openai_public.py
// This implementation uses Unicode property names and byte-offset priorities.
// Neither tiktoken code nor vocabulary data is bundled.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { TextDecoder } from 'node:util';

const expected = '446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d';

function vocabulary(path) {
    const data = readFileSync(path);
    if (createHash('sha256').update(data).digest('hex') !== expected) {
        throw new Error('o200k_base vocabulary checksum mismatch');
    }
    const ranks = new Map();
    for (const line of data.toString('ascii').trimEnd().split('\n')) {
        const [encoded, rank] = line.split(' ');
        // A Latin-1 key preserves bytes even when a token splits a UTF-8 character.
        ranks.set(Buffer.from(encoded, 'base64').toString('latin1'), Number(rank));
    }
    return ranks;
}

// Ordered, sticky alternatives consume the entire input, including trailing
// whitespace. Unicode White_Space differs from JS \s for U+0085 and U+FEFF.
const common = String.raw`\p{Modifier_Letter}\p{Other_Letter}\p{Mark}`;
const caps = `[${common}\\p{Uppercase_Letter}\\p{Titlecase_Letter}]`;
const small = `[${common}\\p{Lowercase_Letter}]`;
const lead = String.raw`[^\p{Letter}\p{Number}\n\r]?`;
const word = new RegExp([lead + caps + '*' + small + '+', lead + caps + '+' + small + '*'].join('|'), 'uy');
const ending = /'(?:[smdt]|re|ve|ll)/iuy;
const other = /\p{Number}{1,3}| ?[^\p{White_Space}\p{Letter}\p{Number}]+[\/\n\r]*|\p{White_Space}*[\n\r]+|\p{White_Space}+(?=$|\p{White_Space})|\p{White_Space}+/uy;

function pieceEnd(text, start) {
    word.lastIndex = start;
    if (word.test(text)) {
        ending.lastIndex = word.lastIndex;
        return ending.test(text) ? ending.lastIndex : word.lastIndex;
    }
    other.lastIndex = start;
    if (!other.test(text)) throw new Error('Unicode segmentation failed');
    return other.lastIndex;
}

// The heap stores only numbers. For equal ranks the earliest pair wins.
function insert(heap, value) {
    let i = heap.length;
    while (i > 0) {
        const parent = Math.floor((i - 1) / 2);
        if (heap[parent] <= value) break;
        heap[i] = heap[parent];
        i = parent;
    }
    heap[i] = value;
}

function take(heap) {
    const first = heap[0];
    const last = heap.pop();
    if (heap.length) {
        let i = 0;
        while (2 * i + 1 < heap.length) {
            let child = 2 * i + 1;
            if (child + 1 < heap.length && heap[child + 1] < heap[child]) child++;
            if (last <= heap[child]) break;
            heap[i] = heap[child];
            i = child;
        }
        heap[i] = last;
    }
    return first;
}

function countPiece(piece, ranks) {
    const bytes = Buffer.from(piece).toString('latin1');
    if (ranks.has(bytes)) return 1;
    const n = bytes.length;
    const next = new Uint32Array(n);
    const prev = new Int32Array(n);
    const rank = new Int32Array(n);
    const heap = [];
    let size = n;

    function update(i) {
        const right = next[i];
        const candidate = right < n ? ranks.get(bytes.slice(i, next[right])) : undefined;
        rank[i] = candidate ?? -1;
        if (candidate !== undefined) insert(heap, candidate * n + i);
    }

    for (let i = n - 1; i >= 0; --i) {
        prev[i] = i - 1;
        next[i] = i + 1;
        update(i);
    }
    while (heap.length) {
        const key = take(heap);
        const i = key % n;
        if (rank[i] * n + i !== key) continue;  // A neighbor invalidated this pair.
        const right = next[i];
        next[i] = next[right];
        rank[right] = -1;
        if (next[i] < n) prev[next[i]] = i;
        --size;
        // Only the two boundaries next to the merged bytes can have changed.
        update(i);
        if (prev[i] >= 0) update(prev[i]);
    }
    return size;
}

function count(text, ranks, cache) {
    let tokens = 0;
    for (let pos = 0; pos < text.length;) {
        const end = pieceEnd(text, pos);
        const part = text.slice(pos, end);
        let length = cache.get(part);
        if (length === undefined) {
            length = countPiece(part, ranks);
            if (part.length < 128 && cache.size < 8192) cache.set(part, length);
        }
        tokens += length;
        pos = end;
    }
    return tokens;
}

try {
    const [path, ...files] = process.argv.slice(2);
    if (!path || !files.length) throw new Error('usage: node output_tokens.mjs VOCABULARY FILE...');
    const ranks = vocabulary(path);
    const cache = new Map();
    // Reject malformed UTF-8 and keep a leading BOM as part of the measured text.
    const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
    const counts = files.map(file => count(decoder.decode(readFileSync(file)), ranks, cache));
    console.log(JSON.stringify(counts));
} catch (error) {
    console.error(error.message);
    process.exitCode = 2;
}
