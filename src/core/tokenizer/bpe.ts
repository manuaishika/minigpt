/**
 * Byte-level BPE tokenizer. Must produce identical ids to python/tokenizer/bpe.py
 * (verified by tests/unit/tokenizer.test.ts against Python-generated fixtures).
 *
 * Encoding: split on special tokens -> pre-tokenize with `pattern` -> UTF-8
 * bytes -> repeatedly merge the adjacent pair with the lowest merge rank
 * (all non-overlapping occurrences, left to right).
 */
export interface TokenizerJson {
  format: 'iris-bpe';
  version: 1;
  pattern: string;
  tokens: (string | null)[];
  merges: [number, number, number][];
  specialTokens: Record<string, number>;
  eosTokenId: number | null;
}

export class TokenizerError extends Error {}

const hexToBytes = (hex: string): Uint8Array => {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.substr(i * 2, 2), 16);
  return out;
};

const escapeRe = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

export class ByteBPETokenizer {
  readonly vocabSize: number;
  readonly eosTokenId: number | null;
  private readonly tokenBytes: (Uint8Array | null)[];
  private readonly specialById = new Map<number, string>();
  private readonly specials: Record<string, number>;
  /** key = left * vocabSize + right -> rank * vocabSize + result (packed for speed) */
  private readonly ranks = new Map<number, [number, number]>();
  private readonly byteToId = new Int32Array(256).fill(-1);
  private readonly pattern: RegExp;
  private readonly specialPattern: RegExp | null;
  private readonly cache = new Map<string, number[]>();
  private readonly encoder = new TextEncoder();

  constructor(json: TokenizerJson) {
    if (json.format !== 'iris-bpe' || json.version !== 1) throw new TokenizerError(`unsupported tokenizer format ${json.format}/${json.version}`);
    this.vocabSize = json.tokens.length;
    this.tokenBytes = json.tokens.map((t) => (t === null ? null : hexToBytes(t)));
    this.tokenBytes.forEach((b, id) => {
      if (b && b.length === 1 && this.byteToId[b[0]] === -1) this.byteToId[b[0]] = id;
    });
    if (this.byteToId.some((v) => v < 0)) throw new TokenizerError('tokenizer lacks a token for every byte value');
    json.merges.forEach(([a, b, r], rank) => {
      if (r < 0 || r >= this.vocabSize) throw new TokenizerError(`merge ${rank} produces out-of-range id ${r}`);
      this.ranks.set(a * this.vocabSize + b, [rank, r]);
    });
    this.specials = { ...json.specialTokens };
    for (const [s, id] of Object.entries(this.specials)) this.specialById.set(id, s);
    this.eosTokenId = json.eosTokenId;
    this.pattern = new RegExp(json.pattern, 'gu');
    const names = Object.keys(this.specials).sort((a, b) => b.length - a.length);
    this.specialPattern = names.length ? new RegExp(names.map(escapeRe).join('|'), 'g') : null;
  }

  private encodePiece(piece: string): number[] {
    const hit = this.cache.get(piece);
    if (hit) return hit;
    let ids = Array.from(this.encoder.encode(piece), (b) => this.byteToId[b]);
    const V = this.vocabSize;
    while (ids.length >= 2) {
      let bestRank = Infinity;
      let bestA = -1;
      let bestB = -1;
      let bestR = -1;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.ranks.get(ids[i] * V + ids[i + 1]);
        if (r && r[0] < bestRank) {
          bestRank = r[0];
          bestA = ids[i];
          bestB = ids[i + 1];
          bestR = r[1];
        }
      }
      if (bestR < 0) break;
      const out: number[] = [];
      for (let i = 0; i < ids.length; i++) {
        if (i < ids.length - 1 && ids[i] === bestA && ids[i + 1] === bestB) {
          out.push(bestR);
          i++;
        } else out.push(ids[i]);
      }
      ids = out;
    }
    if (this.cache.size < 100_000) this.cache.set(piece, ids);
    return ids;
  }

  private encodeOrdinary(text: string, out: number[]): void {
    for (const m of text.matchAll(this.pattern)) for (const id of this.encodePiece(m[0])) out.push(id);
  }

  encode(text: string, allowSpecial = true): number[] {
    const out: number[] = [];
    if (!allowSpecial || !this.specialPattern) {
      this.encodeOrdinary(text, out);
      return out;
    }
    let last = 0;
    for (const m of text.matchAll(this.specialPattern)) {
      this.encodeOrdinary(text.slice(last, m.index), out);
      out.push(this.specials[m[0]]);
      last = m.index! + m[0].length;
    }
    this.encodeOrdinary(text.slice(last), out);
    return out;
  }

  tokenToBytes(id: number): Uint8Array {
    if (id < 0 || id >= this.vocabSize) throw new TokenizerError(`token id ${id} out of range`);
    const b = this.tokenBytes[id];
    return b ?? this.encoder.encode(this.specialById.get(id) ?? '');
  }

  decode(ids: number[]): string {
    const parts = ids.map((id) => this.tokenToBytes(id));
    const total = parts.reduce((s, p) => s + p.length, 0);
    const buf = new Uint8Array(total);
    let o = 0;
    for (const p of parts) {
      buf.set(p, o);
      o += p.length;
    }
    return new TextDecoder().decode(buf);
  }

  isSpecial(id: number): boolean {
    return this.specialById.has(id);
  }

  /** Streaming decoder that correctly handles tokens that split multi-byte UTF-8 characters. */
  createStreamDecoder(): { push(id: number): string; flush(): string } {
    const dec = new TextDecoder('utf-8');
    return {
      push: (id: number) => dec.decode(this.tokenToBytes(id), { stream: true }),
      flush: () => dec.decode(),
    };
  }
}
