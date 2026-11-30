import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { ByteBPETokenizer, type TokenizerJson } from '../../src/core/tokenizer/bpe';
import { FIXTURES, SHIPPED } from './helpers';

const tok = new ByteBPETokenizer(JSON.parse(readFileSync(join(SHIPPED, 'tokenizer.json'), 'utf8')) as TokenizerJson);
const cases: { text: string; ids: number[] }[] = JSON.parse(readFileSync(join(FIXTURES, 'tokenizer_cases.json'), 'utf8'));

describe('byte-level BPE tokenizer (parity with Python)', () => {
  it('has the expected vocabulary', () => {
    expect(tok.vocabSize).toBe(8192);
    expect(tok.eosTokenId).toBe(8191);
  });
  for (const c of cases) {
    it(`encodes ${JSON.stringify(c.text.slice(0, 30))} identically to Python`, () => {
      expect(tok.encode(c.text)).toEqual(c.ids);
      expect(tok.decode(c.ids)).toBe(c.text);
    });
  }
  it('empty input encodes to no tokens', () => expect(tok.encode('')).toEqual([]));
  it('special tokens can be disabled', () => {
    const ids = tok.encode('<|endoftext|>', false);
    expect(ids).not.toContain(8191);
    expect(tok.decode(ids)).toBe('<|endoftext|>');
  });
  it('stream decoder handles multi-byte characters split across tokens', () => {
    const text = 'naïve 日本語 🙂 café';
    const ids = tok.encode(text);
    const dec = tok.createStreamDecoder();
    let out = '';
    for (const id of ids) {
      const piece = dec.push(id);
      expect(piece).not.toContain('�');
      out += piece;
    }
    expect(out + dec.flush()).toBe(text);
  });
  it('rejects out-of-range ids', () => expect(() => tok.decode([9000])).toThrow(/out of range/));
});
