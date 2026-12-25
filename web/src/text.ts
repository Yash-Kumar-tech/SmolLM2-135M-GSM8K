import { Tokenizer } from '@huggingface/tokenizers';

export class Text {
  readonly eos: number;
  private tk: Tokenizer;
  constructor(tk: Tokenizer, cfg: { eos_token?: any }) {
    const name = typeof cfg.eos_token === 'string' ? cfg.eos_token : cfg.eos_token?.content;
    const eos = tk.token_to_id(name);
    if (eos === undefined) throw new Error('the tokenizer has no end token');
    this.tk = tk;
    this.eos = eos;
  }

  /** The exact prompt the model was trained on. */
  prompt(question: string): number[] {
    const q = question.trim().split(/\s+/).join(' ');
    return this.encode(`Question: ${q}\nAnswer:`);
  }

  /** Tokens of text that is added to what the model wrote. */
  encode = (s: string) => this.tk.encode(s, { add_special_tokens: false }).ids;
  decode = (ids: number[]) => this.tk.decode(ids, { clean_up_tokenization_spaces: false });

  /** Byte-level BPE can split one character over several tokens. Feed ids in order: returns '' while a character is
   *  incomplete, then the whole character on its last token. */
  streamPiece(pend: number[], id: number): string {
    pend.push(id);
    const t = this.decode(pend);
    if (t.endsWith('\ufffd') && pend.length < 4) return '';
    pend.length = 0;
    return t;
  }
}

export async function loadText(base: string): Promise<Text> {
  const json = async (file: string) => {
    const res = await fetch(`${base}/${file}`);
    if (!res.ok) throw new Error(`Could not load ${file} (HTTP ${res.status})`);
    return res.json();
  };
  const [tj, tc] = await Promise.all([json('tokenizer.json'), json('tokenizer_config.json')]);
  return new Text(new Tokenizer(tj, tc), tc);
}
