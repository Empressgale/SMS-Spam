import type { FeatureExtractorId } from '../types/ml.ts';

export type SparseVector = Map<number, number>;

export interface VectorizerConfig {
  id: FeatureExtractorId;
  name: string;
  ngramRange: [number, number];
  useTfidf: boolean;
  minDf?: number;
}

export const VECTORIZER_CONFIGS: VectorizerConfig[] = [
  {
    id: 'bow',
    name: 'Bag-of-Words (CountVectorizer)',
    ngramRange: [1, 1],
    useTfidf: false,
    minDf: 1,
  },
  {
    id: 'tfidf',
    name: 'TF-IDF (TfidfVectorizer)',
    ngramRange: [1, 1],
    useTfidf: true,
    minDf: 1,
  },
  {
    id: 'ngrams',
    name: 'N-grams (Unigrams + Bigrams)',
    ngramRange: [1, 2],
    useTfidf: true,
    minDf: 1,
  },
];

function extractNgrams(tokens: string[], minN: number, maxN: number): string[] {
  const grams: string[] = [];
  for (let n = minN; n <= maxN; n++) {
    for (let i = 0; i <= tokens.length - n; i++) {
      grams.push(n === 1 ? tokens[i] : tokens.slice(i, i + n).join(' '));
    }
  }
  return grams;
}

export class TextVectorizer {
  public readonly config: VectorizerConfig;
  public vocabulary: Map<string, number> = new Map();
  public reverseVocabulary: string[] = [];
  public idf: Float64Array = new Float64Array(0);

  constructor(config: VectorizerConfig) {
    this.config = config;
  }

  public fitTransform(tokenLists: string[][]): SparseVector[] {
    const nDocs = tokenLists.length;
    const minDf = this.config.minDf ?? 1;
    const [minN, maxN] = this.config.ngramRange;

    const docFreq = new Map<string, number>();
    const docGrams: string[][] = new Array(nDocs);

    for (let d = 0; d < nDocs; d++) {
      const grams = extractNgrams(tokenLists[d], minN, maxN);
      docGrams[d] = grams;
      const seen = new Set(grams);
      for (const gram of seen) {
        docFreq.set(gram, (docFreq.get(gram) ?? 0) + 1);
      }
    }

    // Build deterministic sorted vocabulary
    const keptTerms = Array.from(docFreq.entries())
      .filter(([, df]) => df >= minDf)
      .map(([term]) => term)
      .sort();

    this.vocabulary = new Map();
    this.reverseVocabulary = keptTerms;
    keptTerms.forEach((term, idx) => this.vocabulary.set(term, idx));

    const vocabSize = keptTerms.length;
    this.idf = new Float64Array(vocabSize);

    if (this.config.useTfidf) {
      // Scikit-learn smooth_idf=True formula: log((1 + n) / (1 + df)) + 1
      for (let i = 0; i < vocabSize; i++) {
        const df = docFreq.get(keptTerms[i]) ?? 0;
        this.idf[i] = Math.log((1 + nDocs) / (1 + df)) + 1.0;
      }
    } else {
      this.idf.fill(1.0);
    }

    return docGrams.map((grams) => this.vectorizeGrams(grams));
  }

  public transform(tokenLists: string[][]): SparseVector[] {
    const [minN, maxN] = this.config.ngramRange;
    return tokenLists.map((tokens) => {
      const grams = extractNgrams(tokens, minN, maxN);
      return this.vectorizeGrams(grams);
    });
  }

  private vectorizeGrams(grams: string[]): SparseVector {
    const vec: SparseVector = new Map();
    for (const gram of grams) {
      const idx = this.vocabulary.get(gram);
      if (idx !== undefined) {
        vec.set(idx, (vec.get(idx) ?? 0) + 1);
      }
    }

    if (this.config.useTfidf && vec.size > 0) {
      let normSq = 0;
      for (const [idx, count] of vec.entries()) {
        const val = count * this.idf[idx];
        vec.set(idx, val);
        normSq += val * val;
      }
      if (normSq > 0) {
        const invNorm = 1.0 / Math.sqrt(normSq);
        for (const [idx, val] of vec.entries()) {
          vec.set(idx, val * invNorm);
        }
      }
    }

    return vec;
  }

  public get vocabSize(): number {
    return this.reverseVocabulary.length;
  }
}
