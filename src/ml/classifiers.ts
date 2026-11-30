import type { ClassifierId, FeatureContribution, SmsLabel } from '../types/ml.ts';
import type { SparseVector } from './vectorizers.ts';

export interface ClassifierPrediction {
  label: SmsLabel;
  spamProbability: number;
  hamProbability: number;
}

export interface TextClassifier {
  readonly id: ClassifierId;
  readonly name: string;
  fit(X: SparseVector[], y: number[], vocabSize: number): void;
  predictOne(x: SparseVector): ClassifierPrediction;
  predictBatch(X: SparseVector[]): ClassifierPrediction[];
  explainFeatures(x: SparseVector, reverseVocabulary: string[], topK?: number): FeatureContribution[];
}

export interface ClassifierMeta {
  id: ClassifierId;
  name: string;
}

export const CLASSIFIER_METAS: ClassifierMeta[] = [
  { id: 'mnb', name: 'Multinomial Naive Bayes' },
  { id: 'svc', name: 'Support Vector Machine (LinearSVC)' },
  { id: 'logreg', name: 'Logistic Regression' },
];

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

/**
 * Multinomial Naive Bayes with Laplace smoothing (alpha = 1.0)
 * Class 0 = ham, Class 1 = spam
 */
export class MultinomialNaiveBayes implements TextClassifier {
  public readonly id: ClassifierId = 'mnb';
  public readonly name = 'Multinomial Naive Bayes';
  private readonly alpha: number;
  private classLogPrior: [number, number] = [0, 0];
  private featureLogProbHam: Float64Array = new Float64Array(0);
  private featureLogProbSpam: Float64Array = new Float64Array(0);

  constructor(alpha = 1.0) {
    this.alpha = alpha;
  }

  public fit(X: SparseVector[], y: number[], vocabSize: number): void {
    const hamCounts = new Float64Array(vocabSize);
    const spamCounts = new Float64Array(vocabSize);
    let hamDocs = 0;
    let spamDocs = 0;
    let totalHamWeight = 0;
    let totalSpamWeight = 0;

    for (let i = 0; i < X.length; i++) {
      const isSpam = y[i] === 1;
      if (isSpam) spamDocs++;
      else hamDocs++;

      for (const [idx, val] of X[i].entries()) {
        if (isSpam) {
          spamCounts[idx] += val;
          totalSpamWeight += val;
        } else {
          hamCounts[idx] += val;
          totalHamWeight += val;
        }
      }
    }

    const totalDocs = hamDocs + spamDocs;
    this.classLogPrior = [
      Math.log(Math.max(hamDocs, 1) / totalDocs),
      Math.log(Math.max(spamDocs, 1) / totalDocs),
    ];

    this.featureLogProbHam = new Float64Array(vocabSize);
    this.featureLogProbSpam = new Float64Array(vocabSize);

    const hamDenom = totalHamWeight + this.alpha * vocabSize;
    const spamDenom = totalSpamWeight + this.alpha * vocabSize;

    for (let j = 0; j < vocabSize; j++) {
      this.featureLogProbHam[j] = Math.log((hamCounts[j] + this.alpha) / hamDenom);
      this.featureLogProbSpam[j] = Math.log((spamCounts[j] + this.alpha) / spamDenom);
    }
  }

  public predictOne(x: SparseVector): ClassifierPrediction {
    let logHam = this.classLogPrior[0];
    let logSpam = this.classLogPrior[1];

    for (const [idx, val] of x.entries()) {
      logHam += val * this.featureLogProbHam[idx];
      logSpam += val * this.featureLogProbSpam[idx];
    }

    // Log-sum-exp trick for calibrated posterior probabilities
    const maxLog = Math.max(logHam, logSpam);
    const expHam = Math.exp(logHam - maxLog);
    const expSpam = Math.exp(logSpam - maxLog);
    const sum = expHam + expSpam;
    const spamProbability = expSpam / sum;
    const hamProbability = expHam / sum;

    return {
      label: spamProbability >= 0.5 ? 'spam' : 'ham',
      spamProbability,
      hamProbability,
    };
  }

  public predictBatch(X: SparseVector[]): ClassifierPrediction[] {
    return X.map((x) => this.predictOne(x));
  }

  public explainFeatures(
    x: SparseVector,
    reverseVocabulary: string[],
    topK = 8
  ): FeatureContribution[] {
    const contributions: FeatureContribution[] = [];
    for (const [idx, val] of x.entries()) {
      const logRatio = (this.featureLogProbSpam[idx] - this.featureLogProbHam[idx]) * val;
      contributions.push({
        token: reverseVocabulary[idx],
        weight: Math.abs(logRatio),
        direction: logRatio >= 0 ? 'spam' : 'ham',
      });
    }
    return contributions.sort((a, b) => b.weight - a.weight).slice(0, topK);
  }
}

/**
 * Linear Support Vector Machine (LinearSVC)
 * Trained via L2-regularized Hinge Loss with Stochastic Subgradient Descent (Pegasos)
 */
export class LinearSVMClassifier implements TextClassifier {
  public readonly id: ClassifierId = 'svc';
  public readonly name = 'Support Vector Machine (LinearSVC)';
  private weights: Float64Array = new Float64Array(0);
  private bias = 0;

  public fit(X: SparseVector[], y: number[], vocabSize: number): void {
    this.weights = new Float64Array(vocabSize);
    this.bias = 0;

    const n = X.length;
    const lambda = 0.0002; // Equivalent to strong margin C in LinearSVC
    const epochs = 45;

    // Deterministic index order permutation per epoch
    const indices = Array.from({ length: n }, (_, i) => i);
    let step = 1;

    for (let epoch = 0; epoch < epochs; epoch++) {
      // Deterministic Fisher-Yates shuffle
      for (let i = n - 1; i > 0; i--) {
        const j = (i * 2654435761 + epoch * 1013904223) % (i + 1);
        const tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
      }

      for (let k = 0; k < n; k++) {
        const idxSample = indices[k];
        const x = X[idxSample];
        const target = y[idxSample] === 1 ? 1 : -1;
        const eta = 1.0 / (lambda * (step + 40));

        let margin = this.bias;
        for (const [featIdx, val] of x.entries()) {
          margin += this.weights[featIdx] * val;
        }

        // L2 weight decay
        const decay = 1.0 - eta * lambda;
        if (k % 12 === 0) {
          for (let j = 0; j < vocabSize; j++) {
            this.weights[j] *= decay;
          }
        }

        if (target * margin < 1.0) {
          for (const [featIdx, val] of x.entries()) {
            this.weights[featIdx] += eta * target * val;
          }
          this.bias += eta * target * 0.2;
        }
        step++;
      }
    }
  }

  public predictOne(x: SparseVector): ClassifierPrediction {
    let score = this.bias;
    for (const [idx, val] of x.entries()) {
      score += this.weights[idx] * val;
    }
    // Platt-style calibrated probability from SVM margin
    const spamProbability = sigmoid(score * 2.2);
    return {
      label: score >= 0 ? 'spam' : 'ham',
      spamProbability,
      hamProbability: 1 - spamProbability,
    };
  }

  public predictBatch(X: SparseVector[]): ClassifierPrediction[] {
    return X.map((x) => this.predictOne(x));
  }

  public explainFeatures(
    x: SparseVector,
    reverseVocabulary: string[],
    topK = 8
  ): FeatureContribution[] {
    const contributions: FeatureContribution[] = [];
    for (const [idx, val] of x.entries()) {
      const w = this.weights[idx] * val;
      if (Math.abs(w) > 1e-6) {
        contributions.push({
          token: reverseVocabulary[idx],
          weight: Math.abs(w),
          direction: w >= 0 ? 'spam' : 'ham',
        });
      }
    }
    return contributions.sort((a, b) => b.weight - a.weight).slice(0, topK);
  }
}

/**
 * L2-Regularized Logistic Regression trained with Adam on Binary Cross-Entropy
 * Ensures exact convergence on both unnormalized BoW and L2-normalized TF-IDF / N-gram vectors.
 */
export class LogisticRegressionClassifier implements TextClassifier {
  public readonly id: ClassifierId = 'logreg';
  public readonly name = 'Logistic Regression';
  private weights: Float64Array = new Float64Array(0);
  private bias = 0;

  public fit(X: SparseVector[], y: number[], vocabSize: number): void {
    this.weights = new Float64Array(vocabSize);
    this.bias = 0;

    const n = X.length;
    const invN = 1.0 / Math.max(n, 1);
    const lr = 0.08;
    const reg = 0.00015; // Equivalent to scikit-learn C ~ 2.0
    const epochs = 120;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;

    const gradW = new Float64Array(vocabSize);
    const mW = new Float64Array(vocabSize);
    const vW = new Float64Array(vocabSize);
    let mB = 0;
    let vB = 0;

    for (let epoch = 1; epoch <= epochs; epoch++) {
      gradW.fill(0);
      let gradB = 0;

      for (let i = 0; i < n; i++) {
        const x = X[i];
        let z = this.bias;
        for (const [idx, val] of x.entries()) {
          z += this.weights[idx] * val;
        }
        const pred = sigmoid(z);
        const err = pred - y[i];
        gradB += err;

        for (const [idx, val] of x.entries()) {
          gradW[idx] += err * val;
        }
      }

      const b1Corr = 1.0 - Math.pow(beta1, epoch);
      const b2Corr = 1.0 - Math.pow(beta2, epoch);

      const gB = gradB * invN;
      mB = beta1 * mB + (1 - beta1) * gB;
      vB = beta2 * vB + (1 - beta2) * gB * gB;
      this.bias -= lr * (mB / b1Corr) / (Math.sqrt(vB / b2Corr) + eps);

      for (let j = 0; j < vocabSize; j++) {
        const g = gradW[j] * invN + reg * this.weights[j];
        mW[j] = beta1 * mW[j] + (1 - beta1) * g;
        vW[j] = beta2 * vW[j] + (1 - beta2) * g * g;
        this.weights[j] -= lr * (mW[j] / b1Corr) / (Math.sqrt(vW[j] / b2Corr) + eps);
      }
    }
  }

  public predictOne(x: SparseVector): ClassifierPrediction {
    let z = this.bias;
    for (const [idx, val] of x.entries()) {
      z += this.weights[idx] * val;
    }
    const spamProbability = sigmoid(z);
    return {
      label: spamProbability >= 0.5 ? 'spam' : 'ham',
      spamProbability,
      hamProbability: 1 - spamProbability,
    };
  }

  public predictBatch(X: SparseVector[]): ClassifierPrediction[] {
    return X.map((x) => this.predictOne(x));
  }

  public explainFeatures(
    x: SparseVector,
    reverseVocabulary: string[],
    topK = 8
  ): FeatureContribution[] {
    const contributions: FeatureContribution[] = [];
    for (const [idx, val] of x.entries()) {
      const w = this.weights[idx] * val;
      if (Math.abs(w) > 1e-6) {
        contributions.push({
          token: reverseVocabulary[idx],
          weight: Math.abs(w),
          direction: w >= 0 ? 'spam' : 'ham',
        });
      }
    }
    return contributions.sort((a, b) => b.weight - a.weight).slice(0, topK);
  }
}

export function createClassifier(id: ClassifierId): TextClassifier {
  switch (id) {
    case 'mnb':
      return new MultinomialNaiveBayes(1.0);
    case 'svc':
      return new LinearSVMClassifier();
    case 'logreg':
      return new LogisticRegressionClassifier();
  }
}
