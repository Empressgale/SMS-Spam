import { performance } from 'node:perf_hooks';
import type {
  BenchmarkSummary,
  ClassificationResponse,
  ClassifierId,
  FeatureExtractorId,
  ModelPredictionDetail,
  PipelineBenchmarkResult,
  SmsRecord,
} from '../types/ml.ts';
import { SMS_DATASET } from './dataset.ts';
import { isTrustedNigerianTransaction } from './nigerianWhitelist.ts';
import { preprocessText } from './preprocessing.ts';
import { TextVectorizer, VECTORIZER_CONFIGS } from './vectorizers.ts';
import { CLASSIFIER_METAS, createClassifier, type TextClassifier } from './classifiers.ts';

interface TrainedPipeline {
  id: string;
  featureExtractorId: FeatureExtractorId;
  featureExtractorName: string;
  classifierId: ClassifierId;
  classifierName: string;
  vectorizer: TextVectorizer;
  classifier: TextClassifier;
  benchmark: PipelineBenchmarkResult;
}

// Seeded Mulberry32 PRNG for reproducible stratified 80/20 splits
function createPrng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleWithSeed<T>(items: T[], rng: () => number): T[] {
  const arr = [...items];
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

function stratifiedSplit(
  records: SmsRecord[],
  testRatio: number,
  seed: number
): { train: SmsRecord[]; test: SmsRecord[] } {
  const rng = createPrng(seed);
  const ham = shuffleWithSeed(records.filter((r) => r.v1 === 'ham'), rng);
  const spam = shuffleWithSeed(records.filter((r) => r.v1 === 'spam'), rng);

  const hamTestCount = Math.max(1, Math.round(ham.length * testRatio));
  const spamTestCount = Math.max(1, Math.round(spam.length * testRatio));

  const test = shuffleWithSeed(
    [...ham.slice(0, hamTestCount), ...spam.slice(0, spamTestCount)],
    rng
  );
  const train = shuffleWithSeed(
    [...ham.slice(hamTestCount), ...spam.slice(spamTestCount)],
    rng
  );

  return { train, test };
}

class BenchmarkEngine {
  private trainedPipelines: TrainedPipeline[] = [];
  private latestSummary: BenchmarkSummary | null = null;
  private bestPipeline: TrainedPipeline | null = null;
  private activeDataset: SmsRecord[] = [...SMS_DATASET];

  constructor() {
    this.runBenchmark(42, 0.2);
  }

  public getActiveDataset(): SmsRecord[] {
    return this.activeDataset;
  }

  public retrainWithFeedback(
    feedbackEntries: Array<{ v1: 'ham' | 'spam'; v2: string }>
  ): BenchmarkSummary {
    const mergedMap = new Map<string, SmsRecord>();
    for (const row of SMS_DATASET) {
      mergedMap.set(row.v2.trim(), { ...row });
    }
    let nextId = SMS_DATASET.length + 1;
    for (const fb of feedbackEntries) {
      const normalizedMsg = fb.v2.trim();
      if (!normalizedMsg) continue;
      const existing = mergedMap.get(normalizedMsg);
      if (existing) {
        mergedMap.set(normalizedMsg, { ...existing, v1: fb.v1 });
      } else {
        mergedMap.set(normalizedMsg, {
          id: nextId++,
          v1: fb.v1,
          v2: normalizedMsg,
        });
      }
    }

    this.activeDataset = Array.from(mergedMap.values());
    const currentSeed = this.latestSummary?.seed ?? 42;
    const currentRatio = this.latestSummary?.testRatio ?? 0.2;
    return this.runBenchmark(currentSeed, currentRatio);
  }

  public runBenchmark(seed = 42, testRatio = 0.2): BenchmarkSummary {
    const clampedRatio = Math.min(0.4, Math.max(0.1, testRatio));
    const { train, test } = stratifiedSplit(this.activeDataset, clampedRatio, seed);

    const trainTokens = train.map((r) => preprocessText(r.v2).lemmatizedTokens);
    const testTokens = test.map((r) => preprocessText(r.v2).lemmatizedTokens);

    const yTrain = train.map((r) => (r.v1 === 'spam' ? 1 : 0));
    const yTest = test.map((r) => (r.v1 === 'spam' ? 1 : 0));

    const pipelines: TrainedPipeline[] = [];

    for (const vecConfig of VECTORIZER_CONFIGS) {
      for (const clfMeta of CLASSIFIER_METAS) {
        const vectorizer = new TextVectorizer(vecConfig);
        const classifier = createClassifier(clfMeta.id);

        // Measure total training time: vectorization fitTransform + classifier fit
        const trainStart = performance.now();
        const xTrain = vectorizer.fitTransform(trainTokens);
        classifier.fit(xTrain, yTrain, vectorizer.vocabSize);
        const trainTimeMs = performance.now() - trainStart;

        // Measure inference latency on full test split: vectorization transform + batch prediction
        const inferStart = performance.now();
        const xTest = vectorizer.transform(testTokens);
        const predictions = classifier.predictBatch(xTest);
        const inferenceTotalMs = performance.now() - inferStart;
        const inferencePerMsgUs = (inferenceTotalMs * 1000) / Math.max(test.length, 1);

        let tp = 0;
        let fp = 0;
        let tn = 0;
        let fn = 0;

        for (let i = 0; i < predictions.length; i++) {
          const pred = predictions[i].label === 'spam' ? 1 : 0;
          const actual = yTest[i];
          if (pred === 1 && actual === 1) tp++;
          else if (pred === 1 && actual === 0) fp++;
          else if (pred === 0 && actual === 0) tn++;
          else fn++;
        }

        const total = tp + fp + tn + fn;
        const accuracy = total > 0 ? (tp + tn) / total : 0;
        const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
        const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
        const f1Score =
          precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

        const id = `${vecConfig.id}_${clfMeta.id}`;
        const benchmark: PipelineBenchmarkResult = {
          id,
          featureExtractorId: vecConfig.id,
          featureExtractorName: vecConfig.name,
          classifierId: clfMeta.id,
          classifierName: clfMeta.name,
          accuracy,
          precision,
          recall,
          f1Score,
          confusionMatrix: { tp, fp, tn, fn },
          vocabularySize: vectorizer.vocabSize,
          trainTimeMs: Number(trainTimeMs.toFixed(3)),
          inferenceTotalMs: Number(inferenceTotalMs.toFixed(3)),
          inferencePerMsgUs: Number(inferencePerMsgUs.toFixed(2)),
          isBest: false,
        };

        pipelines.push({
          id,
          featureExtractorId: vecConfig.id,
          featureExtractorName: vecConfig.name,
          classifierId: clfMeta.id,
          classifierName: clfMeta.name,
          vectorizer,
          classifier,
          benchmark,
        });
      }
    }

    // Select best pipeline by F1-Score, tie-break by Accuracy, then lowest inference latency
    pipelines.sort((a, b) => {
      if (Math.abs(b.benchmark.f1Score - a.benchmark.f1Score) > 1e-6) {
        return b.benchmark.f1Score - a.benchmark.f1Score;
      }
      if (Math.abs(b.benchmark.accuracy - a.benchmark.accuracy) > 1e-6) {
        return b.benchmark.accuracy - a.benchmark.accuracy;
      }
      return a.benchmark.inferencePerMsgUs - b.benchmark.inferencePerMsgUs;
    });

    pipelines[0].benchmark.isBest = true;
    this.bestPipeline = pipelines[0];
    this.trainedPipelines = pipelines;

    const hamCount = this.activeDataset.filter((r) => r.v1 === 'ham').length;
    const spamCount = this.activeDataset.length - hamCount;

    this.latestSummary = {
      seed,
      testRatio: clampedRatio,
      totalSamples: this.activeDataset.length,
      trainSamples: train.length,
      testSamples: test.length,
      hamCount,
      spamCount,
      bestPipelineId: pipelines[0].id,
      bestPipelineName: `${pipelines[0].featureExtractorName} + ${pipelines[0].classifierName}`,
      bestF1Score: pipelines[0].benchmark.f1Score,
      bestAccuracy: pipelines[0].benchmark.accuracy,
      executedAt: new Date().toISOString(),
      results: pipelines.map((p) => p.benchmark),
    };

    return this.latestSummary;
  }

  public getSummary(): BenchmarkSummary {
    if (!this.latestSummary) {
      return this.runBenchmark(42, 0.2);
    }
    return this.latestSummary;
  }

  public classify(
    message: string,
    featureExtractorId?: FeatureExtractorId,
    classifierId?: ClassifierId,
    useNigerianWhitelist = true
  ): ClassificationResponse {
    if (!this.bestPipeline) {
      this.runBenchmark(42, 0.2);
    }

    const whitelistEvaluation = isTrustedNigerianTransaction(message);
    const preprocessing = preprocessText(message);
    const allModels: ModelPredictionDetail[] = [];

    for (const pipeline of this.trainedPipelines) {
      const start = performance.now();
      const [vec] = pipeline.vectorizer.transform([preprocessing.lemmatizedTokens]);
      const pred = pipeline.classifier.predictOne(vec);
      const elapsedUs = (performance.now() - start) * 1000;

      allModels.push({
        pipelineId: pipeline.id,
        featureExtractorName: pipeline.featureExtractorName,
        classifierName: pipeline.classifierName,
        prediction: pred.label,
        spamProbability: Number(pred.spamProbability.toFixed(4)),
        hamProbability: Number(pred.hamProbability.toFixed(4)),
        inferenceUs: Number(elapsedUs.toFixed(1)),
        isBestModel: pipeline.id === this.bestPipeline!.id,
      });
    }

    const selectedPipeline =
      (featureExtractorId && classifierId
        ? this.trainedPipelines.find(
            (p) =>
              p.featureExtractorId === featureExtractorId &&
              p.classifierId === classifierId
          )
        : undefined) ?? this.bestPipeline!;

    const [selectedVec] = selectedPipeline.vectorizer.transform([
      preprocessing.lemmatizedTokens,
    ]);
    const topFeatures = selectedPipeline.classifier.explainFeatures(
      selectedVec,
      selectedPipeline.vectorizer.reverseVocabulary,
      8
    );

    const bestModelDetail =
      allModels.find((m) => m.isBestModel) ?? allModels[0];
    const selectedModelDetail =
      allModels.find((m) => m.pipelineId === selectedPipeline.id) ?? bestModelDetail;

    const overrideToHam = useNigerianWhitelist && whitelistEvaluation.isTrusted;
    const finalPrediction = overrideToHam ? 'ham' : selectedModelDetail.prediction;
    const finalConfidence = overrideToHam
      ? 1.0
      : selectedModelDetail.prediction === 'spam'
      ? selectedModelDetail.spamProbability
      : selectedModelDetail.hamProbability;

    return {
      message,
      preprocessing,
      decisionSource: overrideToHam ? 'whitelist_rule' : 'ml_classifier',
      finalPrediction,
      finalConfidence,
      whitelistEnabled: useNigerianWhitelist,
      whitelistEvaluation,
      selectedModel: selectedModelDetail,
      bestModel: bestModelDetail,
      allModels,
      topFeatures,
    };
  }
}

export const benchmarkEngine = new BenchmarkEngine();
