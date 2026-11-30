export type SmsLabel = 'ham' | 'spam';

export interface SmsRecord {
  id: number;
  v1: SmsLabel;
  v2: string;
}

export type FeatureExtractorId = 'bow' | 'tfidf' | 'ngrams';
export type ClassifierId = 'mnb' | 'svc' | 'logreg';

export interface PreprocessingTrace {
  original: string;
  lowercased: string;
  punctuationAndNumbersRemoved: string;
  tokens: string[];
  stopwordsRemoved: string[];
  lemmatizedTokens: string[];
  cleanedText: string;
}

export interface ConfusionMatrix {
  tp: number; // Predicted spam, actual spam
  fp: number; // Predicted spam, actual ham
  tn: number; // Predicted ham, actual ham
  fn: number; // Predicted ham, actual spam
}

export interface PipelineBenchmarkResult {
  id: string;
  featureExtractorId: FeatureExtractorId;
  featureExtractorName: string;
  classifierId: ClassifierId;
  classifierName: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  confusionMatrix: ConfusionMatrix;
  vocabularySize: number;
  trainTimeMs: number;
  inferenceTotalMs: number;
  inferencePerMsgUs: number;
  isBest: boolean;
}

export interface BenchmarkSummary {
  seed: number;
  testRatio: number;
  totalSamples: number;
  trainSamples: number;
  testSamples: number;
  hamCount: number;
  spamCount: number;
  bestPipelineId: string;
  bestPipelineName: string;
  bestF1Score: number;
  bestAccuracy: number;
  executedAt: string;
  results: PipelineBenchmarkResult[];
}

export interface FeatureContribution {
  token: string;
  weight: number;
  direction: 'spam' | 'ham';
}

export interface ModelPredictionDetail {
  pipelineId: string;
  featureExtractorName: string;
  classifierName: string;
  prediction: SmsLabel;
  spamProbability: number;
  hamProbability: number;
  inferenceUs: number;
  isBestModel: boolean;
}

export interface WhitelistEvaluationInfo {
  isTrusted: boolean;
  category: string;
  reason: string;
  matchedPatterns: string[];
  disqualifiedByPhishingCheck: boolean;
}

export interface ClassificationResponse {
  message: string;
  preprocessing: PreprocessingTrace;
  decisionSource: 'whitelist_rule' | 'ml_classifier';
  finalPrediction: SmsLabel;
  finalConfidence: number;
  whitelistEnabled: boolean;
  whitelistEvaluation: WhitelistEvaluationInfo;
  selectedModel: ModelPredictionDetail;
  bestModel: ModelPredictionDetail;
  allModels: ModelPredictionDetail[];
  topFeatures: FeatureContribution[];
}

export interface DeliverableFileMeta {
  filename: string;
  title: string;
  language: 'python' | 'json' | 'text' | 'markdown' | 'csv';
  description: string;
  sizeBytes: number;
}

export interface AdminFeedbackEntry {
  timestamp: string;
  v1: SmsLabel;
  v2: string;
  previousPrediction: SmsLabel | 'unknown';
  adminNote: string;
}

export interface ClassificationLogEntry {
  timestamp: string;
  message: string;
  predictedLabel: SmsLabel;
  confidence: number;
  featureExtractor: string;
  classifier: string;
  pipelineId: string;
}

export interface AdminStatusResponse {
  authenticated: boolean;
  adminEmail?: string | null;
  feedbackCount: number;
  pendingBulkCount: number;
  classificationLogCount: number;
}

export interface AdminFeedbackSubmitResponse {
  entry: AdminFeedbackEntry;
  retrained: boolean;
  benchmark?: BenchmarkSummary;
  feedbackCount: number;
  pendingBulkCount: number;
}
