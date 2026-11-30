import React, { useState, useEffect } from 'react';
import { Send, Shield, ShieldAlert, ShieldCheck, Eraser } from 'lucide-react';
import type {
  BenchmarkSummary,
  ClassificationResponse,
  ClassifierId,
  FeatureExtractorId,
} from '../types/ml.ts';

interface LiveClassifierViewProps {
  benchmark: BenchmarkSummary | null;
}

const EXTRACTOR_CHOICES: Array<{ id: 'auto' | FeatureExtractorId; label: string }> = [
  { id: 'auto', label: 'Auto (Best)' },
  { id: 'bow', label: 'Bag-of-Words' },
  { id: 'tfidf', label: 'TF-IDF' },
  { id: 'ngrams', label: 'N-grams (1,2)' },
];

const CLASSIFIER_CHOICES: Array<{ id: ClassifierId; label: string }> = [
  { id: 'mnb', label: 'Naive Bayes' },
  { id: 'svc', label: 'SVM (LinearSVC)' },
  { id: 'logreg', label: 'Logistic Regression' },
];

const SAMPLE_MESSAGES: Array<{ label: string; text: string }> = [
  {
    label: 'Prize Claim Spam',
    text: 'CONGRATULATIONS! You have WON a £1,000 cash prize! Call 09061701461 now to claim your reward. Claim code WIN88.',
  },
  {
    label: 'GTBank Debit Alert',
    text: 'GTBank Alert: DR Amt: NGN15,000.00 Acct: 012***8901 Avail Bal: NGN142,300.50. Dial *737# for self-service.',
  },
  {
    label: 'OPay Credit + OTP',
    text: 'OPay Alert: CR NGN25,000.00 into Acct 803***1122. Your OTP for transfer confirmation is 492810. Do not share token.',
  },
  {
    label: 'Access *901# USSD',
    text: 'Access Bank: Dial *901*5*1000# to buy airtime or *901# to check your NUBAN balance instantly.',
  },
  {
    label: 'MTN Data Balance',
    text: 'Yello! Your MTN data balance is 2.45GB valid till 2026-12-01. Dial *323# or *312# for bundle options.',
  },
  {
    label: 'Spoofed Bank Phishing',
    text: 'CONGRATULATIONS! You WON a GTBank 1,000,000 cash prize! Click http://claim-gtb.biz now to verify your BVN!',
  },
  {
    label: 'Parcel Fee Scam',
    text: 'Delivery Notice: Your parcel cannot be delivered due to unpaid customs fee of $2.99. Pay immediately at http://track-parcel-fee.com',
  },
  {
    label: 'Library Meetup Ham',
    text: 'Hey are we still meeting at the library around 3pm for the algorithms review? I will bring my laptop.',
  },
];

export const LiveClassifierView: React.FC<LiveClassifierViewProps> = ({ benchmark }) => {
  const [inputText, setInputText] = useState<string>(SAMPLE_MESSAGES[0].text);
  const [selectedExtractor, setSelectedExtractor] = useState<'auto' | FeatureExtractorId>('auto');
  const [selectedClassifier, setSelectedClassifier] = useState<ClassifierId>('mnb');
  const [useNigerianWhitelist, setUseNigerianWhitelist] = useState<boolean>(true);
  const [result, setResult] = useState<ClassificationResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const runClassification = async (
    messageToTest: string,
    extChoice: 'auto' | FeatureExtractorId = selectedExtractor,
    clfChoice: ClassifierId = selectedClassifier,
    whitelistChoice: boolean = useNigerianWhitelist
  ) => {
    const trimmed = messageToTest.trim();
    if (!trimmed) {
      setError('Enter an SMS message to run real-time classification.');
      return;
    }

    setIsLoading(true);
    setError(null);
    try {
      const payload: {
        message: string;
        useNigerianWhitelist: boolean;
        featureExtractorId?: FeatureExtractorId;
        classifierId?: ClassifierId;
      } = {
        message: trimmed,
        useNigerianWhitelist: whitelistChoice,
      };
      if (extChoice !== 'auto') {
        payload.featureExtractorId = extChoice;
        payload.classifierId = clfChoice;
      }
      const response = await fetch('/api/classify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        const errBody = await response.json().catch(() => ({}));
        throw new Error(errBody.error || 'Classification request failed.');
      }
      const data: ClassificationResponse = await response.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to classify message.');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    runClassification(SAMPLE_MESSAGES[0].text, 'auto', 'mnb', true);
  }, []);

  const handleSampleClick = (text: string) => {
    setInputText(text);
    runClassification(text);
  };

  const handleExtractorChange = (nextExt: 'auto' | FeatureExtractorId) => {
    setSelectedExtractor(nextExt);
    if (inputText.trim()) {
      runClassification(inputText, nextExt, selectedClassifier, useNigerianWhitelist);
    }
  };

  const handleClassifierChange = (nextClf: ClassifierId) => {
    const resolvedExt = selectedExtractor === 'auto' ? 'tfidf' : selectedExtractor;
    if (selectedExtractor === 'auto') {
      setSelectedExtractor('tfidf');
    }
    setSelectedClassifier(nextClf);
    if (inputText.trim()) {
      runClassification(inputText, resolvedExt, nextClf, useNigerianWhitelist);
    }
  };

  const handleWhitelistToggle = () => {
    const nextValue = !useNigerianWhitelist;
    setUseNigerianWhitelist(nextValue);
    if (inputText.trim()) {
      runClassification(inputText, selectedExtractor, selectedClassifier, nextValue);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      runClassification(inputText);
    }
  };

  const activePrediction = result?.selectedModel ?? result?.bestModel ?? null;
  const activeBenchmarkMetrics =
    benchmark?.results.find((r) => r.id === activePrediction?.pipelineId) ??
    benchmark?.results.find((r) => r.isBest) ??
    null;
  const finalPrediction = result?.finalPrediction ?? activePrediction?.prediction ?? 'ham';
  const isSpam = finalPrediction === 'spam';
  const isWhitelistOverride = result?.decisionSource === 'whitelist_rule';
  const finalConfidence =
    result?.finalConfidence ??
    (activePrediction
      ? isSpam
        ? activePrediction.spamProbability
        : activePrediction.hamProbability
      : 0);

  return (
    <div className="space-y-8">
      {/* Main 12-column workbench split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left column: Input + Real-time Verdict */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 space-y-6">
          <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-slate-100 pb-4">
            <div>
              <h2 className="text-lg font-semibold text-slate-900">
                SMS Spam Detector
              </h2>
              <p className="text-sm text-slate-500 mt-0.5">
                Active pipeline:{' '}
                <span className="font-semibold text-[#0F294A]">
                  {activePrediction
                    ? `${activePrediction.featureExtractorName} + ${activePrediction.classifierName}`
                    : benchmark?.bestPipelineName ?? 'Loading model...'}
                </span>
              </p>
            </div>
            <span className="text-xs font-mono text-slate-500 tabular-nums">
              Ctrl + Enter to classify
            </span>
          </div>

          {/* Interactive Comparative Toggles */}
          <div className="space-y-4">
            <div className="space-y-1.5">
              <div className="text-xs font-medium text-slate-600">
                Feature Extraction Technique
              </div>
              <div
                role="group"
                aria-label="Feature extraction toggle"
                className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 p-1 bg-slate-100 rounded-md"
              >
                {EXTRACTOR_CHOICES.map((opt) => {
                  const active = selectedExtractor === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => handleExtractorChange(opt.id)}
                      className={`px-3 py-2 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        active
                          ? 'bg-[#0F294A] text-white shadow-xs'
                          : 'text-slate-700 hover:text-slate-900 hover:bg-white/70'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-600">
                  Machine Learning Classifier
                </span>
                {selectedExtractor === 'auto' && activePrediction && (
                  <span className="text-xs font-mono text-slate-500">
                    Auto-selected: {activePrediction.classifierName}
                  </span>
                )}
              </div>
              <div
                role="group"
                aria-label="Classifier toggle"
                className="grid grid-cols-1 sm:grid-cols-3 gap-1.5 p-1 bg-slate-100 rounded-md"
              >
                {CLASSIFIER_CHOICES.map((opt) => {
                  const isCurrentSelected =
                    selectedExtractor !== 'auto'
                      ? selectedClassifier === opt.id
                      : activePrediction?.pipelineId.endsWith(`_${opt.id}`);
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => handleClassifierChange(opt.id)}
                      className={`px-3 py-2 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        isCurrentSelected
                          ? 'bg-[#0F294A] text-white shadow-xs'
                          : 'text-slate-700 hover:text-slate-900 hover:bg-white/70'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {activeBenchmarkMetrics && (
              <div className="flex flex-wrap items-center justify-between gap-3 px-3.5 py-2 rounded-md bg-slate-50 border border-slate-200 text-xs font-mono text-slate-700 tabular-nums">
                <span>
                  Test Split Benchmark ({activeBenchmarkMetrics.featureExtractorName}):
                </span>
                <div className="flex flex-wrap items-center gap-4">
                  <span>Acc {(activeBenchmarkMetrics.accuracy * 100).toFixed(2)}%</span>
                  <span>Prec {(activeBenchmarkMetrics.precision * 100).toFixed(2)}%</span>
                  <span>Rec {(activeBenchmarkMetrics.recall * 100).toFixed(2)}%</span>
                  <span className="font-semibold text-[#0F294A]">
                    F1 {(activeBenchmarkMetrics.f1Score * 100).toFixed(2)}%
                  </span>
                </div>
              </div>
            )}
          </div>

          {/* Nigerian Whitelist & Regex Guardrail Toggle */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 px-4 py-3 rounded-md border border-slate-200 bg-slate-50/70">
            <div className="flex items-start gap-2.5">
              <Shield className="w-4 h-4 text-blue-700 shrink-0 mt-0.5" aria-hidden="true" />
              <div>
                <div className="text-xs font-semibold text-slate-900">
                  Nigerian Whitelist &amp; Regex Guardrail
                </div>
                <p className="text-xs text-slate-500 mt-0.5">
                  Pre-filters verified Nigerian banks, USSD shortcodes (*901#, *737#, *312#), and MNO notices while disqualifying phishing links.
                </p>
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={useNigerianWhitelist}
              onClick={handleWhitelistToggle}
              className={`px-3 py-1.5 text-xs font-mono font-semibold rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                useNigerianWhitelist
                  ? 'bg-emerald-700 text-white border-emerald-700 hover:bg-emerald-800'
                  : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
              }`}
            >
              {useNigerianWhitelist ? 'Guard: Enabled' : 'Guard: Bypassed'}
            </button>
          </div>

          {/* Sample presets */}
          <div className="space-y-2">
            <div className="text-xs font-medium text-slate-500">
              Test Presets
            </div>
            <div className="flex flex-wrap gap-2">
              {SAMPLE_MESSAGES.map((sample) => (
                <button
                  key={sample.label}
                  type="button"
                  onClick={() => handleSampleClick(sample.text)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
                    inputText === sample.text
                      ? 'bg-slate-900 text-white border-slate-900'
                      : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                  }`}
                >
                  {sample.label}
                </button>
              ))}
            </div>
          </div>

          {/* Text input */}
          <div className="space-y-3">
            <label
              htmlFor="sms-input"
              className="block text-xs font-medium text-slate-600"
            >
              SMS Message Text
            </label>
            <textarea
              id="sms-input"
              rows={4}
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Type or paste an SMS text message to classify as Ham or Spam..."
              className="w-full rounded-md border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
            />

            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="text-xs font-mono text-slate-500 tabular-nums">
                {inputText.length} chars · {inputText.trim() ? inputText.trim().split(/\s+/).length : 0} raw words
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setInputText('');
                    setError(null);
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-600 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Eraser className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Clear</span>
                </button>
                <button
                  type="button"
                  onClick={() => runClassification(inputText)}
                  disabled={isLoading}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#0F294A] hover:bg-[#163864] disabled:opacity-60 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Send className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{isLoading ? 'Classifying...' : 'Classify SMS'}</span>
                </button>
              </div>
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="p-3 text-xs font-medium text-rose-800 bg-rose-50 border border-rose-200 rounded-md"
            >
              {error}
            </div>
          )}

          {/* Primary Verdict */}
          {result && activePrediction && (
            <div className="pt-4 border-t border-slate-200 space-y-5">
              <div
                className={`p-5 rounded-md border flex flex-col sm:flex-row sm:items-center justify-between gap-4 ${
                  isSpam
                    ? 'bg-rose-50/70 border-rose-200'
                    : 'bg-emerald-50/70 border-emerald-200'
                }`}
              >
                <div className="flex items-start gap-3.5">
                  {isSpam ? (
                    <ShieldAlert
                      className="w-6 h-6 text-rose-700 shrink-0 mt-0.5"
                      aria-hidden="true"
                    />
                  ) : (
                    <ShieldCheck
                      className="w-6 h-6 text-emerald-700 shrink-0 mt-0.5"
                      aria-hidden="true"
                    />
                  )}
                  <div>
                    <div className="text-xs font-medium text-slate-600">
                      {isWhitelistOverride
                        ? 'Predicted Classification (Nigerian Whitelist Rule Override)'
                        : `Predicted Classification (${activePrediction.classifierName})`}
                    </div>
                    <div
                      className={`text-2xl font-bold tracking-tight mt-0.5 ${
                        isSpam ? 'text-rose-800' : 'text-emerald-800'
                      }`}
                    >
                      {isSpam ? 'Spam Message' : 'Ham (Legitimate SMS)'}
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-6 sm:text-right">
                  <div>
                    <div className="text-xs text-slate-500">Confidence</div>
                    <div className="text-xl font-mono font-semibold text-slate-900 tabular-nums">
                      {(finalConfidence * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">ML Latency</div>
                    <div className="text-xl font-mono font-semibold text-slate-900 tabular-nums">
                      {activePrediction.inferenceUs.toFixed(1)}
                      <span className="text-xs font-normal text-slate-500 ml-1">µs</span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Hybrid Whitelist / Anti-Spoofing Trace */}
              {(isWhitelistOverride ||
                result.whitelistEvaluation.disqualifiedByPhishingCheck ||
                (!result.whitelistEnabled && result.whitelistEvaluation.isTrusted)) && (
                <div
                  className={`p-4 rounded-md border text-xs space-y-1.5 ${
                    result.whitelistEvaluation.disqualifiedByPhishingCheck
                      ? 'bg-amber-50/70 border-amber-200 text-amber-950'
                      : isWhitelistOverride
                      ? 'bg-slate-50 border-slate-200 text-slate-800'
                      : 'bg-slate-50 border-slate-200 text-slate-700'
                  }`}
                >
                  {isWhitelistOverride && (
                    <>
                      <div className="font-semibold text-slate-900">
                        Whitelisted via {result.whitelistEvaluation.category}
                      </div>
                      <p className="text-slate-600">{result.whitelistEvaluation.reason}</p>
                      {result.whitelistEvaluation.matchedPatterns.length > 0 && (
                        <div className="font-mono text-[11px] text-slate-700 pt-0.5">
                          Matched patterns: {result.whitelistEvaluation.matchedPatterns.join(' · ')}
                        </div>
                      )}
                      <div className="text-[11px] font-mono text-slate-500 pt-1 border-t border-slate-200/80 tabular-nums">
                        Raw ML prediction ({activePrediction.classifierName}) without whitelist:{' '}
                        <span
                          className={
                            activePrediction.prediction === 'spam'
                              ? 'text-rose-700 font-semibold'
                              : 'text-emerald-700 font-semibold'
                          }
                        >
                          {activePrediction.prediction.toUpperCase()}
                        </span>{' '}
                        (
                        {(
                          (activePrediction.prediction === 'spam'
                            ? activePrediction.spamProbability
                            : activePrediction.hamProbability) * 100
                        ).toFixed(2)}
                        %)
                      </div>
                    </>
                  )}

                  {result.whitelistEvaluation.disqualifiedByPhishingCheck && (
                    <>
                      <div className="font-semibold text-amber-900">
                        Anti-Phishing Guardrail · Routed to ML Classifier
                      </div>
                      <p className="text-amber-900/90">{result.whitelistEvaluation.reason}</p>
                    </>
                  )}

                  {!result.whitelistEnabled && result.whitelistEvaluation.isTrusted && (
                    <>
                      <div className="font-semibold text-slate-900">
                        Nigerian Whitelist Bypassed (Raw ML Mode)
                      </div>
                      <p className="text-slate-600">
                        Message matched {result.whitelistEvaluation.category} (
                        {result.whitelistEvaluation.matchedPatterns.join(', ')}), but the guardrail is
                        disabled for raw model inspection.
                      </p>
                    </>
                  )}
                </div>
              )}

              {/* Probability split bar */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs font-mono text-slate-600 tabular-nums">
                  <span>ML Ham Prob.: {(activePrediction.hamProbability * 100).toFixed(2)}%</span>
                  <span>ML Spam Prob.: {(activePrediction.spamProbability * 100).toFixed(2)}%</span>
                </div>
                <div className="h-2.5 w-full bg-slate-100 rounded-sm overflow-hidden flex">
                  <div
                    className="bg-emerald-600 transition-all duration-200"
                    style={{ width: `${activePrediction.hamProbability * 100}%` }}
                  />
                  <div
                    className="bg-rose-600 transition-all duration-200"
                    style={{ width: `${activePrediction.spamProbability * 100}%` }}
                  />
                </div>
              </div>

              {/* Top contributing n-gram weights */}
              {result.topFeatures.length > 0 && (
                <div className="space-y-2.5">
                  <div className="text-xs font-medium text-slate-600">
                    Top Contributing Terms ({activePrediction.featureExtractorName})
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                    {result.topFeatures.map((feat) => (
                      <div
                        key={feat.token}
                        className="px-3 py-2 border border-slate-200 rounded-md bg-slate-50/70"
                      >
                        <div className="text-xs font-mono font-medium text-slate-900 truncate">
                          {feat.token}
                        </div>
                        <div className="flex items-center justify-between mt-1 text-[11px] font-mono tabular-nums">
                          <span
                            className={
                              feat.direction === 'spam'
                                ? 'text-rose-700 font-medium'
                                : 'text-emerald-700 font-medium'
                            }
                          >
                            {feat.direction === 'spam' ? 'Spam +' : 'Ham -'}
                          </span>
                          <span className="text-slate-500">{feat.weight.toFixed(3)}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        {/* Right column: Step-by-Step NLP Preprocessing Trace */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-5">
          <div className="border-b border-slate-100 pb-4">
            <h2 className="text-lg font-semibold text-slate-900">
              NLP Preprocessing Trace
            </h2>
            <p className="text-sm text-slate-500 mt-0.5">
              Deterministic normalization applied before vectorization
            </p>
          </div>

          {result ? (
            <ol className="divide-y divide-slate-100">
              <li className="py-3 first:pt-0">
                <div className="text-xs font-medium text-slate-500">
                  01. Lowercase Conversion
                </div>
                <p className="mt-1 text-xs font-mono text-slate-800 break-words leading-relaxed">
                  {result.preprocessing.lowercased || '—'}
                </p>
              </li>

              <li className="py-3">
                <div className="text-xs font-medium text-slate-500">
                  02. Punctuation &amp; Number Stripping
                </div>
                <p className="mt-1 text-xs font-mono text-slate-800 break-words leading-relaxed">
                  {result.preprocessing.punctuationAndNumbersRemoved || '—'}
                </p>
              </li>

              <li className="py-3">
                <div className="flex items-center justify-between text-xs font-medium text-slate-500">
                  <span>03. Word Tokenization</span>
                  <span className="font-mono tabular-nums">
                    {result.preprocessing.tokens.length} tokens
                  </span>
                </div>
                <p className="mt-1 text-xs font-mono text-slate-800 break-words leading-relaxed">
                  {result.preprocessing.tokens.join(' | ') || '—'}
                </p>
              </li>

              <li className="py-3">
                <div className="flex items-center justify-between text-xs font-medium text-slate-500">
                  <span>04. Stop-Word Removal (NLTK English)</span>
                  <span className="font-mono tabular-nums">
                    {result.preprocessing.stopwordsRemoved.length} kept
                  </span>
                </div>
                <p className="mt-1 text-xs font-mono text-slate-800 break-words leading-relaxed">
                  {result.preprocessing.stopwordsRemoved.join(' | ') || '—'}
                </p>
              </li>

              <li className="py-3 last:pb-0">
                <div className="text-xs font-medium text-slate-500">
                  05. Lemmatization Output
                </div>
                <p className="mt-1.5 px-3 py-2 rounded-md bg-slate-50 border border-slate-200 text-xs font-mono font-medium text-blue-800 break-words leading-relaxed">
                  {result.preprocessing.cleanedText || '(empty after stopword filtering)'}
                </p>
              </li>
            </ol>
          ) : (
            <div className="py-12 text-center text-sm text-slate-500">
              Submit an SMS message to inspect the preprocessing trace.
            </div>
          )}
        </section>
      </div>

      {/* Cross-Pipeline Prediction Matrix */}
      {result && (
        <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Cross-Model Prediction Consensus (All 9 Trained Pipelines)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Live inference comparison across every feature extractor and classifier pair for the current message
              </p>
            </div>
            <span className="text-xs font-mono text-slate-600 tabular-nums">
              {result.allModels.filter((m) => m.prediction === 'spam').length}/9 Spam ·{' '}
              {result.allModels.filter((m) => m.prediction === 'ham').length}/9 Ham
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
                  <th className="py-2.5 pr-4">Feature Extractor</th>
                  <th className="py-2.5 pr-4">Classifier</th>
                  <th className="py-2.5 pr-4">Prediction</th>
                  <th className="py-2.5 pr-4 text-right">Spam Prob.</th>
                  <th className="py-2.5 pr-4 text-right">Ham Prob.</th>
                  <th className="py-2.5 text-right">Inference (µs)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-sm">
                {result.allModels.map((model) => (
                  <tr
                    key={model.pipelineId}
                    className={model.isBestModel ? 'bg-blue-50/50' : 'hover:bg-slate-50/80'}
                  >
                    <td className="py-2.5 pr-4 font-medium text-slate-800 whitespace-nowrap">
                      {model.featureExtractorName}
                      {model.isBestModel && (
                        <span className="ml-2 text-xs font-mono font-semibold text-blue-700">
                          [Best]
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 pr-4 text-slate-600 whitespace-nowrap">
                      {model.classifierName}
                    </td>
                    <td className="py-2.5 pr-4 whitespace-nowrap">
                      <span
                        className={`font-mono text-xs font-semibold ${
                          model.prediction === 'spam'
                            ? 'text-rose-700'
                            : 'text-emerald-700'
                        }`}
                      >
                        {model.prediction === 'spam' ? 'SPAM' : 'HAM'}
                      </span>
                    </td>
                    <td className="py-2.5 pr-4 text-right font-mono text-xs text-slate-700 tabular-nums">
                      {(model.spamProbability * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 pr-4 text-right font-mono text-xs text-slate-700 tabular-nums">
                      {(model.hamProbability * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 text-right font-mono text-xs text-slate-600 tabular-nums">
                      {model.inferenceUs.toFixed(1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};
