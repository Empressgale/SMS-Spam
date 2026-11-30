import React, { useMemo, useState } from 'react';
import { ArrowUpDown, Download } from 'lucide-react';
import type { BenchmarkSummary, PipelineBenchmarkResult } from '../types/ml.ts';

interface BenchmarkMatrixViewProps {
  benchmark: BenchmarkSummary | null;
}

type SortKey =
  | 'f1Score'
  | 'accuracy'
  | 'precision'
  | 'recall'
  | 'trainTimeMs'
  | 'inferencePerMsgUs';

type ChartMetricKey = 'f1Score' | 'accuracy' | 'precision' | 'recall';

const EXTRACTOR_SHORT: Record<string, string> = {
  bow: 'Bag-of-Words',
  tfidf: 'TF-IDF',
  ngrams: 'N-grams (1,2)',
};

const CLASSIFIER_COLORS: Record<string, { label: string; fill: string }> = {
  mnb: { label: 'Multinomial NB', fill: '#1D4ED8' },
  svc: { label: 'Linear SVC', fill: '#0F766E' },
  logreg: { label: 'Logistic Regression', fill: '#D97706' },
};

export const BenchmarkMatrixView: React.FC<BenchmarkMatrixViewProps> = ({ benchmark }) => {
  const [sortKey, setSortKey] = useState<SortKey>('f1Score');
  const [sortAsc, setSortAsc] = useState<boolean>(false);
  const [chartMetric, setChartMetric] = useState<ChartMetricKey>('f1Score');
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const sortedResults = useMemo(() => {
    if (!benchmark) return [];
    const copy = [...benchmark.results];
    copy.sort((a, b) => {
      const diff = a[sortKey] - b[sortKey];
      return sortAsc ? diff : -diff;
    });
    return copy;
  }, [benchmark, sortKey, sortAsc]);

  const inspectedPipeline: PipelineBenchmarkResult | null = useMemo(() => {
    if (!benchmark || benchmark.results.length === 0) return null;
    if (selectedId) {
      const found = benchmark.results.find((r) => r.id === selectedId);
      if (found) return found;
    }
    return benchmark.results[0];
  }, [benchmark, selectedId]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      // Lower is better for runtime metrics
      setSortAsc(key === 'trainTimeMs' || key === 'inferencePerMsgUs');
    }
  };

  const handleExportCsv = () => {
    if (!benchmark) return;
    const headers = [
      'Feature Extraction',
      'Classifier',
      'Accuracy',
      'Precision',
      'Recall',
      'F1-Score',
      'Vocab Size',
      'Train Time (ms)',
      'Inference Total (ms)',
      'Latency (us/msg)',
    ];
    const rows = sortedResults.map((r) => [
      `"${r.featureExtractorName}"`,
      `"${r.classifierName}"`,
      r.accuracy.toFixed(4),
      r.precision.toFixed(4),
      r.recall.toFixed(4),
      r.f1Score.toFixed(4),
      r.vocabularySize,
      r.trainTimeMs.toFixed(3),
      r.inferenceTotalMs.toFixed(3),
      r.inferencePerMsgUs.toFixed(2),
    ]);
    const csv = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `sms_spam_benchmark_seed${benchmark.seed}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  if (!benchmark) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-12 text-center text-sm text-slate-500">
        Computing 9-pipeline comparative benchmark...
      </div>
    );
  }

  // Group data for SVG grouped bar chart (3 extractors x 3 classifiers)
  const extractorOrder = ['bow', 'tfidf', 'ngrams'] as const;
  const classifierOrder = ['mnb', 'svc', 'logreg'] as const;

  const maxTrainMs = Math.max(...benchmark.results.map((r) => r.trainTimeMs), 1);
  const maxLatencyUs = Math.max(...benchmark.results.map((r) => r.inferencePerMsgUs), 1);

  return (
    <div className="space-y-8">
      {/* Summary Comparison Table */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Comparative Evaluation Summary Table
            </h2>
            <p className="text-sm text-slate-500 mt-0.5">
              Stratified {Math.round((1 - benchmark.testRatio) * 100)}/{Math.round(benchmark.testRatio * 100)} split ({benchmark.trainSamples} train / {benchmark.testSamples} test · seed {benchmark.seed}). Click any row to inspect its confusion matrix.
            </p>
          </div>
          <button
            type="button"
            onClick={handleExportCsv}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Export Results CSV</span>
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
                <th className="py-2.5 pr-4">Feature Extraction</th>
                <th className="py-2.5 pr-4">Classifier</th>
                <th className="py-2.5 pr-4 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('accuracy')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>Accuracy</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
                <th className="py-2.5 pr-4 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('precision')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>Precision</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
                <th className="py-2.5 pr-4 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('recall')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>Recall</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
                <th className="py-2.5 pr-4 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('f1Score')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>F1-Score</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
                <th className="py-2.5 pr-4 text-right">Vocab</th>
                <th className="py-2.5 pr-4 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('trainTimeMs')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>Train (ms)</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
                <th className="py-2.5 text-right">
                  <button
                    type="button"
                    onClick={() => handleSort('inferencePerMsgUs')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    <span>Latency (µs/msg)</span>
                    <ArrowUpDown className="w-3 h-3" aria-hidden="true" />
                  </button>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-sm">
              {sortedResults.map((row) => {
                const isSelected = inspectedPipeline?.id === row.id;
                return (
                  <tr
                    key={row.id}
                    onClick={() => setSelectedId(row.id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-blue-50/70'
                        : row.isBest
                        ? 'bg-slate-50/80 hover:bg-blue-50/40'
                        : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-3 pr-4 font-medium text-slate-900 whitespace-nowrap">
                      {row.featureExtractorName}
                      {row.isBest && (
                        <span className="ml-2 text-xs font-mono font-semibold text-blue-700">
                          [Best]
                        </span>
                      )}
                    </td>
                    <td className="py-3 pr-4 text-slate-700 whitespace-nowrap">
                      {row.classifierName}
                    </td>
                    <td className="py-3 pr-4 text-right font-mono text-xs text-slate-800 tabular-nums">
                      {(row.accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 pr-4 text-right font-mono text-xs text-slate-800 tabular-nums">
                      {(row.precision * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 pr-4 text-right font-mono text-xs text-slate-800 tabular-nums">
                      {(row.recall * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 pr-4 text-right font-mono text-xs font-semibold text-slate-900 tabular-nums">
                      {(row.f1Score * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 pr-4 text-right font-mono text-xs text-slate-500 tabular-nums">
                      {row.vocabularySize.toLocaleString()}
                    </td>
                    <td className="py-3 pr-4 text-right font-mono text-xs text-slate-700 tabular-nums">
                      {row.trainTimeMs.toFixed(2)}
                    </td>
                    <td className="py-3 text-right font-mono text-xs text-slate-700 tabular-nums">
                      {row.inferencePerMsgUs.toFixed(2)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Visualizations Row: Grouped Metric Chart + Confusion Matrix Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Grouped Bar Chart */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Feature Extraction vs. Classifier Performance
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Comparing classification scores across all three vectorizers
              </p>
            </div>

            <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-md">
              {(
                [
                  ['f1Score', 'F1-Score'],
                  ['accuracy', 'Accuracy'],
                  ['precision', 'Precision'],
                  ['recall', 'Recall'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setChartMetric(key)}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    chartMetric === key
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {/* SVG Bar Chart */}
          <div className="w-full overflow-x-auto">
            <svg
              viewBox="0 0 640 270"
              className="w-full h-auto min-w-[480px]"
              role="img"
              aria-label="Grouped bar chart comparing feature extraction techniques"
            >
              {/* Y-axis gridlines (50% to 100%) */}
              {[0.5, 0.6, 0.7, 0.8, 0.9, 1.0].map((tick) => {
                const y = 220 - ((tick - 0.5) / 0.5) * 185;
                return (
                  <g key={tick}>
                    <line
                      x1={52}
                      y1={y}
                      x2={620}
                      y2={y}
                      stroke="#E2E8F0"
                      strokeDasharray={tick === 0.5 ? undefined : '3 3'}
                    />
                    <text
                      x={44}
                      y={y + 4}
                      textAnchor="end"
                      className="fill-slate-500 text-[10px] font-mono"
                    >
                      {(tick * 100).toFixed(0)}%
                    </text>
                  </g>
                );
              })}

              {extractorOrder.map((extId, groupIdx) => {
                const groupX = 88 + groupIdx * 182;
                return (
                  <g key={extId}>
                    {classifierOrder.map((clfId, barIdx) => {
                      const item = benchmark.results.find(
                        (r) => r.featureExtractorId === extId && r.classifierId === clfId
                      );
                      const val = item ? item[chartMetric] : 0;
                      const clamped = Math.max(0.5, Math.min(1.0, val));
                      const barHeight = ((clamped - 0.5) / 0.5) * 185;
                      const x = groupX + barIdx * 42;
                      const y = 220 - barHeight;
                      const color = CLASSIFIER_COLORS[clfId].fill;
                      const isInspected = inspectedPipeline?.id === item?.id;

                      return (
                        <g
                          key={clfId}
                          onClick={() => item && setSelectedId(item.id)}
                          className="cursor-pointer"
                        >
                          <rect
                            x={x}
                            y={y}
                            width={34}
                            height={Math.max(2, barHeight)}
                            rx={3}
                            fill={color}
                            opacity={isInspected ? 1 : 0.88}
                            stroke={isInspected ? '#0F172A' : 'none'}
                            strokeWidth={isInspected ? 1.5 : 0}
                          />
                          <text
                            x={x + 17}
                            y={y - 6}
                            textAnchor="middle"
                            className="fill-slate-700 text-[9px] font-mono"
                          >
                            {(val * 100).toFixed(1)}
                          </text>
                        </g>
                      );
                    })}
                    <text
                      x={groupX + 55}
                      y={246}
                      textAnchor="middle"
                      className="fill-slate-800 text-[11px] font-medium"
                    >
                      {EXTRACTOR_SHORT[extId]}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Legend */}
          <div className="flex flex-wrap items-center gap-6 pt-2 border-t border-slate-100 text-xs text-slate-600">
            {classifierOrder.map((clfId) => (
              <div key={clfId} className="flex items-center gap-2">
                <span
                  className="inline-block w-3 h-3 rounded-xs"
                  style={{ backgroundColor: CLASSIFIER_COLORS[clfId].fill }}
                />
                <span>{CLASSIFIER_COLORS[clfId].label}</span>
              </div>
            ))}
          </div>
        </section>

        {/* Confusion Matrix Inspector */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between space-y-5">
          <div>
            <div className="text-xs font-medium text-slate-500">
              Confusion Matrix Inspector
            </div>
            <h3 className="text-base font-semibold text-slate-900 mt-0.5">
              {inspectedPipeline
                ? `${inspectedPipeline.featureExtractorName} + ${inspectedPipeline.classifierName}`
                : 'Select a pipeline'}
            </h3>
          </div>

          {inspectedPipeline && (
            <>
              <div className="grid grid-cols-[auto_1fr_1fr] gap-2 items-center text-xs">
                <div />
                <div className="text-center font-medium text-slate-500 pb-1">
                  Pred: Ham
                </div>
                <div className="text-center font-medium text-slate-500 pb-1">
                  Pred: Spam
                </div>

                <div className="font-medium text-slate-500 pr-2 text-right">
                  Actual: Ham
                </div>
                <div className="p-4 rounded-md bg-emerald-50 border border-emerald-200 text-center">
                  <div className="text-2xl font-mono font-bold text-emerald-900 tabular-nums">
                    {inspectedPipeline.confusionMatrix.tn}
                  </div>
                  <div className="text-[11px] font-mono text-emerald-700 mt-1">
                    True Negative
                  </div>
                </div>
                <div className="p-4 rounded-md bg-amber-50 border border-amber-200 text-center">
                  <div className="text-2xl font-mono font-bold text-amber-900 tabular-nums">
                    {inspectedPipeline.confusionMatrix.fp}
                  </div>
                  <div className="text-[11px] font-mono text-amber-800 mt-1">
                    False Positive
                  </div>
                </div>

                <div className="font-medium text-slate-500 pr-2 text-right">
                  Actual: Spam
                </div>
                <div className="p-4 rounded-md bg-rose-50 border border-rose-200 text-center">
                  <div className="text-2xl font-mono font-bold text-rose-900 tabular-nums">
                    {inspectedPipeline.confusionMatrix.fn}
                  </div>
                  <div className="text-[11px] font-mono text-rose-700 mt-1">
                    False Negative
                  </div>
                </div>
                <div className="p-4 rounded-md bg-blue-50 border border-blue-200 text-center">
                  <div className="text-2xl font-mono font-bold text-blue-900 tabular-nums">
                    {inspectedPipeline.confusionMatrix.tp}
                  </div>
                  <div className="text-[11px] font-mono text-blue-700 mt-1">
                    True Positive
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-3 gap-3 pt-3 border-t border-slate-100 text-xs">
                <div>
                  <div className="text-slate-500">Vocab Dim</div>
                  <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
                    {inspectedPipeline.vocabularySize.toLocaleString()}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Train Time</div>
                  <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
                    {inspectedPipeline.trainTimeMs.toFixed(2)} ms
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Inference</div>
                  <div className="font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
                    {inspectedPipeline.inferencePerMsgUs.toFixed(2)} µs
                  </div>
                </div>
              </div>
            </>
          )}
        </section>
      </div>

      {/* Computational Runtime Comparison */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Computational Runtime Analysis (Training Time vs. Per-Message Latency)
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Wall-clock execution measured across vectorization + model training and test-split inference
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
          <div className="space-y-3">
            <div className="text-xs font-medium text-slate-600">
              Training Time (ms — fit_transform + fit)
            </div>
            <div className="space-y-2.5">
              {benchmark.results.map((r) => (
                <div key={`train-${r.id}`} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-700 truncate pr-3">
                      {EXTRACTOR_SHORT[r.featureExtractorId]} + {r.classifierName}
                    </span>
                    <span className="font-mono text-slate-900 tabular-nums shrink-0">
                      {r.trainTimeMs.toFixed(2)} ms
                    </span>
                  </div>
                  <div className="h-2 bg-slate-100 rounded-sm overflow-hidden">
                    <div
                      className="h-full bg-amber-600"
                      style={{
                        width: `${Math.max(3, (r.trainTimeMs / maxTrainMs) * 100)}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-3">
            <div className="text-xs font-medium text-slate-600">
              Inference Latency (µs per SMS message)
            </div>
            <div className="space-y-2.5">
              {benchmark.results.map((r) => (
                <div key={`lat-${r.id}`} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-700 truncate pr-3">
                      {EXTRACTOR_SHORT[r.featureExtractorId]} + {r.classifierName}
                    </span>
                    <span className="font-mono text-slate-900 tabular-nums shrink-0">
                      {r.inferencePerMsgUs.toFixed(2)} µs
                    </span>
                  </div>
                  <div className="h-2 bg-slate-100 rounded-sm overflow-hidden">
                    <div
                      className="h-full bg-blue-700"
                      style={{
                        width: `${Math.max(3, (r.inferencePerMsgUs / maxLatencyUs) * 100)}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
