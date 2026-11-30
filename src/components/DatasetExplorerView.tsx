import React, { useEffect, useState } from 'react';
import { Download, Search, Play } from 'lucide-react';
import type { BenchmarkSummary, SmsRecord } from '../types/ml.ts';

interface DatasetExplorerViewProps {
  benchmark: BenchmarkSummary | null;
  onRunCustomBenchmark: (seed: number, testRatio: number) => Promise<void>;
  isRunningBenchmark: boolean;
}

interface DatasetApiResponse {
  total: number;
  hamCount: number;
  spamCount: number;
  avgHamLen: number;
  avgSpamLen: number;
  filteredCount: number;
  records: SmsRecord[];
}

export const DatasetExplorerView: React.FC<DatasetExplorerViewProps> = ({
  benchmark,
  onRunCustomBenchmark,
  isRunningBenchmark,
}) => {
  const [data, setData] = useState<DatasetApiResponse | null>(null);
  const [labelFilter, setLabelFilter] = useState<'all' | 'ham' | 'spam'>('all');
  const [query, setQuery] = useState<string>('');
  const [seed, setSeed] = useState<number>(benchmark?.seed ?? 42);
  const [testRatio, setTestRatio] = useState<number>(benchmark?.testRatio ?? 0.2);

  useEffect(() => {
    const controller = new AbortController();
    const params = new URLSearchParams({
      label: labelFilter,
      q: query,
    });
    fetch(`/api/dataset?${params.toString()}`, { signal: controller.signal })
      .then((res) => res.json())
      .then((payload: DatasetApiResponse) => setData(payload))
      .catch(() => {});

    return () => controller.abort();
  }, [labelFilter, query]);

  const hamPct = data ? (data.hamCount / data.total) * 100 : 75;
  const spamPct = data ? (data.spamCount / data.total) * 100 : 25;

  return (
    <div className="space-y-8">
      {/* Split Configuration & Dataset Stats */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
            <div>
              <h2 className="text-lg font-semibold text-slate-900">
                UCI-Aligned SMS Corpus Statistics
              </h2>
              <p className="text-sm text-slate-500 mt-0.5">
                Standard two-column schema: <span className="font-mono text-slate-700">v1</span> (ham/spam) and <span className="font-mono text-slate-700">v2</span> (SMS text)
              </p>
            </div>
            <a
              href="/api/deliverables/sms_spam_collection.csv?download=1"
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Download CSV</span>
            </a>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div>
              <div className="text-xs text-slate-500">Total Messages</div>
              <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
                {data?.total ?? 400}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Ham Samples</div>
              <div className="text-2xl font-mono font-semibold text-emerald-700 tabular-nums mt-1">
                {data?.hamCount ?? 300}
              </div>
              <div className="text-xs font-mono text-slate-500 tabular-nums">
                avg {data?.avgHamLen ?? 0} chars
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Spam Samples</div>
              <div className="text-2xl font-mono font-semibold text-rose-700 tabular-nums mt-1">
                {data?.spamCount ?? 100}
              </div>
              <div className="text-xs font-mono text-slate-500 tabular-nums">
                avg {data?.avgSpamLen ?? 0} chars
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Active Split</div>
              <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
                {Math.round((1 - (benchmark?.testRatio ?? 0.2)) * 100)}/{Math.round((benchmark?.testRatio ?? 0.2) * 100)}
              </div>
              <div className="text-xs font-mono text-slate-500 tabular-nums">
                seed {benchmark?.seed ?? 42}
              </div>
            </div>
          </div>

          {/* Class distribution bar */}
          <div className="space-y-2 pt-2">
            <div className="flex items-center justify-between text-xs font-mono text-slate-600 tabular-nums">
              <span>Ham: {hamPct.toFixed(1)}%</span>
              <span>Spam: {spamPct.toFixed(1)}%</span>
            </div>
            <div className="h-2.5 w-full bg-slate-100 rounded-sm overflow-hidden flex">
              <div className="bg-emerald-600" style={{ width: `${hamPct}%` }} />
              <div className="bg-rose-600" style={{ width: `${spamPct}%` }} />
            </div>
          </div>
        </section>

        {/* Experiment Controls */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between space-y-5">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Train / Test Split Controls
            </h2>
            <p className="text-sm text-slate-500 mt-0.5">
              Re-run the stratified split and retrain all 9 pipelines with a custom random seed
            </p>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <label
                htmlFor="split-ratio-select"
                className="block text-xs font-medium text-slate-600"
              >
                Split Ratio (Train / Test)
              </label>
              <select
                id="split-ratio-select"
                value={testRatio}
                onChange={(e) => setTestRatio(Number(e.target.value))}
                className="w-full h-10 rounded-md border border-slate-300 bg-white px-3 text-sm font-mono text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                <option value={0.2}>80% / 20% (Standard)</option>
                <option value={0.25}>75% / 25%</option>
                <option value={0.3}>70% / 30%</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="random-seed-input"
                className="block text-xs font-medium text-slate-600"
              >
                Random Seed
              </label>
              <input
                id="random-seed-input"
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 0)}
                className="w-full h-10 rounded-md border border-slate-300 bg-white px-3 text-sm font-mono text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>
          </div>

          <button
            type="button"
            disabled={isRunningBenchmark}
            onClick={() => onRunCustomBenchmark(seed, testRatio)}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-60 rounded-md transition-colors cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" aria-hidden="true" />
            <span>{isRunningBenchmark ? 'Retraining Pipelines...' : 'Apply Split & Retrain All 9 Models'}</span>
          </button>
        </section>
      </div>

      {/* Dataset Records Browser */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            {(
              [
                ['all', 'All Records'],
                ['ham', 'Ham Only'],
                ['spam', 'Spam Only'],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setLabelFilter(val)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                  labelFilter === val
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="relative flex-1 max-w-sm">
            <Search
              className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2"
              aria-hidden="true"
            />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search SMS message text..."
              aria-label="Search SMS message text"
              className="w-full h-9 pl-9 pr-3 text-sm rounded-md border border-slate-300 bg-white text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none"
            />
          </div>
        </div>

        <div className="text-xs font-mono text-slate-500 tabular-nums">
          Showing {data?.filteredCount ?? 0} of {data?.total ?? 400} messages
        </div>

        <div className="border border-slate-200 rounded-md overflow-hidden">
          <div className="max-h-[460px] overflow-y-auto">
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                <tr>
                  <th className="py-2.5 px-4 w-16">#</th>
                  <th className="py-2.5 px-4 w-24">v1 (Label)</th>
                  <th className="py-2.5 px-4">v2 (SMS Message)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-sm">
                {data && data.records.length > 0 ? (
                  data.records.map((rec) => (
                    <tr key={rec.id} className="hover:bg-slate-50/80">
                      <td className="py-2.5 px-4 font-mono text-xs text-slate-400 tabular-nums align-top">
                        {rec.id}
                      </td>
                      <td className="py-2.5 px-4 align-top">
                        <span
                          className={`font-mono text-xs font-semibold ${
                            rec.v1 === 'spam' ? 'text-rose-700' : 'text-emerald-700'
                          }`}
                        >
                          {rec.v1}
                        </span>
                      </td>
                      <td className="py-2.5 px-4 text-slate-800 leading-relaxed">
                        {rec.v2}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={3} className="py-10 text-center text-sm text-slate-500">
                      No SMS messages matched your current filter.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
};
