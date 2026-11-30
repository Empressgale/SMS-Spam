import { useEffect, useMemo, useState } from 'react';
import { TopBar, type ActiveTab } from './components/TopBar.tsx';
import { LiveClassifierView } from './components/LiveClassifierView.tsx';
import { BenchmarkMatrixView } from './components/BenchmarkMatrixView.tsx';
import { DatasetExplorerView } from './components/DatasetExplorerView.tsx';
import { DeliverablesView } from './components/DeliverablesView.tsx';
import { AdminFeedbackView } from './components/AdminFeedbackView.tsx';
import { AdminAuthModal } from './components/AdminAuthModal.tsx';
import type { AdminStatusResponse, BenchmarkSummary } from './types/ml.ts';

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('classifier');
  const [benchmark, setBenchmark] = useState<BenchmarkSummary | null>(null);
  const [isRunningBenchmark, setIsRunningBenchmark] = useState<boolean>(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [isAdminAuthenticated, setIsAdminAuthenticated] = useState<boolean>(false);
  const [adminEmail, setAdminEmail] = useState<string | null>(null);
  const [adminToken, setAdminToken] = useState<string | null>(null);
  const [isAuthModalOpen, setIsAuthModalOpen] = useState<boolean>(false);

  const fetchBenchmark = async () => {
    try {
      const res = await fetch('/api/benchmark');
      if (!res.ok) throw new Error('Failed to load benchmark summary.');
      const data: BenchmarkSummary = await res.json();
      setBenchmark(data);
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Unable to reach ML API.');
    }
  };

  const fetchAdminStatus = async () => {
    try {
      const res = await fetch('/api/admin/status');
      if (!res.ok) return;
      const status: AdminStatusResponse = await res.json();
      setIsAdminAuthenticated(Boolean(status.authenticated));
      setAdminEmail(status.adminEmail ?? null);
    } catch {
      // Default cleanly to public view
    }
  };

  const runCustomBenchmark = async (seed: number, testRatio: number) => {
    setIsRunningBenchmark(true);
    setLoadError(null);
    try {
      const res = await fetch('/api/benchmark', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ seed, testRatio }),
      });
      if (!res.ok) throw new Error('Benchmark execution failed.');
      const data: BenchmarkSummary = await res.json();
      setBenchmark(data);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Benchmark failed.');
    } finally {
      setIsRunningBenchmark(false);
    }
  };

  useEffect(() => {
    fetchBenchmark();
    fetchAdminStatus();
  }, []);

  const handleSelectTab = (tab: ActiveTab) => {
    if (tab === 'admin' && !isAdminAuthenticated) {
      setIsAuthModalOpen(true);
      return;
    }
    setActiveTab(tab);
  };

  const handleAuthenticated = (session: { token: string | null; adminEmail: string }) => {
    setIsAdminAuthenticated(true);
    setAdminToken(session.token);
    setAdminEmail(session.adminEmail);
    setIsAuthModalOpen(false);
    setActiveTab('admin');
  };

  const handleAdminLogout = async () => {
    const headers: Record<string, string> = adminToken
      ? { 'x-admin-token': adminToken }
      : {};
    await fetch('/api/admin/logout', { method: 'POST', headers }).catch(() => {});
    setIsAdminAuthenticated(false);
    setAdminToken(null);
    setAdminEmail(null);
    setActiveTab('classifier');
  };

  const fastestPipeline = useMemo(() => {
    if (!benchmark || benchmark.results.length === 0) return null;
    return [...benchmark.results].sort(
      (a, b) => a.inferencePerMsgUs - b.inferencePerMsgUs
    )[0];
  }, [benchmark]);

  const effectiveTab: ActiveTab =
    activeTab === 'admin' && !isAdminAuthenticated ? 'classifier' : activeTab;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <TopBar
        activeTab={effectiveTab}
        onSelectTab={handleSelectTab}
        isAdminAuthenticated={isAdminAuthenticated}
        onOpenAdminModal={() => setIsAuthModalOpen(true)}
        onAdminLogout={handleAdminLogout}
      />

      <main className="flex-1 max-w-[1360px] w-full mx-auto px-6 py-8 space-y-8">
        {/* LASU Academic Header & 4-Column Scientific KPI Strip */}
        <section className="space-y-6">
          <div className="bg-[#0F294A] text-white rounded-lg p-6 sm:p-8 space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
              <span className="font-semibold text-white">
                Lagos State University (LASU)
              </span>
              <span aria-hidden="true">·</span>
              <span>Department of Computer Science</span>
              <span aria-hidden="true">·</span>
              <span>300-Level Computer Science Mock Project</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-white leading-tight max-w-4xl">
              A Comparative Analysis of Feature Extraction Techniques for SMS Spam Classification Using Machine Learning
            </h1>
            <p className="text-xs sm:text-sm text-slate-300 max-w-3xl">
              300-Level Computer Science Mock Project evaluating Bag-of-Words, TF-IDF, and N-grams (1,2) across Multinomial Naive Bayes, LinearSVC, and Logistic Regression with Nigerian financial and telecom domain guardrails.
            </p>
          </div>

          {loadError && (
            <div
              role="alert"
              className="p-3.5 text-sm text-rose-800 bg-rose-50 border border-rose-200 rounded-md"
            >
              {loadError}
            </div>
          )}

          {/* 4-column flat scientific KPI strip */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs font-medium text-slate-500">
                Top-Ranked Pipeline
              </div>
              <div className="text-sm font-semibold text-[#0F294A] mt-1.5 leading-snug">
                {benchmark?.bestPipelineName ?? 'Evaluating...'}
              </div>
              <div className="text-xs font-mono text-slate-500 mt-1 tabular-nums">
                Selected by highest F1-Score
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs font-medium text-slate-500">
                Best F1-Score
              </div>
              <div className="text-2xl font-mono font-bold text-slate-900 mt-1 tabular-nums">
                {benchmark ? `${(benchmark.bestF1Score * 100).toFixed(2)}%` : '—'}
              </div>
              <div className="text-xs font-mono text-slate-500 mt-1 tabular-nums">
                Test split n={benchmark?.testSamples ?? 80}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs font-medium text-slate-500">
                Best Accuracy
              </div>
              <div className="text-2xl font-mono font-bold text-slate-900 mt-1 tabular-nums">
                {benchmark ? `${(benchmark.bestAccuracy * 100).toFixed(2)}%` : '—'}
              </div>
              <div className="text-xs font-mono text-slate-500 mt-1 tabular-nums">
                {benchmark
                  ? `${Math.round((1 - benchmark.testRatio) * 100)}/${Math.round(
                      benchmark.testRatio * 100
                    )} stratified split`
                  : '80/20 stratified split'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs font-medium text-slate-500">
                Fastest Inference Latency
              </div>
              <div className="text-2xl font-mono font-bold text-slate-900 mt-1 tabular-nums">
                {fastestPipeline
                  ? `${fastestPipeline.inferencePerMsgUs.toFixed(1)}`
                  : '—'}
                <span className="text-xs font-normal text-slate-500 ml-1">µs/msg</span>
              </div>
              <div className="text-xs text-slate-500 mt-1 truncate">
                {fastestPipeline
                  ? `${fastestPipeline.featureExtractorId.toUpperCase()} + ${fastestPipeline.classifierName}`
                  : 'Measuring runtime'}
              </div>
            </div>
          </div>
        </section>

        {/* Public Views */}
        {effectiveTab === 'classifier' && (
          <LiveClassifierView benchmark={benchmark} />
        )}
        {effectiveTab === 'benchmark' && (
          <BenchmarkMatrixView benchmark={benchmark} />
        )}
        {effectiveTab === 'dataset' && (
          <DatasetExplorerView
            benchmark={benchmark}
            onRunCustomBenchmark={runCustomBenchmark}
            isRunningBenchmark={isRunningBenchmark}
          />
        )}
        {effectiveTab === 'deliverables' && <DeliverablesView />}

        {/* Restricted Admin-Only Dashboard (Excluded from DOM unless authenticated) */}
        {isAdminAuthenticated && effectiveTab === 'admin' && (
          <AdminFeedbackView
            adminEmail={adminEmail}
            adminToken={adminToken}
            benchmark={benchmark}
            onBenchmarkUpdated={(updated) => setBenchmark(updated)}
            onLogout={handleAdminLogout}
          />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="max-w-[1360px] mx-auto px-6 py-5 space-y-3 text-xs text-slate-500">
          <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1 text-slate-600">
            <span className="font-semibold text-[#0F294A]">Project Group Members:</span>
            <span>Oseni Roqeeb Olamipo</span>
            <span aria-hidden="true">·</span>
            <span>Raheem Mubarak Ademola</span>
            <span aria-hidden="true">·</span>
            <span>Raheem Olarewaju Richard</span>
            <span aria-hidden="true">·</span>
            <span>Chukwujekwu Chinemerem</span>
            <span aria-hidden="true">·</span>
            <span>Owolabi Esther Oluwabusayo</span>
          </div>
          <div className="pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-4">
            <span>
              Lagos State University (LASU) · Department of Computer Science · 300-Level Computer Science Mock Project
            </span>
            <div className="flex items-center gap-4">
              <button
                type="button"
                onClick={() => handleSelectTab('benchmark')}
                className="hover:text-slate-900 cursor-pointer"
              >
                Benchmark Table
              </button>
              <button
                type="button"
                onClick={() => handleSelectTab('deliverables')}
                className="hover:text-slate-900 cursor-pointer"
              >
                Download Python &amp; Notebook
              </button>
              {!isAdminAuthenticated ? (
                <button
                  type="button"
                  onClick={() => setIsAuthModalOpen(true)}
                  className="hover:text-[#0F294A] font-medium cursor-pointer"
                >
                  Admin Portal
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleAdminLogout}
                  className="hover:text-[#0F294A] font-medium cursor-pointer"
                >
                  Logout
                </button>
              )}
            </div>
          </div>
        </div>
      </footer>

      <AdminAuthModal
        isOpen={isAuthModalOpen}
        onClose={() => setIsAuthModalOpen(false)}
        onAuthenticated={handleAuthenticated}
      />
    </div>
  );
}
