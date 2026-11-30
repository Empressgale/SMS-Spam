import React, { useEffect, useState } from 'react';
import { Check, Copy, Download, FileCode } from 'lucide-react';
import type { DeliverableFileMeta } from '../types/ml.ts';

export const DeliverablesView: React.FC = () => {
  const [files, setFiles] = useState<DeliverableFileMeta[]>([]);
  const [selectedFilename, setSelectedFilename] = useState<string>(
    'sms_spam_comparative_analysis.py'
  );
  const [content, setContent] = useState<string>('');
  const [activeMeta, setActiveMeta] = useState<DeliverableFileMeta | null>(null);
  const [copied, setCopied] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(false);

  useEffect(() => {
    fetch('/api/deliverables')
      .then((res) => res.json())
      .then((data: { files: DeliverableFileMeta[] }) => {
        setFiles(data.files);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedFilename) return;
    setIsLoading(true);
    fetch(`/api/deliverables/${encodeURIComponent(selectedFilename)}`)
      .then((res) => res.json())
      .then((data: { meta: DeliverableFileMeta; content: string }) => {
        setActiveMeta(data.meta);
        setContent(data.content);
      })
      .catch(() => {
        setContent('# Failed to load file content.');
      })
      .finally(() => setIsLoading(false));
  }, [selectedFilename]);

  const handleCopy = async () => {
    if (!content) return;
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard blocked in some embedded contexts
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left sidebar: Deliverable selector */}
      <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="border-b border-slate-100 pb-3">
          <h2 className="text-base font-semibold text-slate-900">
            Python &amp; Notebook Deliverables
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Ready-to-run 300-Level Computer Science Mock Project codebase for local Python, Jupyter, Streamlit, and Gradio
          </p>
        </div>

        <ul className="divide-y divide-slate-100">
          {files.map((file) => {
            const isSelected = file.filename === selectedFilename;
            return (
              <li key={file.filename} className="py-1.5 first:pt-0 last:pb-0">
                <button
                  type="button"
                  onClick={() => setSelectedFilename(file.filename)}
                  className={`w-full text-left p-3 rounded-md transition-colors cursor-pointer ${
                    isSelected
                      ? 'bg-blue-50 border border-blue-200'
                      : 'hover:bg-slate-50 border border-transparent'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-2 text-xs font-mono font-semibold text-slate-900 truncate">
                      <FileCode
                        className={`w-3.5 h-3.5 shrink-0 ${
                          isSelected ? 'text-blue-700' : 'text-slate-400'
                        }`}
                        aria-hidden="true"
                      />
                      <span className="truncate">{file.filename}</span>
                    </span>
                    <span className="text-[11px] font-mono text-slate-500 tabular-nums shrink-0">
                      {(file.sizeBytes / 1024).toFixed(1)} KB
                    </span>
                  </div>
                  <div className="text-xs text-slate-600 mt-1 line-clamp-2">
                    {file.title}
                  </div>
                </button>
              </li>
            );
          })}
        </ul>
      </aside>

      {/* Right pane: Source code viewer & download */}
      <section className="lg:col-span-8 bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="p-5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
          <div className="min-w-0">
            <h3 className="text-base font-semibold text-slate-900 font-mono truncate">
              {selectedFilename}
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              {activeMeta?.description ?? 'Loading deliverable metadata...'}
            </p>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap cursor-pointer"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-700" aria-hidden="true" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy Code</span>
                </>
              )}
            </button>
            <a
              href={`/api/deliverables/${encodeURIComponent(selectedFilename)}?download=1`}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Download</span>
            </a>
          </div>
        </div>

        <div className="bg-slate-950 text-slate-100 p-5 overflow-x-auto max-h-[620px] overflow-y-auto">
          {isLoading ? (
            <div className="text-xs font-mono text-slate-400">Loading source...</div>
          ) : (
            <pre className="text-xs font-mono leading-relaxed whitespace-pre">
              <code>{content}</code>
            </pre>
          )}
        </div>
      </section>
    </div>
  );
};
