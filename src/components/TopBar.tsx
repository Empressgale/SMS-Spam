import React from 'react';
import { Lock, LogOut } from 'lucide-react';

export type ActiveTab = 'classifier' | 'benchmark' | 'dataset' | 'deliverables' | 'admin';

interface TopBarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  isAdminAuthenticated: boolean;
  onOpenAdminModal: () => void;
  onAdminLogout: () => void;
}

const PUBLIC_NAV_ITEMS: Array<{ id: ActiveTab; label: string }> = [
  { id: 'classifier', label: 'SMS Spam Detector' },
  { id: 'benchmark', label: 'Benchmark Matrix' },
  { id: 'dataset', label: 'Dataset Explorer' },
  { id: 'deliverables', label: 'Python Code' },
];

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onSelectTab,
  isAdminAuthenticated,
  onOpenAdminModal,
  onAdminLogout,
}) => {
  const navItems = isAdminAuthenticated
    ? [...PUBLIC_NAV_ITEMS, { id: 'admin' as ActiveTab, label: 'Admin Dashboard' }]
    : PUBLIC_NAV_ITEMS;

  return (
    <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-sm border-b border-slate-200">
      <div className="max-w-[1360px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
        {/* Zone 1: Single text element wordmark */}
        <button
          type="button"
          onClick={() => onSelectTab('classifier')}
          className="text-base sm:text-lg font-bold tracking-tight text-[#0F294A] whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-blue-700"
        >
          LASU SMS Spam Lab
        </button>

        {/* Zone 2: Clean single-line navigation links */}
        <nav
          aria-label="Primary sections"
          className="hidden md:flex items-center gap-7 h-full"
        >
          {navItems.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className={`relative h-full inline-flex items-center text-sm font-medium whitespace-nowrap shrink-0 transition-colors duration-150 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 ${
                  isActive
                    ? 'text-[#0F294A] font-semibold'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {item.label}
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute bottom-0 left-0 right-0 h-0.5 bg-[#0F294A]"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Single subtle top-right Admin Portal / Logout action */}
        <div className="flex items-center shrink-0">
          {isAdminAuthenticated ? (
            <button
              type="button"
              onClick={onAdminLogout}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-slate-700 bg-slate-100 border border-slate-300 hover:bg-slate-200 rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700"
            >
              <LogOut className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Logout</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onOpenAdminModal}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-600 bg-white border border-slate-200 hover:border-slate-300 hover:text-[#0F294A] rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700"
            >
              <Lock className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Admin Portal</span>
            </button>
          )}
        </div>
      </div>

      {/* Compact mobile nav bar */}
      <nav
        aria-label="Mobile sections"
        className="flex md:hidden items-center gap-4 px-6 pb-2.5 overflow-x-auto border-t border-slate-100"
      >
        {navItems.map((item) => {
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`pt-2 pb-1 text-xs font-medium whitespace-nowrap shrink-0 border-b-2 transition-colors ${
                isActive
                  ? 'border-[#0F294A] text-[#0F294A] font-semibold'
                  : 'border-transparent text-slate-600'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>
    </header>
  );
};
