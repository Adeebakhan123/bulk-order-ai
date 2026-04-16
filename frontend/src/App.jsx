import React from 'react';
import { UploadPanel } from './components/UploadPanel';
import { ChatWindow } from './components/ChatWindow';

/**
 * App.jsx — Root layout
 *
 * Layout: two-column on large screens (1/3 upload + 2/3 chat)
 *         single column stacked on mobile
 */
function App() {
  return (
    <div className="min-h-screen flex flex-col" style={{ background: 'var(--color-bg-primary)' }}>

      {/* ── Ambient glow blobs (decorative) ── */}
      <div className="pointer-events-none fixed inset-0 overflow-hidden">
        <div
          className="absolute -top-40 -left-40 w-[600px] h-[600px] rounded-full opacity-[0.06]"
          style={{ background: 'radial-gradient(circle, #7c5cfc, transparent 70%)' }}
        />
        <div
          className="absolute -bottom-40 -right-40 w-[500px] h-[500px] rounded-full opacity-[0.05]"
          style={{ background: 'radial-gradient(circle, #38bdf8, transparent 70%)' }}
        />
      </div>

      {/* ── Top navigation bar ── */}
      <header className="relative z-10 shrink-0 border-b border-white/5"
        style={{ background: 'rgba(13,15,20,0.8)', backdropFilter: 'blur(12px)' }}>
        <div className="max-w-7xl mx-auto px-6 h-14 flex items-center justify-between">

          {/* Logo */}
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg flex items-center justify-center"
              style={{ background: 'linear-gradient(135deg,#7c5cfc,#38bdf8)' }}>
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2.5"
                strokeLinecap="round" strokeLinejoin="round">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                <polyline points="14 2 14 8 20 8"/>
                <line x1="16" y1="13" x2="8" y2="13"/>
                <line x1="16" y1="17" x2="8" y2="17"/>
                <polyline points="10 9 9 9 8 9"/>
              </svg>
            </div>
            <div className="flex flex-col leading-none">
              <span className="text-sm font-bold gradient-text">Bulk Order AI</span>
              <span className="text-[10px] text-gray-600">RAG · LangGraph · Claude</span>
            </div>
          </div>

          {/* Pill badges */}
          <div className="hidden sm:flex items-center gap-2">
            {['LlamaIndex', 'ChromaDB', 'FastAPI'].map((t) => (
              <span key={t}
                className="text-[10px] font-medium px-2.5 py-1 rounded-full border border-white/5 text-gray-500"
                style={{ background: 'rgba(255,255,255,0.03)' }}>
                {t}
              </span>
            ))}
          </div>
        </div>
      </header>

      {/* ── Main content ── */}
      <main className="relative z-10 flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6
                       grid grid-cols-1 lg:grid-cols-3 gap-4 lg:gap-6"
            style={{ minHeight: 'calc(100vh - 3.5rem - 2.5rem)' }}>

        {/* Upload panel — 1/3 width */}
        <div className="lg:col-span-1 flex flex-col min-h-[420px] lg:min-h-0">
          <UploadPanel />
        </div>

        {/* Chat panel — 2/3 width */}
        <div className="lg:col-span-2 flex flex-col" style={{ height: 'calc(100vh - 3.5rem - 2.5rem - 3rem)' }}>
          <ChatWindow />
        </div>
      </main>

      {/* ── Footer ── */}
      <footer className="relative z-10 shrink-0 border-t border-white/5 py-3 text-center">
        <p className="text-[10px] text-gray-700">
          Bulk Order AI · Built with FastAPI, LangGraph, ChromaDB &amp; React
        </p>
      </footer>

    </div>
  );
}

export default App;
