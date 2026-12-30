import React from 'react';
import { MdInsights, MdClose } from 'react-icons/md';

const scoreColor = (s) => (s >= 85 ? '#34d399' : s >= 65 ? '#22d3ee' : s >= 40 ? '#fbbf24' : '#f87171');

/** Analytics chip (right end of the feature bar) and the small "new analytics" card under it. */
const DtChip = ({ dt }) => (
  <>
    <button onClick={() => dt.reports.length && dt.open(dt.reports[0])} title={dt.reports.length ? 'Analytics from the digital twin' : 'No analytics received yet'}
      className={`absolute right-3 top-1/2 -translate-y-1/2 z-20 flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold border transition-colors ${dt.reports.length ? 'text-cyan-300 bg-gray-800 border-gray-600 hover:border-cyan-500/60' : 'text-gray-500 bg-gray-900 border-gray-800 cursor-default'}`}>
      <MdInsights className="w-4 h-4" />Analytics
      {dt.unread > 0 && <span className="ml-0.5 min-w-4 h-4 px-1 rounded-full bg-cyan-500 text-black text-[10px] leading-4 text-center animate-pulse">{dt.unread}</span>}
    </button>
    {dt.toast && (
      <div className="absolute right-2 top-full mt-2 z-50 w-72 rounded-2xl bg-gray-900/95 border border-cyan-500/40 shadow-2xl shadow-cyan-500/10 backdrop-blur-sm p-3 flex items-start gap-3"
        style={{ animation: 'dt-toast .35s ease-out' }}>
        <div className="w-9 h-9 rounded-xl bg-cyan-500/15 flex items-center justify-center shrink-0"><MdInsights className="w-5 h-5 text-cyan-300" /></div>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-semibold text-white leading-tight">New driving analytics</div>
          <div className="text-xs text-gray-400 mt-0.5">Sent from the digital twin · score <span className="font-mono" style={{ color: scoreColor(dt.toast.score?.value) }}>{dt.toast.score?.value}</span></div>
          <button onClick={() => dt.open(dt.toast)} className="mt-2 text-xs font-semibold text-cyan-300 hover:text-cyan-200">Check analytics →</button>
        </div>
        <button onClick={() => dt.setToast(null)} className="text-gray-500 hover:text-gray-300"><MdClose className="w-4 h-4" /></button>
      </div>
    )}
    <style>{`@keyframes dt-toast { 0% { transform: translateX(24px); opacity: 0; } 100% { transform: none; opacity: 1; } }`}</style>
  </>
);

export default DtChip;
