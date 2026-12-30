import React, { useState, useEffect, useCallback } from 'react';
import { createPortal } from 'react-dom';
import { MdInsights, MdClose } from 'react-icons/md';
import { useSocketStatus } from '../hooks/useSocket';

const API = 'http://localhost:5000/api/dms';
const DOT = { good: '#34d399', warn: '#fbbf24', bad: '#f87171' };
const scoreColor = (s) => (s >= 85 ? '#34d399' : s >= 65 ? '#22d3ee' : s >= 40 ? '#fbbf24' : '#f87171');
const when = (t) => {
  const d = new Date(t * 1000);
  return Number.isNaN(d.getTime()) ? '' : d.toLocaleString([], { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', hour12: false });
};

function Rows({ title, rows }) {
  return (
    <div className="rounded-xl bg-gray-800/50 border border-gray-700/60 overflow-hidden">
      <div className="px-3 py-1.5 text-[10px] tracking-widest text-cyan-400 font-bold uppercase bg-gray-800/70">{title}</div>
      <table className="w-full text-xs">
        <tbody>
          {rows.map(([k, v, c], i) => (
            <tr key={k} className={i % 2 ? 'bg-gray-900/40' : ''}>
              <td className="px-3 py-1.5 text-gray-400">{k}</td>
              <td className="px-3 py-1.5 text-right font-mono font-semibold" style={{ color: c || '#e5e7eb' }}>{v}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Analytics sent from the HPC digital twin: a small toast, an unread chip, and the report itself. */
const DtReport = () => {
  const [reports, setReports] = useState([]);
  const [toast, setToast] = useState(null);
  const [view, setView] = useState(null);

  const load = useCallback(() => {
    fetch(`${API}/reports`).then((r) => r.json()).then((d) => setReports(d.reports || [])).catch(() => {});
  }, []);

  useEffect(() => {
    load();
    const t = setInterval(load, 15000);   // fallback if the socket was down when a report arrived
    return () => clearInterval(t);
  }, [load]);

  useSocketStatus('dt_report', (rep) => {
    setReports((p) => (p.some((r) => r.id === rep.id) ? p : [rep, ...p]));
    setToast(rep);
  }, true);

  useEffect(() => {
    if (!toast) return undefined;
    const t = setTimeout(() => setToast(null), 9000);
    return () => clearTimeout(t);
  }, [toast]);

  const open = (rep) => {
    setView(rep);
    setToast(null);
    setReports((p) => p.map((r) => ({ ...r, read: true })));
    fetch(`${API}/reports/read`, { method: 'POST' }).catch(() => {});
  };

  const unread = reports.filter((r) => !r.read).length;
  const R = 34, C = 2 * Math.PI * R;
  const v = view;
  const s = v?.score?.value ?? 0;
  const col = scoreColor(s);

  return (
    <>
      {reports.length > 0 && !toast && (
        <button onClick={() => open(reports[0])} title="Analytics from the digital twin"
          className="absolute right-3 top-1/2 -translate-y-1/2 z-20 flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold text-cyan-300 bg-gray-800 border border-gray-600 hover:border-cyan-500/60 transition-colors">
          <MdInsights className="w-4 h-4" />Analytics
          {unread > 0 && <span className="ml-0.5 min-w-4 h-4 px-1 rounded-full bg-cyan-500 text-black text-[10px] leading-4 text-center">{unread}</span>}
        </button>
      )}

      {toast && (
        <div className="absolute right-2 top-full mt-2 z-50 w-72 rounded-2xl bg-gray-900/95 border border-cyan-500/40 shadow-2xl shadow-cyan-500/10 backdrop-blur-sm p-3 flex items-start gap-3"
          style={{ animation: 'dt-toast .35s ease-out' }}>
          <div className="w-9 h-9 rounded-xl bg-cyan-500/15 flex items-center justify-center shrink-0"><MdInsights className="w-5 h-5 text-cyan-300" /></div>
          <div className="min-w-0 flex-1">
            <div className="text-sm font-semibold text-white leading-tight">New driving analytics</div>
            <div className="text-xs text-gray-400 mt-0.5">Sent from the digital twin · score <span className="font-mono" style={{ color: scoreColor(toast.score?.value) }}>{toast.score?.value}</span></div>
            <button onClick={() => open(toast)} className="mt-2 text-xs font-semibold text-cyan-300 hover:text-cyan-200">Check analytics →</button>
          </div>
          <button onClick={() => setToast(null)} className="text-gray-500 hover:text-gray-300"><MdClose className="w-4 h-4" /></button>
        </div>
      )}

      {v && createPortal(
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm" onClick={() => setView(null)} style={{ animation: 'dt-fade .2s ease-out' }}>
          <div onClick={(e) => e.stopPropagation()} className="w-full max-w-md max-h-[92vh] overflow-auto rounded-3xl bg-gray-900/95 border-2 border-gray-700 shadow-2xl p-5 flex flex-col gap-3">
            <div className="flex items-center gap-2">
              <MdInsights className="w-5 h-5 text-cyan-400" />
              <div>
                <div className="text-white font-semibold leading-tight">Driving analytics</div>
                <div className="text-[11px] text-gray-500">From the digital twin · {when(v.sent_at)}</div>
              </div>
              <button onClick={() => setView(null)} className="ml-auto text-gray-500 hover:text-gray-300"><MdClose className="w-5 h-5" /></button>
            </div>

            <div className="flex items-center gap-4 rounded-xl bg-gray-800/50 border border-gray-700/60 p-3">
              <div className="relative w-20 h-20 shrink-0">
                <svg viewBox="0 0 80 80" className="w-full h-full -rotate-90">
                  <circle cx="40" cy="40" r={R} fill="none" stroke="rgba(148,163,184,.15)" strokeWidth="7" />
                  <circle cx="40" cy="40" r={R} fill="none" stroke={col} strokeWidth="7" strokeLinecap="round" strokeDasharray={`${(s / 100) * C} ${C}`} />
                </svg>
                <div className="absolute inset-0 flex flex-col items-center justify-center">
                  <span className="text-xl font-bold font-mono leading-none" style={{ color: col }}>{s}</span>
                  <span className="text-[8px] text-gray-500">/ 100</span>
                </div>
              </div>
              <div>
                <div className="text-lg font-semibold" style={{ color: col }}>{v.score?.label}</div>
                <div className="text-[11px] text-gray-400 leading-snug">Safety score from your driving.</div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <Rows title="Driver" rows={[
                ['Drowsiness', `${v.driver?.drowsy_episodes ?? 0} time${v.driver?.drowsy_episodes === 1 ? '' : 's'}`, v.driver?.drowsy_episodes ? '#f87171' : '#34d399'],
                ['Yawning', `${v.driver?.yawning_episodes ?? 0} time${v.driver?.yawning_episodes === 1 ? '' : 's'}`, v.driver?.yawning_episodes ? '#fb923c' : '#34d399'],
                ['Seat belt off', `${v.driver?.seatbelt_off_pct ?? 0}%`, v.driver?.seatbelt_off_pct >= 5 ? '#f87171' : '#34d399'],
                ['Phone use', `${v.driver?.phone_use_pct ?? 0}%`, v.driver?.phone_use_pct >= 5 ? '#fbbf24' : '#34d399'],
              ]} />
              <Rows title="Vehicle" rows={[
                ['Average speed', `${v.vehicle_stats?.avg_speed ?? 0} km/h`, '#c084fc'],
                ['Top speed', `${v.vehicle_stats?.max_speed ?? 0} km/h`, '#c084fc'],
                ['Battery used', `${v.vehicle_stats?.battery_used ?? 0}%`, '#fbbf24'],
                ['Hard brakes', v.vehicle_stats?.harsh_brakes ?? 0, v.vehicle_stats?.harsh_brakes ? '#fbbf24' : '#34d399'],
              ]} />
            </div>

            <div className="rounded-xl bg-gray-800/50 border border-gray-700/60 p-3 flex flex-col gap-1.5">
              <div className="text-[10px] tracking-widest text-cyan-400 font-bold uppercase">What it means</div>
              {(v.insights || []).map((i, k) => (
                <div key={k} className="flex items-start gap-2 text-xs text-gray-200">
                  <span className="mt-1.5 w-1.5 h-1.5 rounded-full shrink-0" style={{ background: DOT[i.level] }} />{i.text}
                </div>
              ))}
            </div>
          </div>
        </div>,
        document.body,
      )}

      <style>{`
        @keyframes dt-toast { 0% { transform: translateX(24px); opacity: 0; } 100% { transform: none; opacity: 1; } }
        @keyframes dt-fade { 0% { opacity: 0; } 100% { opacity: 1; } }
      `}</style>
    </>
  );
};

export default DtReport;
