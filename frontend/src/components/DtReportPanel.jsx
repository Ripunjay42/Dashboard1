import React from 'react';
import { MdInsights, MdClose } from 'react-icons/md';

const DOT = { good: '#34d399', warn: '#fbbf24', bad: '#f87171' };
const scoreColor = (s) => (s >= 85 ? '#34d399' : s >= 65 ? '#22d3ee' : s >= 40 ? '#fbbf24' : '#f87171');
const when = (t) => {
  const d = new Date(t * 1000);
  return Number.isNaN(d.getTime()) ? '' : d.toLocaleString([], { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', hour12: false });
};
const times = (n) => `${n ?? 0} time${n === 1 ? '' : 's'}`;

function Rows({ title, rows }) {
  return (
    <div className="rounded-xl bg-gray-800/50 border border-gray-700/60 overflow-hidden">
      <div className="px-3 py-1.5 text-[10px] tracking-widest text-cyan-400 font-bold uppercase bg-gray-800/70">{title}</div>
      <table className="w-full text-sm">
        <tbody>
          {rows.map(([k, v, c], i) => (
            <tr key={k} className={i % 2 ? 'bg-gray-900/40' : ''}>
              <td className="px-3 py-2 text-gray-400">{k}</td>
              <td className="px-3 py-2 text-right font-mono font-semibold" style={{ color: c || '#e5e7eb' }}>{v}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Fills the centre display box (over the current feature, which keeps running underneath). */
const DtReportPanel = ({ report: v, onClose }) => {
  const s = v.score?.value ?? 0;
  const col = scoreColor(s);
  const R = 46, C = 2 * Math.PI * R;
  const d = v.driver || {};
  const vs = v.vehicle_stats || {};
  return (
    <div className="absolute inset-0 z-30 bg-gray-950 flex flex-col p-4 gap-3 overflow-auto" style={{ animation: 'dt-fade .25s ease-out' }}>
      <div className="flex items-center gap-2 shrink-0">
        <MdInsights className="w-5 h-5 text-cyan-400" />
        <div>
          <div className="text-white font-semibold leading-tight">Driving analytics</div>
          <div className="text-[11px] text-gray-500">From the digital twin · {when(v.sent_at)}</div>
        </div>
        <button onClick={onClose} title="Close" className="ml-auto p-1 rounded-lg text-gray-400 hover:text-white hover:bg-gray-800 transition-colors"><MdClose className="w-5 h-5" /></button>
      </div>

      <div className="grid grid-cols-2 gap-3 flex-1 min-h-0">
        <div className="flex flex-col gap-3 min-h-0">
          <div className="flex items-center gap-5 rounded-xl bg-gray-800/50 border border-gray-700/60 p-4">
            <div className="relative w-28 h-28 shrink-0">
              <svg viewBox="0 0 110 110" className="w-full h-full -rotate-90">
                <circle cx="55" cy="55" r={R} fill="none" stroke="rgba(148,163,184,.15)" strokeWidth="9" />
                <circle cx="55" cy="55" r={R} fill="none" stroke={col} strokeWidth="9" strokeLinecap="round" strokeDasharray={`${(s / 100) * C} ${C}`} style={{ filter: `drop-shadow(0 0 5px ${col}88)` }} />
              </svg>
              <div className="absolute inset-0 flex flex-col items-center justify-center">
                <span className="text-3xl font-bold font-mono leading-none" style={{ color: col }}>{s}</span>
                <span className="text-[10px] text-gray-500">/ 100</span>
              </div>
            </div>
            <div>
              <div className="text-2xl font-semibold" style={{ color: col }}>{v.score?.label}</div>
              <div className="text-xs text-gray-400 leading-snug mt-1">Safety score from your driving behaviour and style.</div>
            </div>
          </div>
          <div className="flex-1 rounded-xl bg-gray-800/50 border border-gray-700/60 p-3 flex flex-col gap-2 overflow-auto">
            <div className="text-[10px] tracking-widest text-cyan-400 font-bold uppercase">What it means</div>
            {(v.insights || []).map((i, k) => (
              <div key={k} className="flex items-start gap-2 text-sm text-gray-200">
                <span className="mt-2 w-1.5 h-1.5 rounded-full shrink-0" style={{ background: DOT[i.level] }} />{i.text}
              </div>
            ))}
          </div>
        </div>

        <div className="flex flex-col gap-3 min-h-0 overflow-auto">
          <Rows title="Driver" rows={[
            ['Drowsiness', times(d.drowsy_episodes), d.drowsy_episodes ? '#f87171' : '#34d399'],
            ['Yawning', times(d.yawning_episodes), d.yawning_episodes ? '#fb923c' : '#34d399'],
            ['Seat belt off', `${d.seatbelt_off_pct ?? 0}%`, d.seatbelt_off_pct >= 5 ? '#f87171' : '#34d399'],
            ['Phone use', `${d.phone_use_pct ?? 0}%`, d.phone_use_pct >= 5 ? '#fbbf24' : '#34d399'],
          ]} />
          <Rows title="Vehicle" rows={[
            ['Average speed', `${vs.avg_speed ?? 0} km/h`, '#c084fc'],
            ['Top speed', `${vs.max_speed ?? 0} km/h`, '#c084fc'],
            ['Battery used', `${vs.battery_used ?? 0}%`, '#fbbf24'],
            ['Hard brakes', vs.harsh_brakes ?? 0, vs.harsh_brakes ? '#fbbf24' : '#34d399'],
          ]} />
        </div>
      </div>
      <style>{`@keyframes dt-fade { 0% { opacity: 0; } 100% { opacity: 1; } }`}</style>
    </div>
  );
};

export default DtReportPanel;
