import React from 'react';
import { MdInsights, MdClose } from 'react-icons/md';

const OK = '#34d399', WARN = '#fbbf24', BAD = '#f87171';
const when = (t) => {
  const d = new Date(t * 1000);
  return Number.isNaN(d.getTime()) ? '' : d.toLocaleString([], { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', hour12: false });
};
const times = (n) => `${n ?? 0} time${n === 1 ? '' : 's'}`;
const dur = (s = 0) => (s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min` : s >= 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s} s`);
const f = (x, u = '') => (x == null ? '--' : `${x}${u}`);

function Stats({ title, rows }) {
  return (
    <div className="shrink-0 rounded-xl bg-gray-800/50 border border-gray-700/60 overflow-hidden">
      <div className="px-3 py-2 text-sm tracking-widest text-cyan-400 font-bold uppercase bg-gray-800/70">{title}</div>
      <div className="grid grid-cols-2 xl:grid-cols-3 gap-px bg-gray-700/40">
        {rows.map(([k, v, c]) => (
          <div key={k} className="bg-gray-950 px-3 py-2 min-w-0">
            <div className="text-sm text-gray-400">{k}</div>
            <div className="text-xl font-mono font-semibold break-words" style={{ color: c || '#e5e7eb' }}>{v}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

/** Fills the centre display box (over the current feature, which keeps running underneath). */
const DtReportPanel = ({ report: r, onClose }) => {
  const d = r.driver || {};
  const v = r.vehicle_stats || {};
  const faults = v.fault_codes || [];
  return (
    <div className="absolute inset-0 z-30 bg-gray-950 flex flex-col p-4 gap-3 overflow-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden" style={{ animation: 'dt-fade .25s ease-out' }}>
      <div className="flex items-center gap-2 shrink-0">
        <MdInsights className="w-7 h-7 text-cyan-400" />
        <div>
          <div className="text-xl text-white font-semibold leading-tight">Driving analytics</div>
          <div className="text-sm text-gray-400">From the digital twin · {when(r.sent_at)}{r.records ? ` · ${r.records.driver} driver · ${r.records.vehicle} vehicle records` : ''}</div>
        </div>
        <button onClick={onClose} title="Close" className="ml-auto p-1 rounded-lg text-gray-400 hover:text-white hover:bg-gray-800 transition-colors"><MdClose className="w-7 h-7" /></button>
      </div>

      <Stats title="Driver" rows={[
        ['Observed for', dur(d.duration_s)],
        ['Usual state', d.main_state || '--'],
        ['Drowsiness', times(d.drowsy_episodes), d.drowsy_episodes ? BAD : OK],
        ['Yawning', times(d.yawning_episodes), d.yawning_episodes ? '#fb923c' : OK],
        ['Drowsy share', f(d.drowsy_pct, '%'), d.drowsy_pct >= 5 ? BAD : OK],
        ['Yawning share', f(d.yawning_pct, '%'), d.yawning_pct >= 10 ? WARN : OK],
        ['Seat belt off', f(d.seatbelt_off_pct, '%'), d.seatbelt_off_pct >= 5 ? BAD : OK],
        ['Phone use', f(d.phone_use_pct, '%'), d.phone_use_pct >= 5 ? WARN : OK],
      ]} />
      <Stats title="Vehicle" rows={[
        ['Average speed', f(v.avg_speed, ' km/h'), '#c084fc'],
        ['Top speed', f(v.max_speed, ' km/h'), '#c084fc'],
        ['Distance', f(v.distance_km, ' km')],
        ['Hard brakes', f(v.harsh_brakes), v.harsh_brakes ? WARN : OK],
        ['Battery', `${f(v.battery_start, '%')} → ${f(v.battery_end, '%')}`, OK],
        ['Battery used', f(v.battery_used, '%'), WARN],
        ['Range left', f(v.range_km, ' km'), '#22d3ee'],
        ['Max motor speed', f(v.max_rpm, ' rpm')],
        ['Average power', f(v.avg_power_kw, ' kW'), WARN],
        ['Peak power', f(v.peak_power_kw, ' kW'), WARN],
        ['Peak regen', f(v.peak_regen_kw, ' kW'), OK],
        ['Lowest cell', f(v.min_cell_v, ' V')],
        ['Battery temp', v.max_battery_temp == null ? '--' : `${v.avg_battery_temp} avg · ${v.max_battery_temp} max °C`, v.max_battery_temp >= 45 ? WARN : '#fb923c'],
        ['Motor temp max', f(v.max_motor_temp, ' °C'), v.max_motor_temp >= 90 ? BAD : '#fb923c'],
        ['Tyres', v.min_tyre_psi == null ? '--' : `${v.avg_tyre_psi} avg · ${v.min_tyre_psi} min psi`],
        ['Fault codes', faults.length ? faults.join(', ') : 'None', faults.length ? BAD : OK],
      ]} />
      <style>{`@keyframes dt-fade { 0% { opacity: 0; } 100% { opacity: 1; } }`}</style>
    </div>
  );
};

export default DtReportPanel;
