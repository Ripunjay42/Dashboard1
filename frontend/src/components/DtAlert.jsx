import React, { useState, useEffect } from 'react';
import { MdInsights } from 'react-icons/md';

/** Banner at the top centre of the display for 3 s when a new analytics report arrives. */
const DtAlert = ({ report, lower }) => {
  const [expired, setExpired] = useState(null);   // id of the report whose 3 s are over
  const id = report?.id;

  useEffect(() => {
    if (id === undefined) return;
    const t = setTimeout(() => setExpired(id), 3000);
    return () => clearTimeout(t);
  }, [id]);

  if (!report || expired === id) return null;

  return (
    // `lower` keeps it clear of the under-vehicle warning, which uses the same spot
    <div className={`absolute left-1/2 -translate-x-1/2 z-40 pointer-events-none ${lower ? 'top-24' : 'top-6'}`}>
      <div className="bg-cyan-950/90 px-6 py-3 rounded-full border-2 border-cyan-400 shadow-2xl flex items-center gap-3 whitespace-nowrap">
        <MdInsights className="w-6 h-6 text-cyan-300 animate-pulse" />
        <span className="text-cyan-100 text-sm sm:text-base font-bold tracking-widest">New Driving Analytics Received</span>
      </div>
    </div>
  );
};

export default DtAlert;
