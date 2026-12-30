import { useState, useEffect, useCallback } from 'react';
import { useSocketStatus } from '../hooks/useSocket';

const API = 'http://localhost:5000/api/dms';

/** Analytics reports sent by the HPC digital twin: list, unread count, new-report toast and the one being viewed. */
export default function useDtReports() {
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

  return { reports, toast, setToast, view, open, close: () => setView(null), unread: reports.filter((r) => !r.read).length };
}
