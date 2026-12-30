import { useState, useEffect, useCallback, useRef } from 'react';
import { useSocketStatus } from '../hooks/useSocket';

const API = 'http://localhost:5000/api/dms';

/** Analytics reports sent by the HPC digital twin: list, unread count, new-report toast and the one being viewed. */
export default function useDtReports() {
  const [reports, setReports] = useState([]);
  const [toast, setToast] = useState(null);
  const [view, setView] = useState(null);

  const seen = useRef(null);   // ids already known; anything new and unread raises the notification

  const add = useCallback((list) => {
    setReports(list);
    const fresh = list.filter((r) => !r.read && !(seen.current || new Set()).has(r.id));
    if (seen.current && fresh.length) setToast(fresh[0]);
    seen.current = new Set(list.map((r) => r.id));
  }, []);

  const load = useCallback(() => {
    fetch(`${API}/reports`).then((r) => r.json()).then((d) => add(d.reports || [])).catch(() => {});
  }, [add]);

  useEffect(() => {
    load();
    const t = setInterval(load, 2000);   // backs up the socket, so a report is never missed
    return () => clearInterval(t);
  }, [load]);

  useSocketStatus('dt_report', (rep) => {
    setReports((p) => (p.some((r) => r.id === rep.id) ? p : [rep, ...p]));
    if (!seen.current?.has(rep.id)) setToast(rep);
    seen.current = new Set([...(seen.current || []), rep.id]);
  }, true);

  // the card stays until it is dismissed or opened (it used to fade away on its own)

  const open = (rep) => {
    setView(rep);
    setToast(null);
    setReports((p) => p.map((r) => ({ ...r, read: true })));
    fetch(`${API}/reports/read`, { method: 'POST' }).catch(() => {});
  };

  return { reports, toast, setToast, view, open, close: () => setView(null), unread: reports.filter((r) => !r.read).length };
}
