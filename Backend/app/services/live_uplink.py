"""
live_uplink.py
--------------
Streams the DMS camera frame + driver-behaviour JSON from this Jetson to the HPC digital-twin
dashboard while DMS mode is running. Started/stopped by dms_controller.

Each tick produces one pair of files:  <seq>.jpg  and  <seq>.json  (JSON written last).
They are delivered with one of three transports (LIVE_TRANSPORT):

  ssh    SFTP over an SSH key into  LIVE_REMOTE_DIR/<device>/   (the Jetson can only log in to the HPC)
  http   POST to the DT backend  /api/live/ingest               (dev / when a port is reachable)
  local  copy into LIVE_LOCAL_DIR                                (testing on one machine)

Files that cannot be delivered stay in a spool folder and are retried, so a network drop loses
nothing (oldest frames are dropped first once the spool is full).
"""
import json
import math
import os
import random
import shutil
import threading
import time
from datetime import datetime, timezone

SCHEMA = 1


def _env(name, default):
    return os.environ.get(name, default)


class _Cfg:
    enabled = _env('LIVE_ENABLED', 'true').lower() == 'true'
    transport = _env('LIVE_TRANSPORT', 'ssh').lower()          # ssh | http | local
    device_id = _env('LIVE_DEVICE_ID', 'rickshaw-1')
    vehicle = _env('LIVE_VEHICLE', 'rickshaw')
    tel_hz = float(_env('LIVE_TEL_HZ', '1'))                    # vehicle-data messages per second (0 = off)
    fps = float(_env('LIVE_FPS', '3'))                          # frames per second sent
    spool_dir = _env('LIVE_SPOOL_DIR', os.path.join(os.path.expanduser('~'), '.adas_live_spool'))
    spool_max_files = int(_env('LIVE_SPOOL_MAX', '600'))        # per type, oldest dropped first
    # ssh
    ssh_host = _env('LIVE_SSH_HOST', '')
    ssh_port = int(_env('LIVE_SSH_PORT', '22'))
    ssh_user = _env('LIVE_SSH_USER', '')
    ssh_key = _env('LIVE_SSH_KEY', os.path.join(os.path.expanduser('~'), '.ssh', 'id_ed25519'))
    remote_dir = _env('LIVE_REMOTE_DIR', 'DT/adas_project/live/inbox')
    # http
    http_url = _env('LIVE_HTTP_URL', 'http://localhost:5000/api/live/ingest')
    http_token = _env('LIVE_HTTP_TOKEN', '')
    # local
    local_dir = _env('LIVE_LOCAL_DIR', '')
    # where the digital twin leaves analytics reports for this vehicle (default: sibling 'outbox' of the inbox)
    remote_outbox = _env('LIVE_REMOTE_OUTBOX', '')
    local_outbox = _env('LIVE_LOCAL_OUTBOX', '')


# ── Dummy driver-behaviour generator ────────────────────────────────────────────
class DriverBehaviour:
    """Dummy driver data: state, seat belt, phone use and speed. Real DMS drowsy/yawning override the dummy ones."""

    STATES = ['attentive', 'attentive', 'attentive', 'distracted', 'drowsy', 'yawning']

    def __init__(self):
        self.t0 = time.time()
        self.state = 'attentive'
        self.state_until = 0.0
        self.belt = True
        self.belt_until = 0.0

    def sample(self, real=None):
        now = time.time()
        if now >= self.state_until:
            self.state = random.choice(self.STATES)
            self.state_until = now + random.uniform(4, 10)
        if now >= self.belt_until:           # belt on most of the time, now and then off for a while
            self.belt = random.random() > 0.15
            self.belt_until = now + random.uniform(8, 20)
        speed = max(0.0, 45 + 25 * math.sin((now - self.t0) / 17) + random.uniform(-2, 2))
        s = self.state
        phone = s == 'distracted' and random.random() < 0.5
        out = {
            'driver_state': s,
            'is_drowsy': s == 'drowsy',
            'is_yawning': s == 'yawning',
            'seatbelt': self.belt,
            'phone_use': phone,
            'speed_kmh': round(speed, 1),
        }
        if real:  # live detector output replaces the dummy fields it actually measures
            for k in ('is_drowsy', 'is_yawning'):
                if k in real:
                    out[k] = bool(real[k])
            if out['is_drowsy']:
                out['driver_state'] = 'drowsy'
            elif out['is_yawning']:
                out['driver_state'] = 'yawning'
        out['alerts'] = ([out['driver_state']] if out['driver_state'] != 'attentive' else []) \
            + ([] if self.belt else ['no_seatbelt']) + (['phone_use'] if phone else [])
        return out


# ── Dummy electric-vehicle signals (speed, battery, power, thermal, GPS ...) ───
DT = 0.1                                  # simulation step: 10 Hz
_MASS, _CDA, _CRR = 1600, 0.70, 0.010
_WHEEL_R, _RATIO = 0.32, 9.0
_PACK_KWH, _CELLS, _R_PACK = 40.0, 96, 0.10
_AMBIENT, _AUX_KW = 30.0, 1.2


class EvSimulator:
    """Simple electric-car model. sample() advances it by the time elapsed and returns the signals."""

    def __init__(self, lat=12.9716, lon=77.5946):
        self.speed = self.target = self.hold = self.rpm = 0.0       # m/s
        self.throttle = self.brake = self.accel = 0.0
        self.soc, self.soh = 80.0, 96.5
        self.batt_t = self.motor_t = _AMBIENT
        self.power_kw = self.current = self.regen_kw = 0.0
        self.volts = self._ocv()
        self.offset = [random.gauss(0, 0.004) for _ in range(_CELLS)]
        self.odo_km = 15230.0
        self.lat, self.lon = lat, lon
        self.heading = random.uniform(0, 360)
        self.steering = 0.0
        self.tyres = [33.0, 33.0, 32.0, 32.0]
        self.dtc = []
        self.panic = False
        self._last = time.monotonic()

    def _ocv(self):
        return _CELLS * (3.45 + 0.70 * self.soc / 100)

    def _step(self):
        self.hold -= DT
        if self.hold <= 0:
            self.panic = False
            choices = [20, 35, 50, 60, 80] + ([0] if self.target else [])
            self.target = random.choice(choices) / 3.6
            self.hold = random.uniform(8, 20) if self.target else random.uniform(4, 8)
        if random.random() < 0.0004:                                # sudden hard stop
            self.target, self.hold, self.panic = 0, 8, True
        wander = 2 * math.sin(time.monotonic() / 3) if self.target else 0
        err = self.target + wander - self.speed
        self.throttle = min(max(err * 0.18 + (0.12 if self.target else 0), 0), 1)
        self.brake = min(max(-err * 0.15, 0), 1.0 if self.panic else 0.3) if err < -0.5 else 0.0
        if self.target == 0 and self.speed < 1:
            self.throttle, self.brake = 0.0, 0.3
        if self.brake:
            self.throttle = 0.0
        motor_f = self.throttle * min(4500, 95000 / max(self.speed, 1))
        drag = 0.5 * 1.2 * _CDA * self.speed ** 2
        roll = _CRR * _MASS * 9.81 if self.speed > 0 else 0
        old = self.speed
        self.speed = max(self.speed + (motor_f - drag - roll - self.brake * 8000) / _MASS * DT, 0)
        self.accel = (self.speed - old) / DT
        self.rpm = self.speed / (2 * math.pi * _WHEEL_R) * 60 * _RATIO
        drive_kw = motor_f * self.speed / 1000 / 0.90
        self.regen_kw = 0.0
        if self.brake and self.speed > 2 and self.soc < 98:
            self.regen_kw = min(self.brake * 8000 * self.speed / 1000 * 0.65, 50)
        self.power_kw = drive_kw + _AUX_KW - self.regen_kw
        self.current = self.power_kw * 1000 / self.volts
        self.volts = self._ocv() - self.current * _R_PACK
        self.soc = min(max(self.soc - self.power_kw * DT / 3600 / (_PACK_KWH * self.soh / 100) * 100, 0), 100)
        self.batt_t += (self.current ** 2 * _R_PACK / 250000 - (self.batt_t - _AMBIENT) * 0.0008) * DT
        self.motor_t += (abs(drive_kw - self.regen_kw) * 0.012 - (self.motor_t - _AMBIENT) * 0.008) * DT
        dist = self.speed * DT
        self.odo_km += dist / 1000
        if self.speed > 1:
            self.steering = self.steering * 0.97 + random.gauss(0, 1.5)
            self.heading = (self.heading + self.steering * dist * 0.02) % 360
        else:
            self.steering *= 0.9
        h = math.radians(self.heading)
        self.lat += dist * math.cos(h) / 111320
        self.lon += dist * math.sin(h) / (111320 * math.cos(math.radians(self.lat)))
        self.tyres[2] -= 0.0005 * DT
        if not self.dtc and random.random() < 0.00005:
            self.dtc.append('P0A80')                               # battery pack degradation

    def sample(self):
        now = time.monotonic()
        for _ in range(max(1, min(50, round((now - self._last) / DT)))):
            self._step()
        self._last = now
        cells = [self.volts / _CELLS + o for o in self.offset]
        return {
            'timestamp': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            'speed_kmph': round(self.speed * 3.6, 1), 'motor_rpm': round(self.rpm),
            'throttle_pct': round(self.throttle * 100, 1), 'brake_pct': round(self.brake * 100, 1),
            'accel_mps2': round(self.accel, 2), 'steering_deg': round(self.steering, 1),
            'soc_pct': round(self.soc, 2), 'soh_pct': self.soh,
            'range_km': round(self.soc / 100 * _PACK_KWH * self.soh / 100 / 0.14),
            'pack_v': round(self.volts, 1), 'pack_current_a': round(self.current, 1),
            'power_kw': round(self.power_kw, 2), 'regen_kw': round(self.regen_kw, 2),
            'cell_v_min': round(min(cells), 3), 'cell_v_max': round(max(cells), 3),
            'battery_temp_c': round(self.batt_t, 2), 'motor_temp_c': round(self.motor_t, 1),
            'cell_v': [round(v, 3) for v in cells],
            'aux_12v': round(random.gauss(13.8, 0.05), 2), 'odometer_km': round(self.odo_km, 3),
            'lat': round(self.lat + random.gauss(0, 0.000015), 6),
            'lon': round(self.lon + random.gauss(0, 0.000015), 6), 'heading_deg': round(self.heading, 1),
            'tyre_fl': round(self.tyres[0], 1), 'tyre_fr': round(self.tyres[1], 1),
            'tyre_rl': round(self.tyres[2], 1), 'tyre_rr': round(self.tyres[3], 1),
            'dtc': ';'.join(self.dtc),
        }


# ── Transports ──────────────────────────────────────────────────────────────────
class _Transport:
    def send(self, jpg_path, json_path, seq):  # raise on failure
        raise NotImplementedError

    def fetch_reports(self):  # -> list of dicts (and removes them from the HPC)
        return []

    def close(self):
        pass


class _LocalTransport(_Transport):
    def __init__(self, cfg):
        self.cfg = cfg
        self.dest = os.path.join(cfg.local_dir, cfg.device_id)
        os.makedirs(self.dest, exist_ok=True)

    def send(self, jpg_path, json_path, seq):
        for src in (jpg_path, json_path):                     # json last
            if not os.path.exists(src):
                continue
            tmp = os.path.join(self.dest, '.' + os.path.basename(src) + '.part')
            shutil.copyfile(src, tmp)
            os.replace(tmp, os.path.join(self.dest, os.path.basename(src)))


    def fetch_reports(self):
        cfg = self.cfg
        box = cfg.local_outbox or os.path.join(os.path.dirname(cfg.local_dir.rstrip('/\\')), 'outbox')
        box = os.path.join(box, cfg.device_id)
        out = []
        for n in sorted(os.listdir(box)) if os.path.isdir(box) else []:
            if n.endswith('.json') and not n.startswith('.'):
                p = os.path.join(box, n)
                try:
                    with open(p, encoding='utf-8') as f:
                        out.append(json.load(f))
                    os.remove(p)
                except Exception:
                    pass
        return out


class _HttpTransport(_Transport):
    def __init__(self, cfg):
        import requests
        self.s = requests.Session()
        self.cfg = cfg

    def send(self, jpg_path, json_path, seq):
        has_img = os.path.exists(jpg_path)
        with open(json_path, 'rb') as fm:
            files = {'meta': (os.path.basename(json_path), fm, 'application/json')}
            fj = open(jpg_path, 'rb') if has_img else None
            if fj:
                files['image'] = (os.path.basename(jpg_path), fj, 'image/jpeg')
            try:
                r = self.s.post(
                    self.cfg.http_url,
                    headers={'X-Device-Token': self.cfg.http_token, 'X-Device-Id': self.cfg.device_id},
                    files=files, timeout=8)
            finally:
                if fj:
                    fj.close()
        r.raise_for_status()

    def fetch_reports(self):
        r = self.s.get(self.cfg.http_url.rsplit('/', 1)[0] + '/outbox', timeout=8,
                       headers={'X-Device-Token': self.cfg.http_token, 'X-Device-Id': self.cfg.device_id})
        r.raise_for_status()
        return r.json().get('reports', [])


class _SshTransport(_Transport):
    """SFTP with a dedicated key. Upload under a .part name, then rename (atomic for the reader)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.ssh = None
        self.sftp = None
        self.remote = f"{cfg.remote_dir.rstrip('/')}/{cfg.device_id}"

    def _connect(self):
        import paramiko
        c = paramiko.SSHClient()
        c.load_system_host_keys()
        c.set_missing_host_key_policy(paramiko.RejectPolicy())   # host key must already be known
        c.connect(self.cfg.ssh_host, port=self.cfg.ssh_port, username=self.cfg.ssh_user,
                  key_filename=self.cfg.ssh_key, timeout=10, banner_timeout=10,
                  allow_agent=False, look_for_keys=False)
        c.get_transport().set_keepalive(15)
        self.ssh, self.sftp = c, c.open_sftp()
        self._mkdirs(self.remote)

    def _mkdirs(self, path):
        cur = '' if not path.startswith('/') else '/'
        for part in [p for p in path.split('/') if p]:
            cur = f"{cur}{part}" if cur in ('', '/') else f"{cur}/{part}"
            try:
                self.sftp.stat(cur)
            except IOError:
                self.sftp.mkdir(cur)

    def send(self, jpg_path, json_path, seq):
        try:
            if self.sftp is None:
                self._connect()
            for src in (jpg_path, json_path):                 # json last
                if not os.path.exists(src):
                    continue
                name = os.path.basename(src)
                tmp = f"{self.remote}/.{name}.part"
                self.sftp.put(src, tmp)
                self.sftp.posix_rename(tmp, f"{self.remote}/{name}")
        except Exception:
            self.close()                                       # reconnect on next attempt
            raise

    def fetch_reports(self):
        try:
            if self.sftp is None:
                self._connect()
            box = self.cfg.remote_outbox or (self.cfg.remote_dir.rstrip('/').rsplit('/inbox', 1)[0] + '/outbox')
            box = f"{box.rstrip('/')}/{self.cfg.device_id}"
            try:
                names = sorted(n for n in self.sftp.listdir(box) if n.endswith('.json') and not n.startswith('.'))
            except IOError:
                return []                                   # nothing sent yet
            out = []
            for n in names:
                with self.sftp.open(f"{box}/{n}", 'rb') as f:
                    data = f.read()
                try:
                    out.append(json.loads(data.decode('utf-8')))
                except ValueError:
                    pass
                self.sftp.remove(f"{box}/{n}")
            return out
        except Exception:
            self.close()
            raise

    def close(self):
        try:
            if self.ssh:
                self.ssh.close()
        finally:
            self.ssh = self.sftp = None


def _make_transport(cfg):
    if cfg.transport == 'local':
        return _LocalTransport(cfg)
    if cfg.transport == 'http':
        return _HttpTransport(cfg)
    return _SshTransport(cfg)


# ── Reports sent by the digital twin (analytics) ────────────────────────────────
_REPORTS_FILE = os.path.join(_Cfg.spool_dir, 'dt_reports.json')
_reports = []
_reports_lock = threading.Lock()


def _load_reports():
    try:
        with open(_REPORTS_FILE, encoding='utf-8') as f:
            _reports[:] = json.load(f)[:20]
    except Exception:
        pass


_load_reports()


def _save_reports():
    try:
        os.makedirs(os.path.dirname(_REPORTS_FILE), exist_ok=True)
        with open(_REPORTS_FILE, 'w', encoding='utf-8') as f:
            json.dump(_reports, f)
    except Exception:
        pass


def add_report(rep):
    """Store a report from the digital twin (newest first) and tell the dashboard."""
    rep = dict(rep, id=str(rep.get('sent_at') or time.time()), read=False)
    with _reports_lock:
        if any(r.get('id') == rep['id'] for r in _reports):
            return
        _reports.insert(0, rep)
        del _reports[20:]
        _save_reports()
    try:
        from app.services.camera_manager import emit_ws_event
        emit_ws_event('dt_report', rep)
    except Exception:
        pass
    print(f"📨 Analytics report received from the digital twin (score {rep.get('score', {}).get('value')})")


def list_reports():
    with _reports_lock:
        return list(_reports)


def mark_reports_read():
    with _reports_lock:
        for r in _reports:
            r['read'] = True
        _save_reports()


_listener = None


def _report_listener(stop):
    """Checks the HPC outbox every second (own connection) for analytics reports, whatever mode the dashboard is in."""
    tr = None
    wait = 1.0
    while not stop.is_set():
        try:
            if tr is None:
                tr = _make_transport(_Cfg)
            for rep in tr.fetch_reports():
                add_report(rep)
            wait = 1.0
        except Exception as e:
            print(f'reports: {e}')
            try:
                tr and tr.close()
            except Exception:
                pass
            tr = None
            wait = min(10.0, wait * 2)
        stop.wait(wait)
    if tr:
        tr.close()


def start_report_listener():
    """Called once at start-up. Safe to call again."""
    global _listener
    if not _Cfg.enabled or _listener is not None:
        return
    if _Cfg.transport == 'ssh' and not (_Cfg.ssh_host and _Cfg.ssh_user):
        return                                      # uplink not configured on this machine
    stop = threading.Event()
    threading.Thread(target=_report_listener, args=(stop,), daemon=True, name='live-reports').start()
    _listener = stop
    print('📨 Listening for analytics reports from the digital twin')


# ── The uplink ──────────────────────────────────────────────────────────────────
class LiveUplink:
    def __init__(self, get_frame, get_status=None):
        self.cfg = _Cfg
        self.get_frame = get_frame          # () -> JPEG bytes | None
        self.get_status = get_status        # () -> dict | None   (real DMS values)
        self._stop = threading.Event()
        self._cap = None
        self._send = None
        self.behaviour = DriverBehaviour()
        self.ev = EvSimulator()
        self._seq_lock = threading.Lock()
        self.seq = int(time.time() * 10) % 10_000_000
        self.sent = 0
        self.failed = 0
        self.last_error = ''
        self.dir = os.path.join(self.cfg.spool_dir, self.cfg.device_id)

    # capture: write the pair into the spool
    def _capture_loop(self):
        os.makedirs(self.dir, exist_ok=True)
        period = 1.0 / max(0.2, self.cfg.fps)
        nxt = time.time()
        while not self._stop.is_set():
            nxt += period
            try:
                real = self.get_status() if self.get_status else None
                # send only while a face is detected (no driver in view = nothing to report)
                if real is not None and not real.get('face_detected', True):
                    self._stop.wait(max(0.0, nxt - time.time()))
                    continue
                jpg = self.get_frame()
                if jpg:
                    with self._seq_lock:
                        self.seq += 1
                        seq = self.seq
                    base = f"{self.seq:010d}"
                    meta = {
                        'schema': SCHEMA,
                        'device_id': self.cfg.device_id,
                        'vehicle': self.cfg.vehicle,
                        'seq': seq,
                        'ts': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                        'type': 'dms',
                        'payload': self.behaviour.sample(real),
                        'image': f'{base}.jpg',
                    }
                    with open(os.path.join(self.dir, f'{base}.jpg'), 'wb') as f:
                        f.write(jpg)
                    tmp = os.path.join(self.dir, f'.{base}.json.tmp')
                    with open(tmp, 'w', encoding='utf-8') as f:
                        json.dump(meta, f)
                    os.replace(tmp, os.path.join(self.dir, f'{base}.json'))
                    self._trim()
            except Exception as e:
                self.last_error = f'capture: {e}'
            self._stop.wait(max(0.0, nxt - time.time()))

    # vehicle data: one JSON per tick (no image), same spool and uploader as the frames
    def _telemetry_loop(self):
        os.makedirs(self.dir, exist_ok=True)
        period = 1.0 / self.cfg.tel_hz
        nxt = time.time()
        while not self._stop.is_set():
            nxt += period
            try:
                real = self.get_status() if self.get_status else None
                if real is not None and not real.get('face_detected', True):    # no face: send nothing
                    self._stop.wait(max(0.0, nxt - time.time()))
                    continue
                with self._seq_lock:
                    self.seq += 1
                    seq = self.seq
                base = f"{seq:010d}"
                meta = {'schema': SCHEMA, 'device_id': self.cfg.device_id, 'vehicle': self.cfg.vehicle, 'seq': seq,
                        'ts': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                        'type': 'telemetry', 'payload': self.ev.sample()}
                tmp = os.path.join(self.dir, f'.{base}.json.tmp')
                with open(tmp, 'w', encoding='utf-8') as f:
                    json.dump(meta, f)
                os.replace(tmp, os.path.join(self.dir, f'{base}.json'))
            except Exception as e:
                self.last_error = f'telemetry: {e}'
            self._stop.wait(max(0.0, nxt - time.time()))

    def _trim(self):
        names = sorted(n for n in os.listdir(self.dir) if n.endswith('.json') and not n.startswith('.'))
        for n in names[:max(0, len(names) - self.cfg.spool_max_files)]:
            for ext in ('.json', '.jpg'):
                try:
                    os.remove(os.path.join(self.dir, n[:-5] + ext))
                except OSError:
                    pass

    # upload: oldest first, newest-biased when behind so the dashboard stays live
    def _upload_loop(self):
        backoff = 1.0
        while not self._stop.is_set():
            try:
                names = sorted(n for n in os.listdir(self.dir) if n.endswith('.json') and not n.startswith('.'))
            except OSError:
                names = []
            if not names:
                self._stop.wait(0.2)
                continue
            if self._send is None:
                try:
                    self._send = _make_transport(self.cfg)
                except Exception as e:
                    self.last_error = f'transport: {e}'
                    self._stop.wait(min(30, backoff)); backoff = min(30, backoff * 2)
                    continue
            # if we are far behind, skip ahead: keep only every file of the newest 20
            for n in (names[-20:] if len(names) > 40 else names):
                if self._stop.is_set():
                    break
                base = n[:-5]
                jp, mp = os.path.join(self.dir, base + '.jpg'), os.path.join(self.dir, n)
                try:
                    self._send.send(jp, mp, base)
                    self.sent += 1
                    backoff = 1.0
                    for p in (jp, mp):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
                except Exception as e:
                    self.failed += 1
                    self.last_error = f'upload: {e}'
                    self._stop.wait(min(30, backoff)); backoff = min(30, backoff * 2)
                    break
            if len(names) > 40:   # drop the stale ones we skipped
                for n in names[:-20]:
                    for ext in ('.json', '.jpg'):
                        try:
                            os.remove(os.path.join(self.dir, n[:-5] + ext))
                        except OSError:
                            pass

    def start(self):
        if not self.cfg.enabled:
            print('ℹ️ Live uplink disabled (LIVE_ENABLED=false)')
            return False
        self._stop.clear()
        self._threads = [threading.Thread(target=self._capture_loop, daemon=True, name='live-capture'),
                         threading.Thread(target=self._upload_loop, daemon=True, name='live-upload')]
        if self.cfg.tel_hz > 0:
            self._threads.append(threading.Thread(target=self._telemetry_loop, daemon=True, name='live-telemetry'))
        for t in self._threads:
            t.start()
        print(f'📡 Live uplink started ({self.cfg.transport}, {self.cfg.fps} fps, device {self.cfg.device_id})')
        return True

    def stop(self):
        self._stop.set()
        for t in getattr(self, '_threads', []):
            t.join(timeout=3)
        if self._send:
            self._send.close()
            self._send = None
        print(f'📡 Live uplink stopped (sent {self.sent}, failed {self.failed})')

    def info(self):
        return {'running': not self._stop.is_set(), 'transport': self.cfg.transport,
                'sent': self.sent, 'failed': self.failed, 'last_error': self.last_error}


# ── Module-level helpers used by the controller ─────────────────────────────────
_uplink = None
_lock = threading.Lock()


def start_for_dms(manager):
    global _uplink
    with _lock:
        if _uplink is not None:
            _uplink.stop()
        _uplink = LiveUplink(manager.get_encoded_frame, manager.get_status)
        return _uplink.start()


def stop_uplink():
    global _uplink
    with _lock:
        if _uplink is not None:
            _uplink.stop()
            _uplink = None


def status():
    with _lock:
        return _uplink.info() if _uplink else {'running': False}
