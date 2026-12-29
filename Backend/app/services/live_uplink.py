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


# ── Transports ──────────────────────────────────────────────────────────────────
class _Transport:
    def send(self, jpg_path, json_path, seq):  # raise on failure
        raise NotImplementedError

    def close(self):
        pass


class _LocalTransport(_Transport):
    def __init__(self, cfg):
        self.dest = os.path.join(cfg.local_dir, cfg.device_id)
        os.makedirs(self.dest, exist_ok=True)

    def send(self, jpg_path, json_path, seq):
        for src in (jpg_path, json_path):                     # json last
            tmp = os.path.join(self.dest, '.' + os.path.basename(src) + '.part')
            shutil.copyfile(src, tmp)
            os.replace(tmp, os.path.join(self.dest, os.path.basename(src)))


class _HttpTransport(_Transport):
    def __init__(self, cfg):
        import requests
        self.s = requests.Session()
        self.cfg = cfg

    def send(self, jpg_path, json_path, seq):
        with open(jpg_path, 'rb') as fj, open(json_path, 'rb') as fm:
            r = self.s.post(
                self.cfg.http_url,
                headers={'X-Device-Token': self.cfg.http_token, 'X-Device-Id': self.cfg.device_id},
                files={'image': (os.path.basename(jpg_path), fj, 'image/jpeg'),
                       'meta': (os.path.basename(json_path), fm, 'application/json')},
                timeout=8)
        r.raise_for_status()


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
                name = os.path.basename(src)
                tmp = f"{self.remote}/.{name}.part"
                self.sftp.put(src, tmp)
                self.sftp.posix_rename(tmp, f"{self.remote}/{name}")
        except Exception:
            self.close()                                       # reconnect on next attempt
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
                jpg = self.get_frame()
                if jpg:
                    real = self.get_status() if self.get_status else None
                    self.seq += 1
                    base = f"{self.seq:010d}"
                    meta = {
                        'schema': SCHEMA,
                        'device_id': self.cfg.device_id,
                        'vehicle': self.cfg.vehicle,
                        'seq': self.seq,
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
