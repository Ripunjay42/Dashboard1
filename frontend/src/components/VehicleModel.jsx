import { useEffect, useRef } from 'react';
import { MdSensors, MdVideocam } from 'react-icons/md';
import {
  Box3, CanvasTexture, Color, DirectionalLight, Fog, Group, HemisphereLight, Mesh,
  MeshBasicMaterial, MeshLambertMaterial, PCFShadowMap, PerspectiveCamera,
  PlaneGeometry, Raycaster, Scene, Vector3, WebGLRenderer,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
// ?inline embeds the model: Electron loads the app from file://, where fetching a .glb fails
import modelUrl from '../assets/rikshaw.glb?inline';

// The road scrolls under the vehicle at FPS frames per second. To stay light on the Jetson the
// shadow map and the sensor markers are only recalculated when the vehicle is turned.
// The home view is unmounted while a camera feature runs, so it never competes with detection.
const SKY = 0x090d16;                   // matches the home panel background
const CAMERA_POSITION = [0, 3.4, 7.2];  // behind and above; x = 0 keeps the road straight
const CAMERA_TARGET = [0, 0.8, -1.4];
const DRAG_SPEED = 0.01;                // radians of turn per pixel dragged sideways
const FPS = 30;
const CRUISE = 4;                       // road speed (units/s) when the vehicle speed is 0
const DASH_GAP = 3;
const STUD_GAP = 4;

// Sensor positions in the model's own coordinates (+z is its front), as in the digital twin.
// Colours follow the feature buttons.
const SENSORS = [
  { id: 'front', name: 'Pothole Camera', place: 'Front', color: '#fb923c', at: [0, 0.82, 1.1] },
  { id: 'roof', name: 'Pothole Camera', place: 'Roof', color: '#fb923c', at: [0, 1.99, 0.75] },
  { id: 'left', name: 'Blind Spot Camera', place: 'Left mirror', color: '#c084fc', at: [0.74, 1.49, 0.7] },
  { id: 'right', name: 'Blind Spot Camera', place: 'Right mirror', color: '#c084fc', at: [-0.74, 1.49, 0.7] },
  { id: 'cabin', name: 'DMS Camera', place: 'Driver', color: '#60a5fa', at: [0, 1.18, 0.8] },
  { id: 'under', name: 'Under-Chassis Sensor', place: 'Rear, bottom', color: '#34d399', at: [0, 0.32, -1.5], icon: MdSensors },
];
const ALERT_COLOR = '#ef4444';

// Soft dark patch that grounds the vehicle where it meets the road
const contactShadowTexture = () => {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const gradient = ctx.createRadialGradient(64, 64, 8, 64, 64, 64);
  gradient.addColorStop(0, 'rgba(0,0,0,0.75)');
  gradient.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 128, 128);
  return new CanvasTexture(canvas);
};

// Flat rectangle lying on the ground
const slab = (width, length, material, x, y, z) => {
  const mesh = new Mesh(new PlaneGeometry(width, length), material);
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.set(x, y, z);
  return mesh;
};

const buildRoad = () => {
  const verge = new MeshLambertMaterial({ color: 0x05080f });
  const asphalt = new MeshLambertMaterial({ color: 0x1b202c });
  const white = new MeshLambertMaterial({ color: 0xb9bec8 });
  const yellow = new MeshLambertMaterial({ color: 0xd4a912 });

  const glow = new MeshBasicMaterial({ color: 0x22d3ee });
  const wind = new MeshBasicMaterial({ color: 0x67e8f9, transparent: true, opacity: 0.22, depthWrite: false });

  const parts = [slab(80, 80, verge, 0, -0.02, -25), slab(8.4, 80, asphalt, 0, 0, -25)];
  // everything in these three groups moves towards the viewer
  const dashes = new Group();
  const studs = new Group();
  const streaks = new Group();
  parts[1].receiveShadow = true;
  for (const side of [-1, 1]) {
    parts.push(slab(0.12, 80, yellow, side * 3.9, 0.005, -25));
    for (let z = 8; z > -45; z -= DASH_GAP) dashes.add(slab(0.09, 1.4, white, side * 1.35, 0.005, z));
    for (let z = 8; z > -45; z -= STUD_GAP) studs.add(slab(0.16, 0.5, glow, side * 4.45, 0.005, z));
    [2.3, 3.1, 5.2].forEach((x, i) => streaks.add(slab(0.035, 3.2, wind, side * x, 0.012, -i * 9 - (side + 1) * 4)));
  }
  [...parts.slice(2), ...dashes.children].forEach((line) => { line.receiveShadow = true; });
  return { parts: [...parts, dashes, studs, streaks], dashes, studs, streaks };
};

const release = (object) => object.traverse((node) => {
  if (!node.isMesh) return;
  node.geometry.dispose();
  node.material.map?.dispose();
  node.material.dispose();
});

const VehicleModel = ({ onError, speed = 0, pirAlert = 0 }) => {
  const mountRef = useRef(null);
  const markerRefs = useRef({});
  const speedRef = useRef(speed);
  useEffect(() => { speedRef.current = speed; }, [speed]);

  useEffect(() => {
    const mount = mountRef.current;
    let renderer;
    try {
      renderer = new WebGLRenderer({ antialias: true, powerPreference: 'low-power' });
    } catch (err) {
      console.error('3D view unavailable:', err);
      onError?.();
      return undefined;
    }
    renderer.setPixelRatio(1);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = PCFShadowMap;
    renderer.shadowMap.autoUpdate = false;   // only the road moves, and it casts no shadow
    mount.appendChild(renderer.domElement);

    const scene = new Scene();
    scene.background = new Color(SKY);
    scene.fog = new Fog(SKY, 10, 34);   // the road fades into the distance
    const road = buildRoad();
    scene.add(...road.parts);

    const camera = new PerspectiveCamera(35, 1, 0.1, 100);
    camera.position.set(...CAMERA_POSITION);
    camera.lookAt(...CAMERA_TARGET);

    const sun = new DirectionalLight(0xffffff, 2.2);
    sun.position.set(-3, 6, 3);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 1, far: 16 });
    sun.shadow.radius = 4;
    sun.shadow.normalBias = 0.02;
    scene.add(new HemisphereLight(0xffffff, 0x334155, 1.6), sun);

    // Sensor badges are HTML elements kept over their points on the model
    let body = null;
    let moved = true;   // vehicle turned or view resized since the badges were last placed
    const point = new Vector3();
    const direction = new Vector3();
    const raycaster = new Raycaster();
    const placeMarkers = () => {
      if (!body) return;
      body.updateWorldMatrix(true, true);
      for (const { id, at } of SENSORS) {
        const marker = markerRefs.current[id];
        if (!marker) continue;
        body.localToWorld(point.set(...at));
        // dimmed while the vehicle itself is between the sensor and the viewer
        direction.copy(point).sub(camera.position);
        raycaster.far = direction.length() - 0.08;
        raycaster.set(camera.position, direction.normalize());
        const hidden = raycaster.intersectObject(body, true).length > 0;
        point.project(camera);
        marker.style.transform = `translate(${(point.x + 1) / 2 * mount.clientWidth}px, ${(1 - point.y) / 2 * mount.clientHeight}px)`;
        marker.style.opacity = hidden ? 0.55 : 1;
      }
    };

    const draw = () => {
      renderer.render(scene, camera);
      if (moved) { moved = false; placeMarkers(); }
    };
    const turned = () => {
      moved = true;
      renderer.shadowMap.needsUpdate = true;
    };
    const restored = () => { turned(); draw(); };
    const resize = () => {
      const { clientWidth: width, clientHeight: height } = mount;
      if (!width || !height) return;
      renderer.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      turned();
      draw();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(mount);
    renderer.domElement.addEventListener('webglcontextrestored', restored);
    resize();

    // Drive: scroll the road towards the viewer, faster as the vehicle speeds up
    let travel = 0;
    let last = 0;
    let loop = requestAnimationFrame(function tick(now) {
      loop = requestAnimationFrame(tick);
      if (now - last < 1000 / FPS - 2) return;
      const step = Math.min((now - last) / 1000, 0.1) * (CRUISE + speedRef.current * 0.1);
      last = now;
      travel += step;
      road.dashes.position.z = travel % DASH_GAP;
      road.studs.position.z = travel % STUD_GAP;
      for (const streak of road.streaks.children) {
        streak.position.z += step * 1.8;
        if (streak.position.z > 9) streak.position.z -= 34;
      }
      draw();
    });

    // Drag sideways to turn the vehicle. Up/down movement is ignored and the road stays put.
    const vehicle = new Group();
    scene.add(vehicle);
    const canvas = renderer.domElement;
    canvas.style.cursor = 'grab';
    canvas.style.touchAction = 'none';   // let touchscreens drag instead of scrolling
    let lastX = null;
    const startDrag = (event) => {
      lastX = event.clientX;
      canvas.setPointerCapture(event.pointerId);
      canvas.style.cursor = 'grabbing';
    };
    const drag = (event) => {
      if (lastX === null) return;
      vehicle.rotation.y += (event.clientX - lastX) * DRAG_SPEED;
      lastX = event.clientX;
      turned();   // drawn by the next frame of the road animation
    };
    const endDrag = () => {
      lastX = null;
      canvas.style.cursor = 'grab';
    };
    const dragEvents = { pointerdown: startDrag, pointermove: drag, pointerup: endDrag, pointercancel: endDrag };
    Object.entries(dragEvents).forEach(([name, handler]) => canvas.addEventListener(name, handler));

    let disposed = false;
    new GLTFLoader().load(modelUrl, ({ scene: model }) => {
      if (disposed) { release(model); return; }

      // Lambert shading is much cheaper than the PBR materials in the file
      model.traverse((node) => {
        if (!node.isMesh) return;
        const { map, color, transparent, opacity, side } = node.material;
        node.material.dispose();
        node.material = new MeshLambertMaterial({ map, color, transparent, opacity, side });
        node.castShadow = true;
        node.receiveShadow = true;
      });

      model.rotation.y = Math.PI;       // the model faces +z; turn it to face up the road
      const box = new Box3().setFromObject(model);
      const center = box.getCenter(new Vector3());
      model.position.set(-center.x, -box.min.y, -center.z);   // centred, wheels on the road

      const size = box.getSize(new Vector3());
      const contact = slab(size.x * 1.5, size.z * 1.35, new MeshBasicMaterial({
        map: contactShadowTexture(), transparent: true, depthWrite: false,
      }), 0, 0.01, 0);

      vehicle.add(contact, model);
      body = model;
      turned();
      draw();
    }, undefined, (err) => {
      console.error('3D model failed to load:', err);
      if (!disposed) onError?.();
    });

    return () => {
      disposed = true;
      observer.disconnect();
      cancelAnimationFrame(loop);
      Object.entries(dragEvents).forEach(([name, handler]) => canvas.removeEventListener(name, handler));
      renderer.domElement.removeEventListener('webglcontextrestored', restored);
      release(scene);
      sun.shadow.dispose();
      renderer.dispose();
      renderer.forceContextLoss();   // free the GPU context when a camera feature takes over
      renderer.domElement.remove();
    };
  }, [onError]);

  return (
    <div className="absolute inset-0 overflow-hidden isolate">
      <div ref={mountRef} className="absolute inset-0" />
      {SENSORS.map((sensor) => {
        const alert = sensor.id === 'under' && pirAlert === 1;
        const color = alert ? ALERT_COLOR : sensor.color;
        const Icon = sensor.icon || MdVideocam;
        return (
          <div key={sensor.id} ref={(el) => { markerRefs.current[sensor.id] = el; }} className="group absolute left-0 top-0 opacity-0 hover:z-10">
            <div className="relative -translate-x-1/2 -translate-y-1/2">
              <div
                className="relative flex items-center justify-center w-8 h-8 rounded-full"
                style={{ background: 'rgba(2, 6, 23, 0.78)', border: `1.5px solid ${color}`, boxShadow: `0 0 ${alert ? 28 : 14}px ${color}, inset 0 0 8px ${color}55` }}
              >
                <Icon className="w-5 h-5" style={{ color, filter: `drop-shadow(0 0 4px ${color})` }} />
              </div>
              <div className="absolute inset-0 rounded-full border-2 animate-ping pointer-events-none" style={{ borderColor: color, animationDuration: alert ? '0.6s' : '1.8s' }} />
              <div className="absolute left-1/2 -translate-x-1/2 top-full mt-2 opacity-0 group-hover:opacity-100 transition-opacity bg-slate-900 border border-cyan-500/50 rounded-lg px-3 py-1.5 whitespace-nowrap pointer-events-none">
                <div className="text-[13px] text-cyan-300 font-bold">{sensor.name}</div>
                <div className="text-[11px] text-cyan-200">{sensor.place}</div>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
};

export default VehicleModel;
