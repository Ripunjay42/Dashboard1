import { useEffect, useRef } from 'react';
import {
  Box3, CanvasTexture, Color, DirectionalLight, Fog, Group, HemisphereLight, Mesh,
  MeshBasicMaterial, MeshLambertMaterial, PCFShadowMap, PerspectiveCamera,
  PlaneGeometry, Scene, Vector3, WebGLRenderer,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
// ?inline embeds the model: Electron loads the app from file://, where fetching a .glb fails
import modelUrl from '../assets/rikshaw.glb?inline';

// The scene is drawn only when it changes (load, resize, or while the vehicle is dragged).
// There is no animation loop: left alone, it costs the Jetson nothing.
const SKY = 0x111827;                   // matches the panel background (gray-900)
const CAMERA_POSITION = [0, 3.4, 7.2];  // behind and above; x = 0 keeps the road straight
const CAMERA_TARGET = [0, 0.8, -1.4];
const DRAG_SPEED = 0.01;                // radians of turn per pixel dragged sideways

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
  const verge = new MeshLambertMaterial({ color: 0x0b1220 });
  const asphalt = new MeshLambertMaterial({ color: 0x2b3242 });
  const white = new MeshLambertMaterial({ color: 0xe5e7eb });
  const yellow = new MeshLambertMaterial({ color: 0xfacc15 });

  const parts = [slab(80, 80, verge, 0, -0.02, -25), slab(8.4, 80, asphalt, 0, 0, -25)];
  parts[1].receiveShadow = true;
  for (const side of [-1, 1]) {
    parts.push(slab(0.12, 80, yellow, side * 3.9, 0.005, -25));
    for (let z = 8; z > -45; z -= 3) parts.push(slab(0.09, 1.4, white, side * 1.35, 0.005, z));
  }
  parts.slice(2).forEach((line) => { line.receiveShadow = true; });
  return parts;
};

const release = (object) => object.traverse((node) => {
  if (!node.isMesh) return;
  node.geometry.dispose();
  node.material.map?.dispose();
  node.material.dispose();
});

const VehicleModel = ({ onError }) => {
  const mountRef = useRef(null);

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
    mount.appendChild(renderer.domElement);

    const scene = new Scene();
    scene.background = new Color(SKY);
    scene.fog = new Fog(SKY, 10, 34);   // the road fades into the distance
    scene.add(...buildRoad());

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

    const draw = () => renderer.render(scene, camera);
    const resize = () => {
      const { clientWidth: width, clientHeight: height } = mount;
      if (!width || !height) return;
      renderer.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      draw();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(mount);
    renderer.domElement.addEventListener('webglcontextrestored', draw);
    resize();

    // Drag sideways to turn the vehicle. Up/down movement is ignored and the road stays put.
    const vehicle = new Group();
    scene.add(vehicle);
    const canvas = renderer.domElement;
    canvas.style.cursor = 'grab';
    canvas.style.touchAction = 'none';   // let touchscreens drag instead of scrolling
    let lastX = null;
    let frame = 0;
    const startDrag = (event) => {
      lastX = event.clientX;
      canvas.setPointerCapture(event.pointerId);
      canvas.style.cursor = 'grabbing';
    };
    const drag = (event) => {
      if (lastX === null) return;
      vehicle.rotation.y += (event.clientX - lastX) * DRAG_SPEED;
      lastX = event.clientX;
      // at most one redraw per screen refresh, however fast the pointer events arrive
      if (!frame) frame = requestAnimationFrame(() => { frame = 0; draw(); });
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
      draw();
    }, undefined, (err) => {
      console.error('3D model failed to load:', err);
      if (!disposed) onError?.();
    });

    return () => {
      disposed = true;
      observer.disconnect();
      cancelAnimationFrame(frame);
      Object.entries(dragEvents).forEach(([name, handler]) => canvas.removeEventListener(name, handler));
      renderer.domElement.removeEventListener('webglcontextrestored', draw);
      release(scene);
      sun.shadow.dispose();
      renderer.dispose();
      renderer.forceContextLoss();   // free the GPU context when a camera feature takes over
      renderer.domElement.remove();
    };
  }, [onError]);

  return <div ref={mountRef} className="absolute inset-0 overflow-hidden" />;
};

export default VehicleModel;
