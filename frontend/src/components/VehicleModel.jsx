import { useEffect, useRef } from 'react';
import {
  Box3, DirectionalLight, Group, HemisphereLight, MeshLambertMaterial,
  PerspectiveCamera, Scene, Vector3, WebGLRenderer,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
// ?inline embeds the model: Electron loads the app from file://, where fetching a .glb fails
import modelUrl from '../assets/rikshaw.glb?inline';

// Kept deliberately cheap for the Jetson, which is also running the camera AI
const FPS = 30;
const TURN_SPEED = 0.5;       // radians per second
const CAMERA_HEIGHT = 0.3;    // fixed viewing angle, as a fraction of the distance

// Turntable view: the model only turns about its vertical axis; there are no mouse/touch controls
const VehicleModel = ({ onError }) => {
  const mountRef = useRef(null);

  useEffect(() => {
    const mount = mountRef.current;
    let renderer;
    try {
      renderer = new WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'low-power' });
    } catch (err) {
      console.error('3D view unavailable:', err);
      onError?.();
      return undefined;
    }

    const width = mount.clientWidth;
    const height = mount.clientHeight;
    renderer.setPixelRatio(1);
    renderer.setSize(width, height);
    mount.appendChild(renderer.domElement);

    const scene = new Scene();
    const camera = new PerspectiveCamera(30, width / height, 0.1, 100);
    const sun = new DirectionalLight(0xffffff, 1.8);
    sun.position.set(2, 3, 4);
    scene.add(new HemisphereLight(0xffffff, 0x334155, 2), sun);

    const turntable = new Group();
    scene.add(turntable);

    let disposed = false;
    let last = 0;
    const render = (time) => {
      const elapsed = time - last;
      if (elapsed < 1000 / FPS - 1) return;
      last = time;
      turntable.rotation.y += TURN_SPEED * Math.min(elapsed, 100) / 1000;
      renderer.render(scene, camera);
    };

    const release = (object) => object.traverse((node) => {
      if (!node.isMesh) return;
      node.geometry.dispose();
      node.material.map?.dispose();
      node.material.dispose();
    });

    new GLTFLoader().load(modelUrl, ({ scene: model }) => {
      if (disposed) { release(model); return; }

      // Lambert shading is much cheaper than the PBR materials in the file
      model.traverse((node) => {
        if (!node.isMesh) return;
        const { map, color, transparent, opacity, side } = node.material;
        node.material.dispose();
        node.material = new MeshLambertMaterial({ map, color, transparent, opacity, side });
      });

      // Centre the model on the turning axis and frame it so no angle gets clipped
      const box = new Box3().setFromObject(model);
      const size = box.getSize(new Vector3());
      model.position.sub(box.getCenter(new Vector3()));
      turntable.add(model);

      const span = Math.hypot(size.x, size.z);
      const halfFov = Math.tan((camera.fov * Math.PI) / 360);
      const distance = Math.max(size.y / (2 * halfFov), span / (2 * halfFov * camera.aspect)) * 1.1 + span / 2;
      camera.position.set(0, distance * CAMERA_HEIGHT, distance);
      camera.lookAt(0, 0, 0);
      renderer.setAnimationLoop(render);
    }, undefined, (err) => {
      console.error('3D model failed to load:', err);
      if (!disposed) onError?.();
    });

    return () => {
      disposed = true;
      renderer.setAnimationLoop(null);
      release(turntable);
      renderer.dispose();
      renderer.forceContextLoss();   // free the GPU context when a camera feature takes over
      renderer.domElement.remove();
    };
  }, [onError]);

  return <div ref={mountRef} className="w-full h-full" />;
};

export default VehicleModel;
