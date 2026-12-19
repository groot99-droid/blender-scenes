/* One 3D stage for a single model: loads it, frames it, lights it, plays its clips.
   Used by the model page and by tools/shoot_models.html. */
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

const LOOKS = {
  studio: { env: 0.75, key: [0xfff1de, 3.2], rim: [0xbcd4e8, 2.6], fill: [0xffffff, 0.5] },
  fire: { env: 0.16, key: [0xff9a45, 5.5], rim: [0x6f8aa5, 1.1], fill: [0xff7a2a, 0.9] },
  moon: { env: 0.2, key: [0xa9c8e6, 3.4], rim: [0xd6e6f5, 3.4], fill: [0x5f7f9f, 0.5] },
};

export class Stage {
  constructor(canvas, { preserve = false } = {}) {
    this.canvas = canvas;
    const r = (this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: preserve }));
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFSoftShadowMap;
    this.scene = new THREE.Scene();
    const pm = new THREE.PMREMGenerator(r);
    this.scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture;
    pm.dispose();
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableDamping: true, enablePan: false, maxPolarAngle: Math.PI * 0.56 });
    this.key = new THREE.DirectionalLight();
    this.rim = new THREE.DirectionalLight();
    this.fill = new THREE.DirectionalLight();
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.normalBias = 0.02;
    this.floor = new THREE.Mesh(new THREE.CircleGeometry(12, 48), new THREE.ShadowMaterial({ opacity: 0.55 }));
    this.floor.rotation.x = -Math.PI / 2;
    this.floor.receiveShadow = true;
    for (const l of [this.key, this.rim, this.fill]) this.scene.add(l, l.target);
    this.scene.add(this.floor);
    this.loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
    this.clock = new THREE.Clock();
    this.token = 0;
    this.look = "studio";
    this.paused = false;
    this.loop = this.loop.bind(this);
  }

  /** Resolves true when this model is on stage, false when a newer load overtook it. */
  async load(model, onProgress) {
    const mine = ++this.token;
    this.clear();
    const gltf = await this.loader.loadAsync(model.file, (e) => onProgress && onProgress(e.loaded / (model.bytes || e.total || 1)));
    if (mine !== this.token) return false;
    this.root = gltf.scene;
    this.mats = [];
    this.root.traverse((o) => {
      if (!o.isMesh) return;
      o.castShadow = o.receiveShadow = true;
      o.frustumCulled = false; // a skinned mesh keeps its rest-pose bounds
      this.mats.push(o.material);
    });
    this.scene.add(this.root);
    this.mixer = new THREE.AnimationMixer(this.root);
    this.clips = Object.fromEntries(gltf.animations.map((a) => [a.name, inPlace(a)]));
    this.action = null;
    this.fits = {};
    this.size = null;
    if (model.clips && model.clips.length) this.play(model.clips[0], 0);
    this.mixer.update(0);
    this.fit = this.action && this.fits[this.action.getClip().name];
    this.floor.visible = !model.hung;
    this.frame(model.kind === "character", model.turn);
    this.setLook(this.look);
    return true;
  }

  frame(person, turn) {
    this.root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(this.root, true);
    const c = box.getCenter(new THREE.Vector3());
    const size = (this.size = box.getSize(new THREE.Vector3()));
    this.root.position.x -= c.x;
    this.root.position.z -= c.z;
    this.root.position.y -= this.fit ? this.fit.low : box.min.y;
    if (this.fit) size.y = this.fit.tall;
    this.radius = size.length() / 2;
    this.target = new THREE.Vector3(0, size.y / 2, 0);
    this.azimuth = turn ?? (person ? 0.42 : 0.62);
    this.polar = person ? 1.47 : 1.24;
    this.home();
    const s = this.radius * 1.5;
    Object.assign(this.key.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 0.01, far: this.radius * 8 });
    this.key.shadow.camera.updateProjectionMatrix();
  }

  /** Put the camera back where the model was first framed. */
  home() {
    if (!this.root) return;
    const half = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const wide = Math.hypot(this.size.x, this.size.z) / 2;
    const tall = this.size.y / 2 + wide * Math.cos(this.polar);
    const d = Math.max(tall / Math.tan(half), wide / (Math.tan(half) * this.camera.aspect)) * 1.14 + wide * 0.6;
    this.controls.target.copy(this.target);
    this.camera.position.setFromSphericalCoords(d, this.polar, this.azimuth).add(this.target);
    this.camera.near = d / 100;
    this.camera.far = d * 12;
    this.camera.updateProjectionMatrix();
    this.controls.minDistance = this.radius * 0.5;
    this.controls.maxDistance = d * 1.8;
    this.controls.update();
  }

  setLook(name) {
    const L = LOOKS[(this.look = name)];
    const r = this.radius || 1;
    const t = this.target || new THREE.Vector3();
    for (const k of ["key", "rim", "fill"]) {
      this[k].color.set(L[k][0]);
      this[k].intensity = L[k][1];
      this[k].target.position.copy(t);
    }
    this.key.position.set(1.4 * r, 2.2 * r, 2.2 * r).add(t);
    this.rim.position.set(-2 * r, 1.8 * r, -2.2 * r).add(t);
    this.fill.position.set(-2 * r, 0.4 * r, 2 * r).add(t);
    for (const m of this.mats || []) m.envMapIntensity = L.env;
  }

  play(clip, fade = 0.3) {
    const a = this.clips && this.clips[clip.id];
    if (!a) return;
    const next = this.mixer.clipAction(a);
    const last = this.action;
    const fit = (this.fits[clip.id] ||= this.measure(next));
    if (this.size) this.refit(fit);
    if (last !== next) this.mixer.stopAllAction();
    if (last && last !== next && fade) last.play();
    next.reset();
    next.setLoop(clip.loop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
    next.clampWhenFinished = true;
    next.play();
    if (last && last !== next && fade) last.crossFadeTo(next, fade, false);
    this.action = next;
  }

  /** Lowest point and height of the body through a clip, relative to the model's own origin. */
  measure(action) {
    const v = new THREE.Vector3(), T = action.getClip().duration;
    let low = Infinity, high = -Infinity;
    this.mixer.stopAllAction();
    action.reset().play();
    for (const at of [0, 0.3, 0.6, 0.98]) {
      action.time = T * at;
      this.mixer.update(0);
      this.root.updateMatrixWorld(true);
      this.root.traverse((o) => {
        if (!o.isMesh) return;
        const n = o.geometry.attributes.position.count;
        for (let i = 0; i < n; i += 23) {
          o.getVertexPosition(i, v).applyMatrix4(o.matrixWorld);
          low = Math.min(low, v.y);
          high = Math.max(high, v.y);
        }
      });
    }
    action.stop();
    const y = this.root.position.y;
    return { low: low - y, tall: high - low };
  }

  /** Stand the model on the floor for this clip, and reframe when it is clearly taller or shorter than the last. */
  refit(fit) {
    this.root.position.y = -fit.low;
    if (Math.abs(fit.tall - this.size.y) < 0.12 * this.size.y) return;
    this.size.y = fit.tall;
    this.target.y = fit.tall / 2;
    this.home();
  }

  setPaused(p) { this.paused = p; }

  clear() {
    if (!this.root) return;
    this.mixer.stopAllAction();
    this.scene.remove(this.root);
    this.root.traverse((o) => {
      if (!o.isMesh) return;
      o.geometry.dispose();
      for (const v of Object.values(o.material)) if (v && v.isTexture) v.dispose();
      o.material.dispose();
    });
    this.root = this.mixer = null;
  }

  resize() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h || (w === this.w && h === this.h)) return;
    this.w = w;
    this.h = h;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.home();
  }

  draw(dt) {
    this.resize();
    if (this.mixer && !this.paused) this.mixer.update(dt);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  loop() {
    this.draw(Math.min(this.clock.getDelta(), 0.1));
    this.raf = requestAnimationFrame(this.loop);
  }
  start() {
    if (this.raf) return;
    this.clock.getDelta();
    this.loop();
  }
  stop() {
    cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.token++;
    this.clear();
  }
}

/** Walk and run may carry the hips forward: take the steady drift out so the clip loops on the spot. */
function inPlace(clip) {
  if (!/^(walk|run)$/.test(clip.name)) return clip;
  for (const t of clip.tracks) {
    if (!/^(hips|spine)\.position$/i.test(t.name)) continue;
    const n = t.times.length, v = t.values, T = t.times[n - 1] - t.times[0];
    if (n < 2 || !T) continue;
    for (let k = 0; k < 3; k++) {
      const d = v[(n - 1) * 3 + k] - v[k];
      for (let i = 0; i < n; i++) v[i * 3 + k] -= (d * (t.times[i] - t.times[0])) / T;
    }
  }
  return clip;
}
