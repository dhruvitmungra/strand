import {
  BufferAttribute,
  Matrix4,
  Mesh,
  NoBlending,
  PerspectiveCamera,
  Quaternion,
  Scene,
  ShaderMaterial,
  SphereGeometry,
  Vector3,
  WebGLRenderer,
} from 'three';
import { Smoother } from '../strand/stabilise';
import { hairlineHeight, SKULL } from './headShape';

/** Long side of the guide image. It only carries shape, so it can be small. */
const LONG_SIDE = 512;

/** MediaPipe's pose assumes this virtual camera. */
const FOV = 63;

const vertexShader = /* glsl */ `
  attribute vec3 strand;
  attribute float aboveHairline;
  varying vec2 vStrand;
  varying float vDepth;
  varying float vAbove;

  void main() {
    vec4 view = modelViewMatrix * vec4(position, 1.0);
    vec4 centre = modelViewMatrix * vec4(0.0, ${SKULL.centre.y.toFixed(1)}, ${SKULL.centre.z.toFixed(1)}, 1.0);
    vStrand = (modelViewMatrix * vec4(strand, 0.0)).xy;
    vDepth = clamp((view.z - centre.z) / 22.0 + 0.5, 0.0, 1.0);
    vAbove = aboveHairline;
    gl_Position = projectionMatrix * view;
  }
`;

// Red/green: strand direction. Blue: depth. Alpha: how much hair is here.
const fragmentShader = /* glsl */ `
  varying vec2 vStrand;
  varying float vDepth;
  varying float vAbove;

  void main() {
    float cover = smoothstep(-0.35, 0.75, vAbove);
    if (cover <= 0.0) discard;
    gl_FragColor = vec4(vStrand * 0.5 + 0.5, vDepth, cover);
  }
`;

function buzzCutGeometry(length: number): SphereGeometry {
  const geometry = new SphereGeometry(1, 96, 72);
  const position = geometry.getAttribute('position') as BufferAttribute;
  const strand = new Float32Array(position.count * 3);
  const above = new Float32Array(position.count);
  // Hair fans out from the whorl, slightly behind the top of the head.
  const whorl = new Vector3(0, 0.93, -0.36).normalize();
  const n = new Vector3();
  const d = new Vector3();

  for (let i = 0; i < position.count; i++) {
    n.fromBufferAttribute(position, i);
    const x = SKULL.centre.x + n.x * (SKULL.radius.x + length);
    const y = SKULL.centre.y + n.y * (SKULL.radius.y + length);
    const z = SKULL.centre.z + n.z * (SKULL.radius.z + length);
    position.setXYZ(i, x, y, z);

    d.subVectors(n, whorl);
    d.addScaledVector(n, -d.dot(n));
    if (d.lengthSq() > 1e-8) d.normalize();
    d.toArray(strand, i * 3);

    above[i] = y - hairlineHeight(x - SKULL.centre.x, z - SKULL.centre.z);
  }
  geometry.setAttribute('strand', new BufferAttribute(strand, 3));
  geometry.setAttribute('aboveHairline', new BufferAttribute(above, 1));
  return geometry;
}

/** Draws the 3D shape that tells the model where hair goes. */
export class HairGuide {
  readonly canvas = document.createElement('canvas');
  private readonly renderer: WebGLRenderer;
  private readonly scene = new Scene();
  private readonly camera = new PerspectiveCamera(FOV, 1, 1, 1000);
  private readonly mesh: Mesh<SphereGeometry, ShaderMaterial>;

  private readonly raw = new Matrix4();
  private readonly position = new Vector3();
  private readonly rotation = new Quaternion();
  private readonly previous = new Quaternion();
  private readonly scale = new Vector3();
  private readonly smoothPosition = new Smoother(3, 1.2, 0.25);
  private readonly smoothRotation = new Smoother(4, 1.2, 6);
  private readonly smoothScale = new Smoother(3, 0.8, 0.5);

  constructor() {
    this.renderer = new WebGLRenderer({
      canvas: this.canvas,
      alpha: true,
      premultipliedAlpha: false,
      antialias: true,
    });
    this.renderer.setPixelRatio(1);
    this.renderer.setClearColor(0x000000, 0);
    this.mesh = new Mesh(
      buzzCutGeometry(0.35),
      new ShaderMaterial({ vertexShader, fragmentShader, blending: NoBlending }),
    );
    this.mesh.matrixAutoUpdate = false;
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);
  }

  resize(frameWidth: number, frameHeight: number): void {
    const k = LONG_SIDE / Math.max(frameWidth, frameHeight);
    this.renderer.setSize(Math.round(frameWidth * k), Math.round(frameHeight * k), false);
    this.camera.aspect = frameWidth / frameHeight;
    this.camera.updateProjectionMatrix();
  }

  render(pose: readonly number[], seconds: number): void {
    this.raw.fromArray(pose).decompose(this.position, this.rotation, this.scale);
    // q and -q are the same rotation; keep the sign steady or smoothing breaks.
    if (this.rotation.dot(this.previous) < 0) {
      const { x, y, z, w } = this.rotation;
      this.rotation.set(-x, -y, -z, -w);
    }
    this.previous.copy(this.rotation);

    this.position.fromArray(this.smoothPosition.next(this.position.toArray(), seconds));
    this.rotation.fromArray(this.smoothRotation.next(this.rotation.toArray(), seconds)).normalize();
    this.scale.fromArray(this.smoothScale.next(this.scale.toArray(), seconds));

    this.mesh.matrix.compose(this.position, this.rotation, this.scale);
    this.renderer.render(this.scene, this.camera);
  }

  /** Call when the face is lost, so the next one does not glide in. */
  reset(): void {
    this.smoothPosition.reset();
    this.smoothRotation.reset();
    this.smoothScale.reset();
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
    this.renderer.dispose();
  }
}
