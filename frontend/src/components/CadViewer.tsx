import React, { useMemo, useRef, useState } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { Grid, OrbitControls, Line } from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { RotateCcw, Ruler, Layers, Box } from 'lucide-react';
import type { CadResult } from '../types';

type ViewPreset = 'iso' | 'front' | 'back' | 'left' | 'right' | 'top' | 'bottom';
type RenderMode = 'solid_edges' | 'solid' | 'wireframe';

interface MeshProps {
  cad: CadResult;
  mode: RenderMode;
  measureActive: boolean;
  onPickPoint: (p: THREE.Vector3) => void;
}

const CadSolidMesh: React.FC<MeshProps> = ({ cad, mode, measureActive, onPickPoint }) => {
  const { geometry, edgeGeometry } = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    const verts = new Float32Array(cad.mesh.vertices);
    geom.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    geom.setIndex(cad.mesh.indices);
    geom.computeVertexNormals();

    let eGeom: THREE.BufferGeometry | null = null;
    if (cad.mesh.edges && cad.mesh.edges.length >= 6) {
      eGeom = new THREE.BufferGeometry();
      eGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(cad.mesh.edges), 3));
    }
    return { geometry: geom, edgeGeometry: eGeom };
  }, [cad]);

  return (
    <group rotation={[-Math.PI / 2, 0, 0]}>
      <mesh
        geometry={geometry}
        onClick={(e) => {
          if (!measureActive) return;
          e.stopPropagation();
          onPickPoint(e.point.clone());
        }}
      >
        {mode === 'wireframe' ? (
          <meshBasicMaterial color="#4b94ff" wireframe />
        ) : (
          <meshStandardMaterial
            color="#9db1cc"
            metalness={0.35}
            roughness={0.38}
            polygonOffset
            polygonOffsetFactor={1}
            polygonOffsetUnits={1}
          />
        )}
      </mesh>

      {mode === 'solid_edges' && edgeGeometry && (
        <lineSegments geometry={edgeGeometry}>
          <lineBasicMaterial color="#0f172a" linewidth={1} />
        </lineSegments>
      )}
    </group>
  );
};

const CameraController: React.FC<{
  preset: ViewPreset | null;
  radius: number;
  center: [number, number, number];
  controlsRef: React.RefObject<OrbitControlsImpl>;
  onApplied: () => void;
}> = ({ preset, radius, center, controlsRef, onApplied }) => {
  const { camera } = useThree();
  React.useEffect(() => {
    if (!preset) return;
    const dist = Math.max(radius * 2.4, 80);
    const [cx, cy, cz] = center;
    const dirs: Record<ViewPreset, [number, number, number]> = {
      iso: [dist * 0.78, dist * 0.65, dist * 0.78],
      front: [0, 0, dist],
      back: [0, 0, -dist],
      right: [dist, 0, 0],
      left: [-dist, 0, 0],
      top: [0, dist, 0.001],
      bottom: [0, -dist, 0.001],
    };
    const d = dirs[preset];
    camera.position.set(cx + d[0], cy + d[1], cz + d[2]);
    if (controlsRef.current) {
      controlsRef.current.target.set(cx, cy, cz);
      controlsRef.current.update();
    }
    onApplied();
  }, [preset, radius, center, camera, controlsRef, onApplied]);
  return null;
};

export const CadViewer: React.FC<{ cad: CadResult | null }> = ({ cad }) => {
  const [mode, setMode] = useState<RenderMode>('solid_edges');
  const [preset, setPreset] = useState<ViewPreset | null>('iso');
  const [showAxes, setShowAxes] = useState(true);
  const [measureActive, setMeasureActive] = useState(false);
  const [measurePts, setMeasurePts] = useState<THREE.Vector3[]>([]);
  const controlsRef = useRef<OrbitControlsImpl>(null);

  const { center, radius } = useMemo(() => {
    if (!cad) return { center: [0, 0, 0] as [number, number, number], radius: 60 };
    const bb = cad.properties.bounding_box;
    // Account for -90° X rotation mapping CAD Z-up to Three.js Y-up
    const cx = (bb.min_x + bb.max_x) / 2;
    const cy = (bb.min_z + bb.max_z) / 2;
    const cz = -(bb.min_y + bb.max_y) / 2;
    const r = Math.hypot(bb.size_x, bb.size_y, bb.size_z) * 0.55;
    return { center: [cx, cy, cz] as [number, number, number], radius: Math.max(r, 20) };
  }, [cad]);

  const handlePick = (p: THREE.Vector3) => {
    setMeasurePts((prev) => (prev.length >= 2 ? [p] : [...prev, p]));
  };

  const distanceMm =
    measurePts.length === 2 ? measurePts[0].distanceTo(measurePts[1]) : null;

  return (
    <div className="relative w-full h-full bg-obsidian flex flex-col overflow-hidden">
      {/* Top Viewer Toolbar */}
      <div className="absolute top-3 left-3 right-3 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <div className="flex items-center gap-1 bg-navy/90 backdrop-blur border border-border rounded-md p-1 pointer-events-auto">
          {(['iso', 'front', 'back', 'left', 'right', 'top', 'bottom'] as ViewPreset[]).map((v) => (
            <button
              key={v}
              type="button"
              onClick={() => setPreset(v)}
              className="px-2 py-1 text-[11px] font-medium uppercase tracking-wide text-slate-300 hover:text-white hover:bg-panel rounded transition-colors"
            >
              {v}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1 bg-navy/90 backdrop-blur border border-border rounded-md p-1 pointer-events-auto">
          <button
            type="button"
            onClick={() => setMode('solid_edges')}
            className={`px-2 py-1 text-[11px] rounded flex items-center gap-1 ${
              mode === 'solid_edges' ? 'bg-electric text-white' : 'text-slate-300 hover:bg-panel'
            }`}
            title="Solid with B-Rep Edges"
          >
            <Box className="w-3.5 h-3.5" /> Edges
          </button>
          <button
            type="button"
            onClick={() => setMode('solid')}
            className={`px-2 py-1 text-[11px] rounded ${
              mode === 'solid' ? 'bg-electric text-white' : 'text-slate-300 hover:bg-panel'
            }`}
          >
            Solid
          </button>
          <button
            type="button"
            onClick={() => setMode('wireframe')}
            className={`px-2 py-1 text-[11px] rounded ${
              mode === 'wireframe' ? 'bg-electric text-white' : 'text-slate-300 hover:bg-panel'
            }`}
          >
            Wire
          </button>
          <div className="w-px h-4 bg-border mx-0.5" />
          <button
            type="button"
            onClick={() => setShowAxes((s) => !s)}
            className={`px-2 py-1 text-[11px] rounded flex items-center gap-1 ${
              showAxes ? 'text-blue-300 bg-panel' : 'text-slate-400 hover:bg-panel'
            }`}
            title="Toggle Coordinate Axes"
          >
            <Layers className="w-3.5 h-3.5" /> Axes
          </button>
          <button
            type="button"
            onClick={() => {
              setMeasureActive((m) => !m);
              setMeasurePts([]);
            }}
            className={`px-2 py-1 text-[11px] rounded flex items-center gap-1 ${
              measureActive ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40' : 'text-slate-300 hover:bg-panel'
            }`}
            title="Click 2 points on model to measure distance"
          >
            <Ruler className="w-3.5 h-3.5" /> Measure
          </button>
          <button
            type="button"
            onClick={() => setPreset('iso')}
            className="p-1 text-slate-300 hover:text-white hover:bg-panel rounded"
            title="Reset Camera"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Measurement Overlay */}
      {measureActive && (
        <div className="absolute bottom-3 left-3 z-10 bg-navy/95 border border-amber-500/40 rounded-md px-3 py-2 text-xs text-amber-200 font-mono">
          {measurePts.length === 0 && 'Click point 1 on the 3D solid'}
          {measurePts.length === 1 && 'Click point 2 to measure distance'}
          {distanceMm !== null && `Distance: ${distanceMm.toFixed(2)} mm (click again to re-measure)`}
        </div>
      )}

      {/* B-Rep Stats Overlay */}
      {cad && (
        <div className="absolute bottom-3 right-3 z-10 bg-navy/90 backdrop-blur border border-border rounded-md px-3 py-1.5 text-[11px] font-mono text-slate-300 tabular-nums">
          {cad.properties.bounding_box.size_x.toFixed(1)} × {cad.properties.bounding_box.size_y.toFixed(1)} ×{' '}
          {cad.properties.bounding_box.size_z.toFixed(1)} mm &nbsp;|&nbsp;{' '}
          {cad.properties.volume_mm3.toLocaleString()} mm³ &nbsp;|&nbsp;{' '}
          {cad.properties.face_count} faces
        </div>
      )}

      {!cad ? (
        <div className="flex-1 flex flex-col items-center justify-center text-slate-500 blueprint-grid">
          <Box className="w-10 h-10 mb-3 opacity-40" />
          <div className="text-sm font-medium text-slate-300">No 3D solid loaded</div>
          <div className="text-xs text-slate-500 mt-1">
            Upload and reconstruct a drawing, or select a project conversion.
          </div>
        </div>
      ) : (
        <Canvas camera={{ fov: 38, near: 0.5, far: 50000, position: [140, 110, 140] }}>
          <color attach="background" args={['#0b0f17']} />
          <ambientLight intensity={0.6} />
          <directionalLight position={[180, 260, 140]} intensity={1.15} />
          <directionalLight position={[-150, 90, -140]} intensity={0.45} />
          <directionalLight position={[0, -160, 0]} intensity={0.25} />

          <CadSolidMesh cad={cad} mode={mode} measureActive={measureActive} onPickPoint={handlePick} />

          {measurePts.map((pt, i) => (
            <mesh key={i} position={pt}>
              <sphereGeometry args={[Math.max(1.2, radius * 0.02), 16, 16]} />
              <meshBasicMaterial color="#f59e0b" />
            </mesh>
          ))}
          {measurePts.length === 2 && (
            <Line
              points={[
                [measurePts[0].x, measurePts[0].y, measurePts[0].z],
                [measurePts[1].x, measurePts[1].y, measurePts[1].z],
              ]}
              color="#f59e0b"
              lineWidth={2}
            />
          )}

          <Grid
            position={[0, -0.05, 0]}
            args={[400, 400]}
            cellSize={10}
            cellThickness={0.5}
            cellColor="#1e293b"
            sectionSize={50}
            sectionThickness={1}
            sectionColor="#2d3f5a"
            fadeDistance={420}
          />
          {showAxes && <axesHelper args={[Math.max(50, radius * 0.9)]} />}

          <OrbitControls ref={controlsRef} makeDefault enableDamping dampingFactor={0.08} />
          <CameraController
            preset={preset}
            radius={radius}
            center={center}
            controlsRef={controlsRef}
            onApplied={() => setPreset(null)}
          />
        </Canvas>
      )}
    </div>
  );
};
