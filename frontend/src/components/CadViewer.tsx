import React, { useMemo, useRef, useState } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { Grid, Line, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import {
  Box,
  CircleDot,
  Layers,
  MousePointer2,
  PenTool,
  RotateCcw,
  Ruler,
  Scissors,
  Sparkles,
  Square,
  Spline,
} from 'lucide-react';
import type { CadResult, TopologyEdge, TopologyFace, TopologyVertex } from '../types';

type ViewPreset = 'iso' | 'front' | 'back' | 'left' | 'right' | 'top' | 'bottom';
type RenderMode = 'solid_edges' | 'solid' | 'wireframe';
export type SelectionMode = 'body' | 'face' | 'edge' | 'vertex';

export interface CadSelection {
  kind: 'face' | 'edge' | 'vertex' | null;
  face?: TopologyFace;
  edges?: TopologyEdge[];
  vertex?: TopologyVertex;
}

interface MeshProps {
  cad: CadResult;
  mode: RenderMode;
  measureActive: boolean;
  selectionMode: SelectionMode;
  selection: CadSelection;
  onPickPoint: (p: THREE.Vector3) => void;
  onSelectFace: (face: TopologyFace) => void;
  onSelectEdge: (edge: TopologyEdge, multi: boolean) => void;
  onSelectVertex: (vert: TopologyVertex) => void;
}

const CadSolidMesh: React.FC<MeshProps> = ({
  cad,
  mode,
  measureActive,
  selectionMode,
  selection,
  onPickPoint,
  onSelectFace,
  onSelectEdge,
  onSelectVertex,
}) => {
  const { geometry, edgeGeometry, highlightFaceGeom, edgePolylines, verticesMeta } = useMemo(() => {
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

    // Build highlighted triangle overlay for selected B-Rep face
    let hFaceGeom: THREE.BufferGeometry | null = null;
    const faceTriIds = cad.mesh.face_tri_ids;
    if (selection.kind === 'face' && selection.face && faceTriIds && faceTriIds.length > 0) {
      const targetId = selection.face.id;
      const triPositions: number[] = [];
      for (let t = 0; t < faceTriIds.length; t++) {
        if (faceTriIds[t] !== targetId) continue;
        const i0 = cad.mesh.indices[t * 3] * 3;
        const i1 = cad.mesh.indices[t * 3 + 1] * 3;
        const i2 = cad.mesh.indices[t * 3 + 2] * 3;
        triPositions.push(
          verts[i0], verts[i0 + 1], verts[i0 + 2],
          verts[i1], verts[i1 + 1], verts[i1 + 2],
          verts[i2], verts[i2 + 1], verts[i2 + 2],
        );
      }
      if (triPositions.length > 0) {
        hFaceGeom = new THREE.BufferGeometry();
        hFaceGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(triPositions), 3));
        hFaceGeom.computeVertexNormals();
      }
    }

    return {
      geometry: geom,
      edgeGeometry: eGeom,
      highlightFaceGeom: hFaceGeom,
      edgePolylines: cad.mesh.topology?.edges || [],
      verticesMeta: cad.mesh.topology?.vertices || [],
    };
  }, [cad, selection]);

  const selectedEdgeIds = useMemo(
    () => new Set((selection.edges || []).map((e) => e.id)),
    [selection.edges],
  );

  // Convert CAD Z-up vertices to Three.js Y-up inside the rotated group?
  // Note: the <group rotation={[-Math.PI / 2, 0, 0]}> keeps raw CAD (X, Y, Z) coordinates directly!
  return (
    <group rotation={[-Math.PI / 2, 0, 0]}>
      <mesh
        geometry={geometry}
        onClick={(e) => {
          if (measureActive) {
            e.stopPropagation();
            onPickPoint(e.point.clone());
            return;
          }
          if (selectionMode === 'face' && typeof e.faceIndex === 'number' && cad.mesh.face_tri_ids) {
            e.stopPropagation();
            const fid = cad.mesh.face_tri_ids[e.faceIndex];
            const found = cad.mesh.topology?.faces?.find((f) => f.id === fid);
            if (found) onSelectFace(found);
          }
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
          <lineBasicMaterial color="#0f172a" />
        </lineSegments>
      )}

      {/* Selected B-Rep face highlight */}
      {highlightFaceGeom && (
        <mesh geometry={highlightFaceGeom}>
          <meshBasicMaterial
            color="#38bdf8"
            transparent
            opacity={0.5}
            side={THREE.DoubleSide}
            depthTest={true}
            polygonOffset
            polygonOffsetFactor={-2}
          />
        </mesh>
      )}

      {/* Pickable B-Rep edges (shown when Edge mode active) */}
      {selectionMode === 'edge' &&
        edgePolylines.map((edge) => {
          const isSel = selectedEdgeIds.has(edge.id);
          return (
            <Line
              key={edge.id}
              points={edge.pts.map((p) => [p[0], p[1], p[2]] as [number, number, number])}
              color={isSel ? '#f59e0b' : '#38bdf8'}
              lineWidth={isSel ? 4.5 : 1.8}
              onClick={(e) => {
                e.stopPropagation();
                onSelectEdge(edge, Boolean(e.shiftKey));
              }}
            />
          );
        })}

      {/* Persistent highlight for selected edges even outside Edge mode */}
      {selectionMode !== 'edge' &&
        selection.kind === 'edge' &&
        (selection.edges || []).map((edge) => (
          <Line
            key={`sel_${edge.id}`}
            points={edge.pts.map((p) => [p[0], p[1], p[2]] as [number, number, number])}
            color="#f59e0b"
            lineWidth={4.5}
          />
        ))}

      {/* Pickable B-Rep vertices (shown when Vertex mode active) */}
      {selectionMode === 'vertex' &&
        verticesMeta.map((v) => {
          const isSel = selection.kind === 'vertex' && selection.vertex?.id === v.id;
          return (
            <mesh
              key={v.id}
              position={[v.pos[0], v.pos[1], v.pos[2]]}
              onClick={(e) => {
                e.stopPropagation();
                onSelectVertex(v);
              }}
            >
              <sphereGeometry args={[isSel ? 2.4 : 1.35, 12, 12]} />
              <meshBasicMaterial color={isSel ? '#22c55e' : '#38bdf8'} />
            </mesh>
          );
        })}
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

interface ViewerProps {
  cad: CadResult | null;
  selectionMode?: SelectionMode;
  onSelectionModeChange?: (m: SelectionMode) => void;
  selection?: CadSelection;
  onSelectionChange?: (s: CadSelection) => void;
  onQuickSketchOnFace?: (face: TopologyFace) => void;
  onQuickHoleOnFace?: (face: TopologyFace) => void;
  onQuickFilletEdges?: (edgeIds: number[]) => void;
  onQuickChamferEdges?: (edgeIds: number[]) => void;
}

export const CadViewer: React.FC<ViewerProps> = ({
  cad,
  selectionMode = 'body',
  onSelectionModeChange,
  selection = { kind: null },
  onSelectionChange,
  onQuickSketchOnFace,
  onQuickHoleOnFace,
  onQuickFilletEdges,
  onQuickChamferEdges,
}) => {
  const [mode, setMode] = useState<RenderMode>('solid_edges');
  const [preset, setPreset] = useState<ViewPreset | null>('iso');
  const [showAxes, setShowAxes] = useState(true);
  const [measureActive, setMeasureActive] = useState(false);
  const [measurePts, setMeasurePts] = useState<THREE.Vector3[]>([]);
  const controlsRef = useRef<OrbitControlsImpl>(null);

  const { center, radius } = useMemo(() => {
    if (!cad) return { center: [0, 0, 0] as [number, number, number], radius: 60 };
    const bb = cad.properties.bounding_box;
    const cx = (bb.min_x + bb.max_x) / 2;
    const cy = (bb.min_z + bb.max_z) / 2;
    const cz = -(bb.min_y + bb.max_y) / 2;
    const r = Math.hypot(bb.size_x, bb.size_y, bb.size_z) * 0.55;
    return { center: [cx, cy, cz] as [number, number, number], radius: Math.max(r, 20) };
  }, [cad]);

  const handlePick = (p: THREE.Vector3) => {
    setMeasurePts((prev) => (prev.length >= 2 ? [p] : [...prev, p]));
  };

  const handleSelectFace = (face: TopologyFace) => {
    onSelectionChange?.({ kind: 'face', face });
  };

  const handleSelectEdge = (edge: TopologyEdge, multi: boolean) => {
    if (!onSelectionChange) return;
    if (multi && selection.kind === 'edge' && selection.edges) {
      const exists = selection.edges.some((e) => e.id === edge.id);
      const next = exists
        ? selection.edges.filter((e) => e.id !== edge.id)
        : [...selection.edges, edge];
      onSelectionChange(next.length ? { kind: 'edge', edges: next } : { kind: null });
    } else {
      onSelectionChange({ kind: 'edge', edges: [edge] });
    }
  };

  const handleSelectVertex = (vertex: TopologyVertex) => {
    onSelectionChange?.({ kind: 'vertex', vertex });
  };

  const distanceMm = measurePts.length === 2 ? measurePts[0].distanceTo(measurePts[1]) : null;
  const hasTopology = Boolean(cad?.mesh?.topology?.faces?.length);

  return (
    <div className="relative w-full h-full bg-obsidian flex flex-col overflow-hidden">
      {/* Top Viewer Toolbar */}
      <div className="absolute top-2.5 left-2.5 right-2.5 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        {/* Orientation presets */}
        <div className="flex items-center gap-0.5 bg-navy/90 backdrop-blur border border-border rounded-md p-1 pointer-events-auto">
          {(['iso', 'front', 'back', 'left', 'right', 'top', 'bottom'] as ViewPreset[]).map((v) => (
            <button
              key={v}
              type="button"
              onClick={() => setPreset(v)}
              className="px-1.5 py-1 text-[10px] font-medium uppercase tracking-wide text-slate-300 hover:text-white hover:bg-panel rounded transition-colors"
            >
              {v}
            </button>
          ))}
        </div>

        {/* Selection Mode Picker */}
        {hasTopology && onSelectionModeChange && (
          <div className="flex items-center gap-0.5 bg-navy/90 backdrop-blur border border-border rounded-md p-1 pointer-events-auto">
            {([
              { id: 'body', label: 'Orbit', icon: MousePointer2, tip: 'Orbit / View' },
              { id: 'face', label: 'Face', icon: Square, tip: 'Select B-Rep Face (Sketch/Hole)' },
              { id: 'edge', label: 'Edge', icon: Spline, tip: 'Select B-Rep Edge (Shift+click multi)' },
              { id: 'vertex', label: 'Vertex', icon: CircleDot, tip: 'Select Vertex' },
            ] as const).map(({ id, label, icon: Icon, tip }) => (
              <button
                key={id}
                type="button"
                title={tip}
                onClick={() => {
                  setMeasureActive(false);
                  onSelectionModeChange(id);
                  if (id === 'body') onSelectionChange?.({ kind: null });
                }}
                className={`px-2 py-1 text-[10px] font-medium rounded flex items-center gap-1 transition-colors ${
                  selectionMode === id && !measureActive
                    ? 'bg-electric text-white'
                    : 'text-slate-300 hover:bg-panel'
                }`}
              >
                <Icon className="w-3 h-3" /> {label}
              </button>
            ))}
          </div>
        )}

        {/* Display mode + tools */}
        <div className="flex items-center gap-0.5 bg-navy/90 backdrop-blur border border-border rounded-md p-1 pointer-events-auto">
          <button
            type="button"
            onClick={() => setMode('solid_edges')}
            className={`px-2 py-1 text-[10px] rounded flex items-center gap-1 ${
              mode === 'solid_edges' ? 'bg-electric text-white' : 'text-slate-300 hover:bg-panel'
            }`}
            title="Solid with B-Rep Edges"
          >
            <Box className="w-3 h-3" /> Edges
          </button>
          <button
            type="button"
            onClick={() => setMode('solid')}
            className={`px-2 py-1 text-[10px] rounded ${
              mode === 'solid' ? 'bg-electric text-white' : 'text-slate-300 hover:bg-panel'
            }`}
          >
            Solid
          </button>
          <button
            type="button"
            onClick={() => setMode('wireframe')}
            className={`px-2 py-1 text-[10px] rounded ${
              mode === 'wireframe' ? 'bg-electric text-white' : 'text-slate-300 hover:bg-panel'
            }`}
          >
            Wire
          </button>
          <div className="w-px h-4 bg-border mx-0.5" />
          <button
            type="button"
            onClick={() => setShowAxes((s) => !s)}
            className={`px-1.5 py-1 text-[10px] rounded flex items-center gap-1 ${
              showAxes ? 'text-blue-300 bg-panel' : 'text-slate-400 hover:bg-panel'
            }`}
            title="Toggle Coordinate Axes"
          >
            <Layers className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={() => {
              setMeasureActive((m) => !m);
              setMeasurePts([]);
            }}
            className={`px-1.5 py-1 text-[10px] rounded flex items-center gap-1 ${
              measureActive ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40' : 'text-slate-300 hover:bg-panel'
            }`}
            title="Click 2 points on model to measure distance"
          >
            <Ruler className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={() => setPreset('iso')}
            className="p-1 text-slate-300 hover:text-white hover:bg-panel rounded"
            title="Reset Camera"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
        </div>
      </div>

      {/* Live Selection Context Bar */}
      {!measureActive && selection.kind && (
        <div className="absolute bottom-11 left-3 z-10 bg-navy/95 backdrop-blur border border-electric/50 rounded-md px-3 py-2 text-[11px] flex flex-wrap items-center gap-2.5 shadow-lg">
          {selection.kind === 'face' && selection.face && (
            <>
              <span className="font-mono text-sky-300 font-semibold">
                Face #{selection.face.id} · {selection.face.kind.toUpperCase()}
              </span>
              <span className="text-slate-300 font-mono">
                Area {selection.face.area.toLocaleString()} mm²
                {selection.face.diameter ? ` · Ø${selection.face.diameter} mm` : ''}
              </span>
              {selection.face.kind === 'plane' && onQuickSketchOnFace && (
                <button
                  type="button"
                  onClick={() => onQuickSketchOnFace(selection.face!)}
                  className="px-2 py-0.5 rounded bg-electric hover:bg-electric-hover text-white font-semibold flex items-center gap-1"
                >
                  <PenTool className="w-3 h-3" /> Sketch
                </button>
              )}
              {selection.face.kind === 'plane' && onQuickHoleOnFace && (
                <button
                  type="button"
                  onClick={() => onQuickHoleOnFace(selection.face!)}
                  className="px-2 py-0.5 rounded bg-panel hover:bg-border text-slate-100 font-medium flex items-center gap-1"
                >
                  <Scissors className="w-3 h-3" /> Hole
                </button>
              )}
            </>
          )}
          {selection.kind === 'edge' && selection.edges && (
            <>
              <span className="font-mono text-amber-300 font-semibold">
                {selection.edges.length === 1
                  ? `Edge #${selection.edges[0].id} · ${selection.edges[0].kind.toUpperCase()}`
                  : `${selection.edges.length} Edges selected`}
              </span>
              {selection.edges.length === 1 && (
                <span className="text-slate-300 font-mono">
                  L={selection.edges[0].length} mm
                  {selection.edges[0].radius ? ` · R=${selection.edges[0].radius} mm` : ''}
                </span>
              )}
              {onQuickFilletEdges && (
                <button
                  type="button"
                  onClick={() => onQuickFilletEdges(selection.edges!.map((e) => e.id))}
                  className="px-2 py-0.5 rounded bg-electric hover:bg-electric-hover text-white font-semibold flex items-center gap-1"
                >
                  <Sparkles className="w-3 h-3" /> Fillet
                </button>
              )}
              {onQuickChamferEdges && (
                <button
                  type="button"
                  onClick={() => onQuickChamferEdges(selection.edges!.map((e) => e.id))}
                  className="px-2 py-0.5 rounded bg-panel hover:bg-border text-slate-100 font-medium flex items-center gap-1"
                >
                  Chamfer
                </button>
              )}
            </>
          )}
          {selection.kind === 'vertex' && selection.vertex && (
            <span className="font-mono text-emerald-300">
              Vertex #{selection.vertex.id} · ({selection.vertex.pos.join(', ')}) mm
            </span>
          )}
          <button
            type="button"
            onClick={() => onSelectionChange?.({ kind: null })}
            className="text-slate-400 hover:text-white ml-1"
          >
            ✕
          </button>
        </div>
      )}

      {/* Measurement Overlay */}
      {measureActive && (
        <div className="absolute bottom-3 left-3 z-10 bg-navy/95 border border-amber-500/40 rounded-md px-3 py-1.5 text-xs text-amber-200 font-mono">
          {measurePts.length === 0 && 'Click point 1 on the 3D solid'}
          {measurePts.length === 1 && 'Click point 2 to measure distance'}
          {distanceMm !== null && `Distance: ${distanceMm.toFixed(2)} mm (click again to re-measure)`}
        </div>
      )}

      {/* B-Rep Stats Overlay */}
      {cad && (
        <div className="absolute bottom-2.5 right-2.5 z-10 bg-navy/90 backdrop-blur border border-border rounded-md px-2.5 py-1 text-[10px] font-mono text-slate-300 tabular-nums">
          {cad.properties.bounding_box.size_x.toFixed(1)} × {cad.properties.bounding_box.size_y.toFixed(1)} ×{' '}
          {cad.properties.bounding_box.size_z.toFixed(1)} mm &nbsp;|&nbsp;{' '}
          {cad.properties.volume_mm3.toLocaleString()} mm³ &nbsp;|&nbsp;{' '}
          {cad.properties.face_count}F / {cad.properties.edge_count}E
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
          <ambientLight intensity={0.62} />
          <directionalLight position={[180, 260, 140]} intensity={1.15} />
          <directionalLight position={[-150, 90, -140]} intensity={0.48} />
          <directionalLight position={[0, -160, 0]} intensity={0.25} />

          <CadSolidMesh
            cad={cad}
            mode={mode}
            measureActive={measureActive}
            selectionMode={selectionMode}
            selection={selection}
            onPickPoint={handlePick}
            onSelectFace={handleSelectFace}
            onSelectEdge={handleSelectEdge}
            onSelectVertex={handleSelectVertex}
          />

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
