import React from 'react';
import { RefreshCw } from 'lucide-react';
import type { ParametricModelSpec, PartType } from '../types';

const PART_TYPES: Array<{ value: PartType; label: string }> = [
  { value: 'multiview_feature_graph', label: 'Multi-View Feature Graph (Revolve/Extrude/Cut)' },
  { value: 'custom_script', label: 'AI Parametric CAD Script (build123d)' },
  { value: 'revolved_housing', label: 'Revolved Flanged Housing (Sec A-A)' },
  { value: 'revolved_vessel', label: 'Revolved Drum / Vessel / Separator' },
  { value: 'flanged_boss_bracket', label: 'Flanged Boss Bracket' },
  { value: 'slotted_rib_bracket', label: 'Slotted Rib Bracket' },
  { value: 'custom_profile', label: 'Custom Drawing Silhouette (Traced)' },
  { value: 'plate_with_holes', label: 'Mounting Plate' },
  { value: 'block', label: 'Solid Block' },
  { value: 'cylinder_flange', label: 'Cylinder / Flange' },
  { value: 'l_bracket', label: 'L-Bracket' },
  { value: 'revolved_shaft', label: 'Revolved Stepped Shaft' },
  { value: 'enclosure_shell', label: 'Enclosure Shell' },
  { value: 'stepped_block', label: 'Stepped Block' },
];

interface Props {
  spec: ParametricModelSpec;
  onChange: (spec: ParametricModelSpec) => void;
  onRegenerate: () => void;
  busy?: boolean;
  submitLabel?: string;
}

const NumField: React.FC<{
  label: string;
  value: number;
  unit?: string;
  min?: number;
  step?: number;
  onChange: (v: number) => void;
}> = ({ label, value, unit = 'mm', min = 0, step = 1, onChange }) => (
  <label className="block">
    <span className="text-[11px] text-slate-400 block mb-1">{label}</span>
    <div className="relative">
      <input
        type="number"
        min={min}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value) || 0)}
        className="w-full bg-obsidian border border-border rounded px-2.5 py-1.5 pr-9 text-xs font-mono tabular-nums text-white focus:outline-none focus:border-electric"
      />
      <span className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[10px] text-slate-500">
        {unit}
      </span>
    </div>
  </label>
);

export const ParameterPanel: React.FC<Props> = ({
  spec,
  onChange,
  onRegenerate,
  busy = false,
  submitLabel = 'Regenerate 3D Solid',
}) => {
  const set = <K extends keyof ParametricModelSpec>(key: K, val: ParametricModelSpec[K]) => {
    onChange({ ...spec, [key]: val });
  };

  return (
    <div className="space-y-4">
      <div className="space-y-2.5">
        <label className="block">
          <span className="text-[11px] text-slate-400 block mb-1">Part Name</span>
          <input
            type="text"
            value={spec.part_name}
            onChange={(e) => set('part_name', e.target.value)}
            className="w-full bg-obsidian border border-border rounded px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-electric"
          />
        </label>

        <label className="block">
          <span className="text-[11px] text-slate-400 block mb-1">CAD Part Template / Feature Type</span>
          <select
            value={spec.part_type}
            onChange={(e) => set('part_type', e.target.value as PartType)}
            className="w-full bg-obsidian border border-border rounded px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-electric"
          >
            {PART_TYPES.map((pt) => (
              <option key={pt.value} value={pt.value}>
                {pt.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      {/* Primary Dimensions */}
      <div className="pt-2 border-t border-border">
        <div className="text-[10px] uppercase tracking-wider text-slate-400 mb-2">Primary Dimensions</div>
        {spec.part_type === 'custom_script' ? (
          <div className="space-y-3">
            {spec.script_params && Object.keys(spec.script_params).length > 0 ? (
              <div className="grid grid-cols-2 gap-2.5">
                {Object.entries(spec.script_params).map(([k, v]) => (
                  <NumField
                    key={k}
                    label={k.replace(/_/g, ' ')}
                    value={Number(v)}
                    min={0.1}
                    step={0.5}
                    onChange={(nv) =>
                      set('script_params', { ...(spec.script_params || {}), [k]: nv })
                    }
                  />
                ))}
              </div>
            ) : (
              <div className="text-[11px] text-slate-400 bg-obsidian border border-border rounded p-2">
                Edit dimensions directly in the parametric build123d script below.
              </div>
            )}
            <details className="rounded border border-border bg-obsidian">
              <summary className="px-2.5 py-2 text-[11px] font-medium text-blue-200 cursor-pointer select-none">
                View / Edit Parametric CAD Code (build123d)
              </summary>
              <textarea
                value={spec.cad_script || ''}
                onChange={(e) => set('cad_script', e.target.value)}
                rows={12}
                spellCheck={false}
                className="w-full bg-obsidian border-t border-border px-2.5 py-2 text-[10px] font-mono text-slate-200 focus:outline-none"
              />
            </details>
          </div>
        ) : spec.part_type === 'revolved_vessel' ? (
          <div className="grid grid-cols-2 gap-2.5">
            <NumField label="Total Length" value={spec.length} min={40} onChange={(v) => set('length', v)} />
            <NumField label="Shell Length" value={spec.body_length ?? 540} min={20} onChange={(v) => set('body_length', v)} />
            <NumField label="Flange OD" value={spec.bore_front_d ?? 274} min={20} onChange={(v) => set('bore_front_d', v)} />
            <NumField label="Shell OD" value={spec.outer_diameter} min={20} onChange={(v) => set('outer_diameter', v)} />
            <NumField label="Shell ID" value={spec.bore_rear_d ?? 230} min={10} onChange={(v) => set('bore_rear_d', v)} />
            <NumField label="Cone Length" value={spec.step_length} min={10} onChange={(v) => set('step_length', v)} />
            <NumField label="Nozzle OD" value={spec.boss_diameter} min={10} onChange={(v) => set('boss_diameter', v)} />
            <NumField label="Wall Thickness" value={spec.wall_thickness} min={1} step={0.5} onChange={(v) => set('wall_thickness', v)} />
          </div>
        ) : spec.part_type === 'revolved_housing' ? (
          <div className="grid grid-cols-2 gap-2.5">
            <NumField label="Overall Width (Feet)" value={spec.length} min={20} onChange={(v) => set('length', v)} />
            <NumField label="Overall Height" value={spec.overall_height ?? 214.5} min={20} onChange={(v) => set('overall_height', v)} />
            <NumField label="Body Length (ref)" value={spec.body_length ?? 111} min={10} onChange={(v) => set('body_length', v)} />
            <NumField label="Foot Length (ref)" value={spec.foot_length ?? 162} min={20} onChange={(v) => set('foot_length', v)} />
            <NumField label="Flange OD (ref)" value={spec.outer_diameter} min={20} onChange={(v) => set('outer_diameter', v)} />
            <NumField label="Front Opening Ø" value={spec.bore_front_d ?? 150} min={10} onChange={(v) => set('bore_front_d', v)} />
            <NumField label="Mid Bore Ø" value={spec.bore_mid_d ?? 106} min={10} onChange={(v) => set('bore_mid_d', v)} />
            <NumField label="Rear Bore Ø (H7)" value={spec.bore_rear_d ?? 98} min={10} onChange={(v) => set('bore_rear_d', v)} />
            <NumField label="Rear Wall Length" value={spec.rear_wall_len ?? 20} min={4} onChange={(v) => set('rear_wall_len', v)} />
            <NumField label="Main Cavity Depth" value={spec.cavity_len ?? 94} min={10} onChange={(v) => set('cavity_len', v)} />
          </div>
        ) : spec.part_type === 'custom_profile' ? (
          <div className="grid grid-cols-2 gap-2.5">
            <NumField label="Profile Width (X)" value={spec.length} min={2} onChange={(v) => set('length', v)} />
            <NumField label="Extrusion Depth (Y)" value={spec.height} min={1} onChange={(v) => set('height', v)} />
            <div className="col-span-2 text-[11px] text-slate-400 bg-obsidian border border-border rounded p-2">
              Tracing {spec.profile_polygon?.length ?? 0} outer silhouette vertices &amp; {spec.profile_holes?.length ?? 0} inner cavities directly from your drawing.
            </div>
          </div>
        ) : spec.part_type === 'flanged_boss_bracket' ? (
          <div className="grid grid-cols-2 gap-2.5">
            <NumField label="Base Width (X)" value={spec.length} min={10} onChange={(v) => set('length', v)} />
            <NumField label="Base Depth (Y)" value={spec.width} min={8} onChange={(v) => set('width', v)} />
            <NumField label="Base Thickness" value={spec.height} min={2} onChange={(v) => set('height', v)} />
            <NumField label="Boss Center H" value={spec.boss_offset_y ?? 60} min={15} onChange={(v) => set('boss_offset_y', v)} />
            <NumField label="Boss Outer Ø" value={spec.outer_diameter} min={6} onChange={(v) => set('outer_diameter', v)} />
            <NumField label="Boss Hole Ø" value={spec.inner_diameter} min={2} onChange={(v) => set('inner_diameter', v)} />
            <NumField label="Boss Thickness" value={spec.boss_depth ?? 13} min={3} onChange={(v) => set('boss_depth', v)} />
            <NumField label="Rib Thickness" value={spec.rib_depth ?? 10} min={2} onChange={(v) => set('rib_depth', v)} />
            <NumField label="Base Hole Spacing" value={spec.hole_pattern_pcd} min={10} onChange={(v) => set('hole_pattern_pcd', v)} />
            <NumField label="Base Hole Ø" value={spec.hole_pattern_diameter} min={2} onChange={(v) => set('hole_pattern_diameter', v)} />
          </div>
        ) : spec.part_type === 'slotted_rib_bracket' ? (
          <div className="grid grid-cols-2 gap-2.5">
            <NumField label="Slot Center-to-Center" value={spec.slot_length ?? 108} min={10} onChange={(v) => set('slot_length', v)} />
            <NumField label="Base Depth (Total)" value={spec.height} min={2} onChange={(v) => set('height', v)} />
            <NumField label="Base Outer R" value={spec.base_outer_radius ?? 34} min={5} onChange={(v) => set('base_outer_radius', v)} />
            <NumField label="Slot Inner R" value={spec.slot_inner_radius ?? 15} min={2} onChange={(v) => set('slot_inner_radius', v)} />
            <NumField label="Boss Height (Y)" value={spec.boss_offset_y ?? 76} min={10} onChange={(v) => set('boss_offset_y', v)} />
            <NumField label="Boss Outer R" value={spec.boss_outer_radius ?? 25} min={5} onChange={(v) => set('boss_outer_radius', v)} />
            <NumField label="Boss Hole Ø" value={spec.boss_hole_diameter ?? 18} min={1} onChange={(v) => set('boss_hole_diameter', v)} />
            <NumField label="Boss Depth" value={spec.boss_depth ?? 34} min={2} onChange={(v) => set('boss_depth', v)} />
            <NumField label="Rib Depth" value={spec.rib_depth ?? 22} min={1} onChange={(v) => set('rib_depth', v)} />
            <NumField label="Inner Fillet R" value={spec.fillet_radius || 15} min={0} onChange={(v) => set('fillet_radius', v)} />
          </div>
        ) : spec.part_type === 'cylinder_flange' ? (
          <div className="grid grid-cols-2 gap-2.5">
            <NumField label="Outer Diameter" value={spec.outer_diameter} min={1} onChange={(v) => set('outer_diameter', v)} />
            <NumField label="Inner Bore Ø" value={spec.inner_diameter} min={0} onChange={(v) => set('inner_diameter', v)} />
            <NumField label="Flange Thickness" value={spec.height} min={1} onChange={(v) => set('height', v)} />
            <NumField label="Boss Diameter" value={spec.boss_diameter} min={0} onChange={(v) => set('boss_diameter', v)} />
            <NumField label="Boss Height" value={spec.boss_height} min={0} onChange={(v) => set('boss_height', v)} />
          </div>
        ) : spec.part_type === 'revolved_shaft' ? (
          <div className="grid grid-cols-2 gap-2.5">
            <NumField label="Total Length" value={spec.length} min={2} onChange={(v) => set('length', v)} />
            <NumField label="Major Diameter" value={spec.outer_diameter} min={2} onChange={(v) => set('outer_diameter', v)} />
            <NumField label="Step Diameter" value={spec.boss_diameter} min={1} onChange={(v) => set('boss_diameter', v)} />
            <NumField label="Shoulder Length" value={spec.step_length} min={2} onChange={(v) => set('step_length', v)} />
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-2.5">
            <NumField label="Length (X)" value={spec.length} min={1} onChange={(v) => set('length', v)} />
            <NumField label="Width (Y)" value={spec.width} min={1} onChange={(v) => set('width', v)} />
            <NumField label="Height / Thk (Z)" value={spec.height} min={1} onChange={(v) => set('height', v)} />
            {(spec.part_type === 'l_bracket' || spec.part_type === 'enclosure_shell') && (
              <NumField label="Wall Thickness" value={spec.wall_thickness} min={0.5} step={0.5} onChange={(v) => set('wall_thickness', v)} />
            )}
            {spec.part_type === 'stepped_block' && (
              <>
                <NumField label="Step Length" value={spec.step_length} min={1} onChange={(v) => set('step_length', v)} />
                <NumField label="Step Height" value={spec.step_height} min={1} onChange={(v) => set('step_height', v)} />
              </>
            )}
          </div>
        )}
      </div>

      {/* Edge treatments */}
      <div className="pt-2 border-t border-border">
        <div className="text-[10px] uppercase tracking-wider text-slate-400 mb-2">Edge Treatments</div>
        <div className="grid grid-cols-2 gap-2.5">
          <NumField label="Fillet Radius" value={spec.fillet_radius} min={0} step={0.5} onChange={(v) => set('fillet_radius', v)} />
          <NumField label="Chamfer Size" value={spec.chamfer_size} min={0} step={0.5} onChange={(v) => set('chamfer_size', v)} />
        </div>
      </div>

      {/* Hole Pattern */}
      <div className="pt-2 border-t border-border space-y-2.5">
        <div className="text-[10px] uppercase tracking-wider text-slate-400">Hole Pattern</div>
        <select
          value={spec.hole_pattern_type}
          onChange={(e) => set('hole_pattern_type', e.target.value as ParametricModelSpec['hole_pattern_type'])}
          className="w-full bg-obsidian border border-border rounded px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-electric"
        >
          <option value="none">None</option>
          <option value="corners">4 Corners</option>
          <option value="linear">Linear Array</option>
          <option value="circular">Circular Bolt Circle (PCD)</option>
        </select>

        {spec.hole_pattern_type !== 'none' && (
          <div className="grid grid-cols-2 gap-2.5">
            <NumField label="Hole Ø" value={spec.hole_pattern_diameter} min={0.5} step={0.5} onChange={(v) => set('hole_pattern_diameter', v)} />
            {spec.hole_pattern_type !== 'corners' && (
              <NumField label="Count" value={spec.hole_pattern_count} unit="pcs" min={1} step={1} onChange={(v) => set('hole_pattern_count', Math.round(v))} />
            )}
            {spec.hole_pattern_type === 'circular' ? (
              <NumField label="Bolt Circle PCD" value={spec.hole_pattern_pcd} min={2} onChange={(v) => set('hole_pattern_pcd', v)} />
            ) : (
              <NumField label="Edge Margin" value={spec.hole_margin} min={1} onChange={(v) => set('hole_margin', v)} />
            )}
          </div>
        )}
      </div>

      {/* Mirror */}
      <div className="pt-2 border-t border-border flex items-center gap-4 text-xs text-slate-300">
        <label className="flex items-center gap-1.5 cursor-pointer">
          <input
            type="checkbox"
            checked={spec.mirror_x}
            onChange={(e) => set('mirror_x', e.target.checked)}
            className="rounded border-border bg-obsidian text-electric"
          />
          Mirror YZ
        </label>
        <label className="flex items-center gap-1.5 cursor-pointer">
          <input
            type="checkbox"
            checked={spec.mirror_y}
            onChange={(e) => set('mirror_y', e.target.checked)}
            className="rounded border-border bg-obsidian text-electric"
          />
          Mirror XZ
        </label>
      </div>

      <button
        type="button"
        disabled={busy}
        onClick={onRegenerate}
        className="w-full py-2.5 px-4 rounded-md bg-electric hover:bg-electric-hover disabled:opacity-60 text-white text-xs font-semibold flex items-center justify-center gap-2 transition-colors"
      >
        <RefreshCw className={`w-3.5 h-3.5 ${busy ? 'animate-spin' : ''}`} />
        {busy ? 'Generating B-Rep Solid...' : submitLabel}
      </button>
    </div>
  );
};
