import React from 'react';
import type { ConversionStatus } from '../types';

const STATUS_STYLES: Record<ConversionStatus, { label: string; cls: string }> = {
  uploaded: { label: 'Uploaded', cls: 'bg-slate-800 text-slate-300 border-slate-700' },
  analyzing: { label: 'Analyzing', cls: 'bg-electric/15 text-blue-300 border-electric/40' },
  awaiting_verification: { label: 'Verify Dims', cls: 'bg-amber-500/15 text-amber-300 border-amber-500/40' },
  reconstructing: { label: 'Reconstructing', cls: 'bg-electric/15 text-blue-300 border-electric/40' },
  completed: { label: 'Solid Ready', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40' },
  failed: { label: 'Failed', cls: 'bg-red-500/15 text-red-300 border-red-500/40' },
};

export const StatusBadge: React.FC<{ status: ConversionStatus }> = ({ status }) => {
  const s = STATUS_STYLES[status] ?? STATUS_STYLES.uploaded;
  return (
    <span className={`inline-flex items-center px-2 py-0.5 text-[11px] font-medium rounded border ${s.cls}`}>
      {s.label}
    </span>
  );
};
