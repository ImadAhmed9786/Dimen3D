import React, { useEffect, useState } from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  Upload,
  FolderKanban,
  Box,
  History,
  Settings,
  Cpu,
  Coins,
  UserCheck,
} from 'lucide-react';
import { api } from '../api/client';
import type { SystemCapabilities } from '../types';
import { useAuth } from '../context/AuthContext';

const NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/convert', label: 'New Conversion', icon: Upload },
  { to: '/projects', label: 'Projects', icon: FolderKanban },
  { to: '/workspace', label: 'CAD Workspace', icon: Box },
  { to: '/history', label: 'Conversion History', icon: History },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { user, openAuthModal } = useAuth();
  const [caps, setCaps] = useState<SystemCapabilities | null>(null);

  useEffect(() => {
    api.getCapabilities().then(setCaps).catch(() => {});
  }, []);

  const overall = caps?.summary?.overall_status;
  const dotColor =
    overall === 'healthy'
      ? 'bg-emerald-400'
      : overall === 'degraded'
      ? 'bg-amber-400'
      : overall === 'unhealthy'
      ? 'bg-red-400'
      : 'bg-slate-500';
  const statusTitle = caps?.summary
    ? `OCR: ${caps.summary.ocr ? 'Active' : 'Offline'} · DWG: ${caps.summary.dwg_conversion ? 'Active' : 'Needs LibreDWG/ODA'} · B-Rep: ${caps.summary.brep_export ? 'Active' : 'Offline'}`
    : 'Checking backend engines...';

  return (
    <div className="h-screen w-screen flex bg-obsidian text-slate-100 overflow-hidden">
      {/* Sidebar */}
      <aside className="w-60 shrink-0 bg-navy border-r border-border flex flex-col">
        <div className="px-5 py-5 border-b border-border">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded bg-electric/15 border border-electric/50 flex items-center justify-center">
              <Box className="w-4 h-4 text-electric" />
            </div>
            <div>
              <div className="text-[15px] font-semibold tracking-wider text-white">DIMEN3D</div>
              <div className="text-[10px] text-slate-400 tracking-wide">CAD RECONSTRUCTION</div>
            </div>
          </div>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2.5 rounded-md text-sm font-medium transition-colors border ${
                  isActive
                    ? 'bg-electric/12 text-white border-electric/40'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-surface border-transparent'
                }`
              }
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="px-4 py-3 border-t border-border bg-obsidian/40 space-y-2.5">
          {/* Account & Export Credits Pill */}
          <button
            type="button"
            onClick={() => openAuthModal(user ? 'credits' : 'signup')}
            className="w-full px-2.5 py-2 rounded border border-border bg-surface hover:border-electric/60 transition-colors flex items-center justify-between gap-2 text-left"
          >
            <div className="flex items-center gap-2 min-w-0">
              {user ? (
                <UserCheck className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
              ) : (
                <Coins className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              )}
              <div className="min-w-0">
                <div className="text-[11px] font-medium text-white truncate">
                  {user ? user.email : 'Sign in / Free Beta'}
                </div>
                <div className="text-[10px] text-slate-400">
                  {user ? `${user.credits} export credit${user.credits === 1 ? '' : 's'}` : '3 free CAD exports'}
                </div>
              </div>
            </div>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-obsidian border border-border text-amber-300 shrink-0">
              {user ? user.credits : '3'}
            </span>
          </button>

          {/* Subtle Engine Health Indicator */}
          <div className="flex items-center justify-between gap-2 text-[10px] text-slate-400" title={statusTitle}>
            <div className="flex items-center gap-1.5">
              <Cpu className="w-3 h-3 text-electric" />
              <span>OpenCASCADE · {caps?.summary?.ocr ? 'OCR' : 'No OCR'} · {caps?.summary?.dwg_conversion ? 'DWG' : 'DXF'}</span>
            </div>
            <span className={`w-2 h-2 rounded-full ${dotColor}`} />
          </div>
          <div className="text-[10px] text-slate-500 italic">
            "From Dimensions to Dimensions in 3D."
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 flex flex-col overflow-hidden">
        <div className="flex-1 overflow-y-auto">{children}</div>
      </main>
    </div>
  );
};
