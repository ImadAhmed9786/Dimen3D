import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  Upload,
  FolderKanban,
  Box,
  History,
  Settings,
  Cpu,
} from 'lucide-react';

const NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/convert', label: 'New Conversion', icon: Upload },
  { to: '/projects', label: 'Projects', icon: FolderKanban },
  { to: '/workspace', label: 'CAD Workspace', icon: Box },
  { to: '/history', label: 'Conversion History', icon: History },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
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

        <div className="px-4 py-3.5 border-t border-border bg-obsidian/40">
          <div className="flex items-center gap-2 text-[11px] text-slate-400">
            <Cpu className="w-3.5 h-3.5 text-electric" />
            <span>OpenCASCADE B-Rep Kernel</span>
          </div>
          <div className="mt-1 text-[10px] text-slate-500 italic">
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
