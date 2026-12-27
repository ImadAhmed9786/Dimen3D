import React, { useEffect, useState } from 'react';
import { Coins, KeyRound, LogOut, Sparkles, X } from 'lucide-react';
import { useAuth, type ModalTab } from '../context/AuthContext';

export const AuthCreditModal: React.FC = () => {
  const {
    user,
    modalOpen,
    modalTab,
    modalReason,
    closeModal,
    login,
    signup,
    logout,
    addCredits,
  } = useAuth();

  const [tab, setTab] = useState<ModalTab>(modalTab);
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [fullName, setFullName] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    setTab(modalTab);
    setError(null);
    setNotice(null);
  }, [modalTab, modalOpen]);

  if (!modalOpen) return null;

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      if (tab === 'login') {
        await login(email, password);
      } else {
        await signup(email, password, fullName);
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleTopup = async (pack: 'starter_10' | 'pro_50') => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await addCredits(pack);
      setNotice(
        pack === 'starter_10'
          ? 'Added 10 export credits (beta sandbox ledger).'
          : 'Added 50 export credits & activated Beta Pro tier.',
      );
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
      <div className="w-full max-w-md rounded-lg border border-border bg-surface shadow-2xl overflow-hidden">
        <div className="px-5 py-3.5 bg-navy border-b border-border flex items-center justify-between">
          <div className="flex items-center gap-2">
            {tab === 'credits' ? (
              <Coins className="w-4 h-4 text-amber-400" />
            ) : (
              <KeyRound className="w-4 h-4 text-electric" />
            )}
            <h2 className="text-sm font-semibold text-white">
              {tab === 'credits'
                ? 'Export Credits & Upgrade'
                : tab === 'signup'
                ? 'Create Free Account'
                : 'Sign In to DIMEN3D'}
            </h2>
          </div>
          <button
            type="button"
            onClick={closeModal}
            className="text-slate-400 hover:text-white transition-colors"
            aria-label="Close modal"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Mode Tabs */}
        <div className="grid grid-cols-3 border-b border-border bg-obsidian/50 text-xs font-medium">
          {!user ? (
            <>
              <button
                type="button"
                onClick={() => { setTab('signup'); setError(null); }}
                className={`py-2.5 border-b-2 ${tab === 'signup' ? 'border-electric text-white' : 'border-transparent text-slate-400'}`}
              >
                Sign Up (3 Free)
              </button>
              <button
                type="button"
                onClick={() => { setTab('login'); setError(null); }}
                className={`py-2.5 border-b-2 ${tab === 'login' ? 'border-electric text-white' : 'border-transparent text-slate-400'}`}
              >
                Sign In
              </button>
              <button
                type="button"
                onClick={() => { setTab('credits'); setError(null); }}
                className={`py-2.5 border-b-2 ${tab === 'credits' ? 'border-amber-400 text-amber-200' : 'border-transparent text-slate-400'}`}
              >
                Pricing
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                onClick={() => { setTab('credits'); setError(null); }}
                className="col-span-2 py-2.5 border-b-2 border-amber-400 text-amber-200"
              >
                Credits ({user.credits} remaining)
              </button>
              <button
                type="button"
                onClick={() => { logout(); closeModal(); }}
                className="py-2.5 text-slate-400 hover:text-red-300 flex items-center justify-center gap-1"
              >
                <LogOut className="w-3.5 h-3.5" /> Sign Out
              </button>
            </>
          )}
        </div>

        <div className="p-5 space-y-4">
          {modalReason && (
            <div className="p-2.5 rounded border border-amber-500/40 bg-amber-500/10 text-xs text-amber-200">
              {modalReason}
            </div>
          )}
          {error && (
            <div className="p-2.5 rounded border border-red-500/40 bg-red-500/10 text-xs text-red-200">
              {error}
            </div>
          )}
          {notice && (
            <div className="p-2.5 rounded border border-emerald-500/40 bg-emerald-500/10 text-xs text-emerald-200">
              {notice}
            </div>
          )}

          {tab === 'credits' ? (
            <div className="space-y-3">
              {user && (
                <div className="p-3 rounded bg-obsidian border border-border flex items-center justify-between text-xs">
                  <div>
                    <div className="text-white font-medium">{user.email}</div>
                    <div className="text-[11px] text-slate-400 uppercase tracking-wide mt-0.5">
                      Tier: {user.tier} · Used: {user.lifetime_used}
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-lg font-bold font-mono text-amber-300">{user.credits}</div>
                    <div className="text-[10px] text-slate-400">credits left</div>
                  </div>
                </div>
              )}

              <div className="text-[11px] text-slate-400">
                Uploading, AI analysis, and interactive 3D inspection are always <span className="text-white font-medium">free</span>. Clean CAD exports (<code className="text-slate-200">.STEP / .IGES / .STL / .DXF</code>) deduct <span className="text-white font-medium">1 credit</span> per validated file.
              </div>

              <div className="grid grid-cols-1 gap-2.5">
                <div className="p-3 rounded border border-border bg-obsidian flex items-center justify-between">
                  <div>
                    <div className="text-xs font-semibold text-white">Starter Pack · 10 Credits</div>
                    <div className="text-[11px] text-slate-400">Pay-as-you-go · $19 beta target</div>
                  </div>
                  <button
                    type="button"
                    disabled={!user || busy}
                    onClick={() => handleTopup('starter_10')}
                    className="px-3 py-1.5 rounded bg-panel hover:bg-border border border-border text-xs font-semibold text-white disabled:opacity-40"
                  >
                    {user ? '+10 Credits' : 'Sign in first'}
                  </button>
                </div>

                <div className="p-3 rounded border border-electric/50 bg-electric/10 flex items-center justify-between">
                  <div>
                    <div className="text-xs font-semibold text-white flex items-center gap-1.5">
                      <Sparkles className="w-3.5 h-3.5 text-electric" />
                      Pro Beta · 50 Credits
                    </div>
                    <div className="text-[11px] text-blue-200/80">Priority queue · $59/mo beta target</div>
                  </div>
                  <button
                    type="button"
                    disabled={!user || busy}
                    onClick={() => handleTopup('pro_50')}
                    className="px-3 py-1.5 rounded bg-electric hover:bg-electric-hover text-xs font-semibold text-white disabled:opacity-40"
                  >
                    {user ? '+50 Credits' : 'Sign in first'}
                  </button>
                </div>
              </div>

              <p className="text-[10px] text-slate-500">
                Commercial Beta Sandbox: top-ups update the local SQLite credit ledger directly (no live card charged).
              </p>
            </div>
          ) : (
            <form onSubmit={handleAuthSubmit} className="space-y-3">
              {tab === 'signup' && (
                <label className="block">
                  <span className="text-[11px] text-slate-400 block mb-1">Full Name</span>
                  <input
                    type="text"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Alex Engineer"
                    className="w-full bg-obsidian border border-border rounded px-3 py-2 text-xs text-white focus:outline-none focus:border-electric"
                  />
                </label>
              )}
              <label className="block">
                <span className="text-[11px] text-slate-400 block mb-1">Work Email</span>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="engineer@company.com"
                  className="w-full bg-obsidian border border-border rounded px-3 py-2 text-xs text-white focus:outline-none focus:border-electric"
                />
              </label>
              <label className="block">
                <span className="text-[11px] text-slate-400 block mb-1">Password</span>
                <input
                  type="password"
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="At least 6 characters"
                  className="w-full bg-obsidian border border-border rounded px-3 py-2 text-xs text-white focus:outline-none focus:border-electric"
                />
              </label>
              <button
                type="submit"
                disabled={busy}
                className="w-full py-2 rounded bg-electric hover:bg-electric-hover text-xs font-semibold text-white disabled:opacity-50"
              >
                {busy
                  ? 'Please wait...'
                  : tab === 'signup'
                  ? 'Create Account & Claim 3 Free Exports'
                  : 'Sign In'}
              </button>
            </form>
          )}
        </div>
      </div>
    </div>
  );
};
