import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { api, getStoredToken, TOKEN_STORAGE_KEY } from '../api/client';
import type { UserProfile } from '../types';

export type ModalTab = 'login' | 'signup' | 'credits';

interface AuthContextValue {
  user: UserProfile | null;
  credits: number | null;
  loading: boolean;
  modalOpen: boolean;
  modalTab: ModalTab;
  modalReason: string | null;
  openAuthModal: (tab?: ModalTab, reason?: string | null) => void;
  closeModal: () => void;
  login: (email: string, password: string) => Promise<void>;
  signup: (email: string, password: string, fullName: string) => Promise<void>;
  logout: () => void;
  refreshMe: () => Promise<void>;
  addCredits: (pack: 'starter_10' | 'pro_50') => Promise<void>;
  setCreditsLocal: (credits: number) => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<UserProfile | null>(null);
  const [loading, setLoading] = useState(true);
  const [modalOpen, setModalOpen] = useState(false);
  const [modalTab, setModalTab] = useState<ModalTab>('signup');
  const [modalReason, setModalReason] = useState<string | null>(null);

  const refreshMe = useCallback(async () => {
    const tok = getStoredToken();
    if (!tok) {
      setUser(null);
      setLoading(false);
      return;
    }
    try {
      const me = await api.getMe();
      setUser(me);
    } catch {
      try {
        localStorage.removeItem(TOKEN_STORAGE_KEY);
      } catch {
        /* ignore */
      }
      setUser(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshMe();
  }, [refreshMe]);

  const openAuthModal = useCallback((tab: ModalTab = 'login', reason: string | null = null) => {
    setModalTab(tab);
    setModalReason(reason);
    setModalOpen(true);
  }, []);

  const closeModal = useCallback(() => {
    setModalOpen(false);
    setModalReason(null);
  }, []);

  const login = useCallback(async (email: string, password: string) => {
    const res = await api.login({ email, password });
    localStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    setUser(res.user);
    setModalOpen(false);
    setModalReason(null);
  }, []);

  const signup = useCallback(async (email: string, password: string, fullName: string) => {
    const res = await api.signup({ email, password, full_name: fullName });
    localStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    setUser(res.user);
    setModalOpen(false);
    setModalReason(null);
  }, []);

  const logout = useCallback(() => {
    try {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
    } catch {
      /* ignore */
    }
    setUser(null);
  }, []);

  const addCredits = useCallback(async (pack: 'starter_10' | 'pro_50') => {
    const updated = await api.addCredits(pack);
    setUser(updated);
  }, []);

  const setCreditsLocal = useCallback((credits: number) => {
    setUser((prev) => (prev ? { ...prev, credits } : prev));
  }, []);

  return (
    <AuthContext.Provider
      value={{
        user,
        credits: user ? user.credits : null,
        loading,
        modalOpen,
        modalTab,
        modalReason,
        openAuthModal,
        closeModal,
        login,
        signup,
        logout,
        refreshMe,
        addCredits,
        setCreditsLocal,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
