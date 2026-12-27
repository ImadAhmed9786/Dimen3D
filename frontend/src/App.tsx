import React from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { AuthProvider } from './context/AuthContext';
import { AuthCreditModal } from './components/AuthCreditModal';
import { Dashboard } from './pages/Dashboard';
import { NewConversion } from './pages/NewConversion';
import { Projects } from './pages/Projects';
import { CadWorkspace } from './pages/CadWorkspace';
import { History } from './pages/History';
import { Settings } from './pages/Settings';

export const App: React.FC = () => {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Layout>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/convert" element={<NewConversion />} />
            <Route path="/projects" element={<Projects />} />
            <Route path="/workspace" element={<CadWorkspace />} />
            <Route path="/workspace/:id" element={<CadWorkspace />} />
            <Route path="/history" element={<History />} />
            <Route path="/settings" element={<Settings />} />
          </Routes>
        </Layout>
        <AuthCreditModal />
      </BrowserRouter>
    </AuthProvider>
  );
};

export default App;
