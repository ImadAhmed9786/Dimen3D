import React from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { Dashboard } from './pages/Dashboard';
import { NewConversion } from './pages/NewConversion';
import { Projects } from './pages/Projects';
import { CadWorkspace } from './pages/CadWorkspace';
import { History } from './pages/History';
import { Settings } from './pages/Settings';

export const App: React.FC = () => {
  return (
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
    </BrowserRouter>
  );
};

export default App;
