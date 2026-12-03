import { Navigate, Route, Routes } from "react-router-dom";
import { Shell } from "@/components/Shell";
import { RunsIndex } from "@/routes/RunsIndex";
import { RunDetail } from "@/routes/RunDetail";
import { ReportGallery } from "@/routes/ReportGallery";
import { ScopePage } from "@/scope/ScopePage";

export function App() {
  return (
    <Shell>
      <Routes>
        <Route path="/" element={<Navigate to="/runs" replace />} />
        <Route path="/runs" element={<RunsIndex />} />
        <Route path="/runs/:runId" element={<RunDetail />} />
        <Route path="/runs/:runId/reports/:artifactId" element={<ReportGallery />} />
        <Route path="/scope" element={<ScopePage />} />
        <Route path="*" element={<div className="p-8 text-sm text-ink-400">Nothing lives at this address.</div>} />
      </Routes>
    </Shell>
  );
}
