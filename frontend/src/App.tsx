import type { ReactNode } from "react";
import { useEffect, useMemo, useState } from "react";

type StatusTone = "idle" | "info" | "success" | "error";

type Status = {
  tone: StatusTone;
  text: string;
};

type Sex = "" | "female" | "male";
type AnalysisStage = "idle" | "uploading" | "fetching" | "complete" | "error";

type NumberPair = {
  mean_mm: number;
  max_mm: number;
};

type MeniscusRegions = {
  anterior: NumberPair;
  middle: NumberPair;
  posterior: NumberPair;
};

type ImplantRanking = {
  label: string;
  size_ml_mm: number;
  fit_score_pct: number;
};

type SummaryResponse = {
  summary: string;
  available?: boolean;
  status?: string;
  detail?: string;
};

type MriResult = {
  femur: { ML_mm: number; AP_mm: number };
  tibia: { ML_mm: number; AP_mm: number };
  meniscus: {
    medial: MeniscusRegions;
    lateral: MeniscusRegions;
  };
  oa: {
    probability: number;
    label?: string;
    validation_status?: string;
    overall_mean_meniscus_thickness_mm?: number;
  };
  interpretation: {
    headline: string;
    oa_score_explanation: {
      age_years: number;
      thickness_mm: number;
      dominant_factor: string;
      explanation: string;
      citation?: string;
      reasoning?: string;
    };
    meniscus_findings: Array<{
      classification: string;
      detail: string;
      citation?: string;
      reasoning?: string;
    }>;
    compartment_comparison: GroundedNote;
    bone_geometry_notes: GroundedNote[];
    scope_note: string;
    sex_note?: GroundedNote | null;
  };
  nexora_medial_meniscus?: NexoraResult;
  segmentation?: {
    source?: string;
    live_status?: string;
    note?: string;
  };
};

// Every metric the backend surfaces carries where it's grounded (`citation`)
// and, where a method choice was made over an obvious alternative, why
// (`reasoning`) -- see backend/knee_ai/interpretation.py.
type GroundedNote = {
  text: string;
  citation?: string | null;
  reasoning?: string | null;
  in_range?: boolean;
};

// The separately-trained SKM-TEA medial-meniscus model (see
// backend/knee_ai/nexora_meniscus.py). Additive to the nnU-Net result, not a
// replacement -- dice/iou are always null for a live scan because there is no
// ground truth to compute them against.
type NexoraResult = {
  status: string;
  model: string;
  dice: number | null;
  iou: number | null;
  meniscus_area?: number;
  meniscus_volume?: number;
  mean_thickness_mm?: number;
  max_thickness_mm?: number;
  confidence?: number;
  message?: string;
  timing_sec?: {
    preprocessing_time: number;
    inference_time: number;
    postprocessing_time: number;
    total_time: number;
  };
};

type CtResult = {
  femur: { ML_mm: number; AP_mm: number };
  tibia?: { ML_mm: number; AP_mm: number };
  tibia_note?: string;
  implant: {
    femoral: ImplantRanking[];
    tibial?: ImplantRanking[];
  };
  tibia_source?: "ct" | "mri_linked" | "femur_ratio" | null;
  interpretation: {
    headline: string;
    femoral_sizing_explanation: GroundedNote;
    tibial_sizing_explanation?: GroundedNote | null;
    bone_geometry_notes: GroundedNote[];
    scope_note: string;
    sex_note?: GroundedNote | null;
  };
  implant_fit_overlay?: {
    label: string;
    size_ml_mm: number;
    fit_score_pct: number;
    overlay_note: string;
  };
};

type MriCase = {
  id: string;
  result: MriResult;
  apiBase: string;
};

type CtCase = {
  id: string;
  result: CtResult;
  apiBase: string;
};

const defaultApiBase =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) || window.location.origin;

function AppShell() {
  const [path, setPath] = useState(window.location.pathname);

  useEffect(() => {
    const onPopState = () => setPath(window.location.pathname);
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  function navigate(nextPath: string) {
    window.history.pushState({}, "", nextPath);
    setPath(nextPath);
  }

  return path === "/app" ? (
    <Workspace onNavigate={navigate} />
  ) : (
    <LandingPage onNavigate={navigate} />
  );
}

export function App() {
  return <AppShell />;
}

function LandingPage({ onNavigate }: { onNavigate: (path: string) => void }) {
  return (
    <div className="page landing-page">
      <TopNav onNavigate={onNavigate} />
      <main className="landing-main">
        <section className="hero-section">
          <div className="hero-copy reveal-up">
            <p className="eyebrow">Orthopedic imaging AI</p>
            <h1>Evidence-ready knee analysis.</h1>
            <p className="hero-lede">
              Turn MRI and CT studies into inspectable measurements, overlays, sizing signals, and reviewer-ready evidence.
            </p>
            <div className="hero-actions">
              <button className="button button-primary" onClick={() => onNavigate("/app")}>
                Open workspace <Icon name="arrow" />
              </button>
              <a className="button button-secondary" href="#scope">
                Review scope
              </a>
            </div>
          </div>
          <figure className="hero-visual reveal-scale">
            <img src="/assets/clinical-workstation-production.png" alt="Clinical workstation reviewing knee MRI and CT studies with segmentation overlays" />
          </figure>
        </section>

        <section className="section-block" id="capabilities">
          <div className="section-heading">
            <h2>Built for orthopedic imaging review.</h2>
            <p>
              OrthoMetrX brings MRI and CT analysis into one clear workspace for measurement review, overlay inspection, and evidence-backed reporting.
            </p>
          </div>
          <div className="capability-grid">
            <CapabilityCard
              id="mri"
              icon={<Icon name="activity" />}
              title="MRI analysis track"
              text="Upload knee MRI NIfTI studies, inspect meniscus regions, compare compartments, and review OA heuristic output."
            />
            <CapabilityCard
              id="ct"
              icon={<Icon name="pulse" />}
              title="CT sizing track"
              text="Submit CT NIfTI or DICOM zip studies, then review femur, tibia, and implant fit rankings."
            />
            <CapabilityCard
              id="dicom"
              icon={<Icon name="scan" />}
              title="DICOM ingestion"
              text="Upload zipped CT series when available and keep conversion aligned with the CT review workflow."
            />
            <CapabilityCard
              icon={<Icon name="images" />}
              title="Image-first inspection"
              text="Plain slices and overlays stay close to the measurements, so reviewers can challenge the output visually."
            />
            <CapabilityCard
              icon={<Icon name="shield" />}
              title="Honest clinical scope"
              text="Clinical context, review notes, and evidence boundaries are carried into the result surface."
            />
          </div>
        </section>

        <section className="evidence-section" aria-label="Evidence outputs">
          <div className="evidence-copy">
            <h2>Doctors see the evidence, not a black box.</h2>
            <p>
              Measurements, images, interpretation notes, generated summaries, and API payloads are separated so each claim can be checked.
            </p>
          </div>
          <div className="evidence-grid">
            <EvidenceItem title="Segmentation overlays" text="Plain and overlay slice views stay side by side for visual inspection." />
            <EvidenceItem title="Measurement tables" text="Femur, tibia, meniscus, and implant ranking values are shown as structured outputs." />
            <EvidenceItem title="Scope notes" text="Safety and limitation copy follows each case instead of living only on the landing page." />
            <EvidenceItem id="audit" title="Audit trail" text="Technical users can inspect summaries, overlays, and the complete API response used to render the report." />
          </div>
        </section>

        <section className="workflow-section" id="workflow">
          <div className="section-heading">
            <h2>One clinical review workflow.</h2>
          </div>
          <div className="workflow-steps">
            <ProcessStep kicker="Upload" title="Import MRI or CT studies" text="Bring knee imaging data into a focused workspace built for orthopedic measurement and review." />
            <ProcessStep kicker="Analyze" title="Generate structured findings" text="OrthoMetrX organizes measurements, overlays, implant sizing signals, and interpretation notes by case." />
            <ProcessStep kicker="Inspect" title="Review before reporting" text="Doctors can compare slices, verify overlays, read summaries, and inspect source evidence before using results." />
          </div>
        </section>

        <section className="scope-section" id="scope" aria-label="Clinical review scope">
          <div className="scope-copy">
            <h2>Built for confident review.</h2>
            <p>
              OrthoMetrX connects image analysis, measurements, and report-ready evidence in a single workspace for orthopedic imaging teams.
            </p>
          </div>
          <div className="audience-grid">
            <AudienceCard title="For orthopedic doctors" text="Review knee measurements, meniscus findings, OA indicators, and sizing support with image evidence nearby." />
            <AudienceCard title="For radiology teams" text="Inspect segmentation overlays and source slices alongside structured findings before case discussion." />
            <AudienceCard title="For clinical operations" text="Keep analysis outputs, summaries, and case evidence organized for faster review and collaboration." />
          </div>
        </section>

      </main>
    </div>
  );
}

function TopNav({ onNavigate }: { onNavigate: (path: string) => void }) {
  return (
    <header className="top-nav">
      <button className="brand-button" onClick={() => onNavigate("/")} aria-label="Go to OrthoMetrX home">
        <span className="brand-mark">
          <img src="/assets/logo.jpeg" alt="" />
        </span>
        <span>OrthoMetrX</span>
      </button>
      <nav aria-label="Primary">
        <a href="#capabilities">Capabilities</a>
        <a href="#workflow">Workflow</a>
        <a href="#scope">Clinical scope</a>
        <button className="button button-small" onClick={() => onNavigate("/app")}>
          Open workspace
        </button>
      </nav>
    </header>
  );
}

function CapabilityCard({ id, icon, title, text }: { id?: string; icon: ReactNode; title: string; text: string }) {
  return (
    <article className="capability-card" id={id}>
      <div className="icon-tile">{icon}</div>
      <h3>{title}</h3>
      <p>{text}</p>
    </article>
  );
}

function ProcessStep({ kicker, title, text }: { kicker: string; title: string; text: string }) {
  return (
    <article className="process-step">
      <span>{kicker}</span>
      <h3>{title}</h3>
      <p>{text}</p>
    </article>
  );
}

function EvidenceItem({ id, title, text }: { id?: string; title: string; text: string }) {
  return (
    <article className="evidence-item" id={id}>
      <h3>{title}</h3>
      <p>{text}</p>
    </article>
  );
}

function AudienceCard({ title, text }: { title: string; text: string }) {
  return (
    <article className="audience-card">
      <h3>{title}</h3>
      <p>{text}</p>
    </article>
  );
}

function Workspace({ onNavigate }: { onNavigate: (path: string) => void }) {
  const [activeTrack, setActiveTrack] = useState<"mri" | "ct">("mri");

  return (
    <div className="page workspace-page">
      <header className="workspace-header">
        <button className="brand-button" onClick={() => onNavigate("/")} aria-label="Go to OrthoMetrX home">
          <span className="brand-mark">
            <img src="/assets/logo.jpeg" alt="" />
          </span>
          <span>OrthoMetrX</span>
        </button>
        <div className="workspace-title">
          <span>Analysis workspace</span>
          <strong>Clinical review support</strong>
        </div>
      </header>

      <main className="workspace-shell">
        <section className="workspace-intro">
          <div>
            <p className="eyebrow">Knee imaging review</p>
            <h1>Upload, analyze, and inspect measurements.</h1>
          </div>
          <p>
            This workspace preserves the current API behavior and improves presentation, states, and review clarity.
          </p>
        </section>

        <div className="track-tabs" role="tablist" aria-label="Analysis tracks">
          <button
            className={activeTrack === "mri" ? "active" : ""}
            role="tab"
            aria-selected={activeTrack === "mri"}
            onClick={() => setActiveTrack("mri")}
          >
            <Icon name="activity" /> MRI meniscus and OA
          </button>
          <button
            className={activeTrack === "ct" ? "active" : ""}
            role="tab"
            aria-selected={activeTrack === "ct"}
            onClick={() => setActiveTrack("ct")}
          >
            <Icon name="scan" /> CT implant sizing
          </button>
        </div>

        {activeTrack === "mri" ? <MriWorkflow /> : <CtWorkflow />}
      </main>
    </div>
  );
}

function MriWorkflow() {
  const [apiBase] = useState(defaultApiBase);
  const [file, setFile] = useState<File | null>(null);
  const [age, setAge] = useState("60");
  const [sex, setSex] = useState<Sex>("");
  const [status, setStatus] = useState<Status>({ tone: "idle", text: "" });
  const [stage, setStage] = useState<AnalysisStage>("idle");
  const [busy, setBusy] = useState(false);
  const [currentCase, setCurrentCase] = useState<MriCase | null>(null);
  const [summary, setSummary] = useState("");
  const [summaryStatus, setSummaryStatus] = useState<Status>({ tone: "idle", text: "" });
  const [summaryBusy, setSummaryBusy] = useState(false);
  const [uploadKey, setUploadKey] = useState(0);

  function resetCase() {
    setCurrentCase(null);
    setSummary("");
    setSummaryStatus({ tone: "idle", text: "" });
    setStatus({ tone: "idle", text: "" });
    setStage("idle");
    setFile(null);
    setUploadKey((value) => value + 1);
  }

  async function analyze() {
    if (!file) {
      setStatus({ tone: "error", text: "Pick a .nii.gz MRI file first." });
      setStage("error");
      return;
    }

    setBusy(true);
    setCurrentCase(null);
    setSummary("");
    setStage("uploading");
    setStatus({ tone: "info", text: "Uploading MRI study and starting analysis. New scans may take a while." });

    try {
      const base = normalizeApiBase(apiBase);
      const form = new FormData();
      form.append("file", file);
      form.append("age_years", age);
      if (sex) form.append("patient_sex", sex);

      const analyzeResp = await fetch(`${base}/analyze`, { method: "POST", body: form });
      if (!analyzeResp.ok) throw new Error(await readApiError(analyzeResp, "/analyze"));
      const { id } = (await analyzeResp.json()) as { id: string };

      setStage("fetching");
      setStatus({ tone: "info", text: `Case ${id} received. Fetching results.` });
      const resultResp = await fetch(`${base}/results/${id}`);
      if (!resultResp.ok) throw new Error(await readApiError(resultResp, "/results"));
      const result = (await resultResp.json()) as MriResult;

      setCurrentCase({ id, result, apiBase: base });
      setStage("complete");
      setStatus({ tone: "success", text: "Analysis complete." });
    } catch (error) {
      setStage("error");
      setStatus({ tone: "error", text: `Error: ${messageFromError(error)}` });
    } finally {
      setBusy(false);
    }
  }

  async function generateSummary() {
    if (!currentCase) return;
    setSummaryBusy(true);
    setSummary("");
    setSummaryStatus({ tone: "info", text: "Generating summary." });
    try {
      const resp = await fetch(`${currentCase.apiBase}/summary/${currentCase.id}`, { method: "POST" });
      if (!resp.ok) throw new Error(await readApiError(resp, "/summary"));
      const body = (await resp.json()) as SummaryResponse;
      setSummary(body.summary || "");
      setSummaryStatus(body.available === false ? { tone: "info", text: body.detail || "Summary unavailable; computed measurements remain available." } : { tone: "success", text: "" });
    } catch (error) {
      setSummaryStatus({ tone: "error", text: `Error: ${messageFromError(error)}` });
    } finally {
      setSummaryBusy(false);
    }
  }

  return (
    <div className="workflow-grid">
      <section className="panel upload-panel">
        <PanelHeader icon={<Icon name="upload" />} title="MRI upload" text="Soft tissue analysis for meniscus and OA heuristic review." />
        <CaseSummaryCard
          modality="MRI"
          fileName={file?.name}
          caseId={currentCase?.id}
          details={[`Age ${age || "not set"}`, sex ? capitalize(sex) : "Sex unspecified"]}
        />
        <Field label="MRI file (.nii.gz)" htmlFor="mri-file">
          <input key={uploadKey} id="mri-file" type="file" accept=".nii.gz,.gz" onChange={(event) => setFile(event.target.files?.[0] || null)} />
        </Field>
        <Field label="Patient age (years)" htmlFor="mri-age">
          <input id="mri-age" type="number" min="0" max="120" value={age} onChange={(event) => setAge(event.target.value)} />
        </Field>
        <Field label="Patient sex" htmlFor="mri-sex">
          <select id="mri-sex" value={sex} onChange={(event) => setSex(event.target.value as Sex)}>
            <option value="">Unspecified</option>
            <option value="female">Female</option>
            <option value="male">Male</option>
          </select>
        </Field>
        <button className="button button-primary button-wide" disabled={busy} onClick={analyze}>
          {busy ? "Analysis running" : "Upload and analyze"}
        </button>
        <AnalysisProgress stage={stage} />
        <StatusMessage status={status} />
      </section>

      <section className="result-column" aria-live="polite">
        {currentCase ? (
          <MriResults
            currentCase={currentCase}
            summary={summary}
            summaryStatus={summaryStatus}
            summaryBusy={summaryBusy}
            onSummary={generateSummary}
            onReset={resetCase}
          />
        ) : (
          <EmptyResult title="MRI results appear here" text="Upload a knee MRI study to review scores, findings, measurements, slice views, and raw JSON." />
        )}
      </section>
    </div>
  );
}

function CtWorkflow() {
  const [apiBase] = useState(defaultApiBase);
  const [file, setFile] = useState<File | null>(null);
  const [sex, setSex] = useState<Sex>("");
  const [status, setStatus] = useState<Status>({ tone: "idle", text: "" });
  const [stage, setStage] = useState<AnalysisStage>("idle");
  const [busy, setBusy] = useState(false);
  const [currentCase, setCurrentCase] = useState<CtCase | null>(null);
  const [summary, setSummary] = useState("");
  const [summaryStatus, setSummaryStatus] = useState<Status>({ tone: "idle", text: "" });
  const [summaryBusy, setSummaryBusy] = useState(false);
  const [uploadKey, setUploadKey] = useState(0);

  function resetCase() {
    setCurrentCase(null);
    setSummary("");
    setSummaryStatus({ tone: "idle", text: "" });
    setStatus({ tone: "idle", text: "" });
    setStage("idle");
    setFile(null);
    setUploadKey((value) => value + 1);
  }

  async function analyze() {
    if (!file) {
      setStatus({ tone: "error", text: "Pick a .nii.gz CT file or DICOM .zip first." });
      setStage("error");
      return;
    }

    setBusy(true);
    setCurrentCase(null);
    setSummary("");
    setStage("uploading");
    setStatus({ tone: "info", text: "Uploading CT study and starting segmentation. CT processing may take a minute." });

    try {
      const base = normalizeApiBase(apiBase);
      const form = new FormData();
      form.append("file", file);
      if (sex) form.append("patient_sex", sex);

      const analyzeResp = await fetch(`${base}/analyze_ct`, { method: "POST", body: form });
      if (!analyzeResp.ok) throw new Error(await readApiError(analyzeResp, "/analyze_ct"));
      const { id } = (await analyzeResp.json()) as { id: string };

      setStage("fetching");
      setStatus({ tone: "info", text: `Case ${id} received. Fetching results.` });
      const resultResp = await fetch(`${base}/results_ct/${id}`);
      if (!resultResp.ok) throw new Error(await readApiError(resultResp, "/results_ct"));
      const result = (await resultResp.json()) as CtResult;

      setCurrentCase({ id, result, apiBase: base });
      setStage("complete");
      setStatus({ tone: "success", text: "Analysis complete." });
    } catch (error) {
      setStage("error");
      setStatus({ tone: "error", text: `Error: ${messageFromError(error)}` });
    } finally {
      setBusy(false);
    }
  }

  async function generateSummary() {
    if (!currentCase) return;
    setSummaryBusy(true);
    setSummary("");
    setSummaryStatus({ tone: "info", text: "Generating summary." });
    try {
      const resp = await fetch(`${currentCase.apiBase}/summary_ct/${currentCase.id}`, { method: "POST" });
      if (!resp.ok) throw new Error(await readApiError(resp, "/summary_ct"));
      const body = (await resp.json()) as SummaryResponse;
      setSummary(body.summary || "");
      setSummaryStatus(body.available === false ? { tone: "info", text: body.detail || "Summary unavailable; computed measurements remain available." } : { tone: "success", text: "" });
    } catch (error) {
      setSummaryStatus({ tone: "error", text: `Error: ${messageFromError(error)}` });
    } finally {
      setSummaryBusy(false);
    }
  }

  return (
    <div className="workflow-grid">
      <section className="panel upload-panel">
        <PanelHeader icon={<Icon name="upload" />} title="CT upload" text="Bone geometry and implant sizing analysis." />
        <CaseSummaryCard
          modality="CT"
          fileName={file?.name}
          caseId={currentCase?.id}
          details={[sex ? capitalize(sex) : "Sex unspecified", "NIfTI or DICOM zip"]}
        />
        <Field label="CT file (.nii.gz, .nii, .gz, or DICOM .zip)" htmlFor="ct-file">
          <input key={uploadKey} id="ct-file" type="file" accept=".nii.gz,.gz,.nii,.zip" onChange={(event) => setFile(event.target.files?.[0] || null)} />
        </Field>
        <p className="field-note">
          Real scanner CT exports are often DICOM folders. Zip the folder and upload the `.zip` for server-side conversion.
        </p>
        <Field label="Patient sex" htmlFor="ct-sex">
          <select id="ct-sex" value={sex} onChange={(event) => setSex(event.target.value as Sex)}>
            <option value="">Unspecified</option>
            <option value="female">Female</option>
            <option value="male">Male</option>
          </select>
        </Field>
        <button className="button button-primary button-wide" disabled={busy} onClick={analyze}>
          {busy ? "Analysis running" : "Upload and analyze"}
        </button>
        <AnalysisProgress stage={stage} />
        <StatusMessage status={status} />
      </section>

      <section className="result-column" aria-live="polite">
        {currentCase ? (
          <CtResults
            currentCase={currentCase}
            summary={summary}
            summaryStatus={summaryStatus}
            summaryBusy={summaryBusy}
            onSummary={generateSummary}
            onReset={resetCase}
          />
        ) : (
          <EmptyResult title="CT results appear here" text="Upload a CT study to review implant rankings, bone geometry, slice views, and raw JSON." />
        )}
      </section>
    </div>
  );
}

function MriResults({
  currentCase,
  summary,
  summaryStatus,
  summaryBusy,
  onSummary,
  onReset
}: {
  currentCase: MriCase;
  summary: string;
  summaryStatus: Status;
  summaryBusy: boolean;
  onSummary: () => void;
  onReset: () => void;
}) {
  const { result, id, apiBase } = currentCase;
  const interp = result.interpretation;
  const oaExp = interp.oa_score_explanation;
  const rawJson = useMemo(() => JSON.stringify(result, null, 2), [result]);
  const [exportBusy, setExportBusy] = useState(false);
  const [exportStatus, setExportStatus] = useState<Status>({ tone: "idle", text: "" });

  const mriImages = [
    { src: `${apiBase}/image/${id}?view=central`, alt: "Plain MRI central slice", caption: "Plain slice, central" },
    { src: `${apiBase}/segmentation/${id}?view=central`, alt: "MRI central segmentation overlay", caption: "Segmentation overlay, central" },
    { src: `${apiBase}/segmentation/${id}?view=medial`, alt: "MRI medial segmentation overlay", caption: "Segmentation overlay, medial" },
    { src: `${apiBase}/segmentation/${id}?view=lateral`, alt: "MRI lateral segmentation overlay", caption: "Segmentation overlay, lateral" }
  ];

  async function handleExport() {
    setExportBusy(true);
    setExportStatus({ tone: "info", text: "Building report..." });
    try {
      await exportMriReport(result, id, mriImages);
      setExportStatus({ tone: "success", text: "Report downloaded." });
    } catch (error) {
      setExportStatus({ tone: "error", text: messageFromError(error) });
    } finally {
      setExportBusy(false);
    }
  }

  return (
    <div className="result-stack">
      <DoctorActionBar caseId={id} summary={summary} onReset={onReset} />
      <section className="panel analysis-panel">
        <ClinicalResultHeader
          title="MRI analysis"
          caseId={id}
          headline={interp.headline}
          metricLabel="Unvalidated OA heuristic"
          metricValue={`${Math.round(result.oa.probability * 100)}%`}
          onExport={handleExport}
          exportBusy={exportBusy}
        />
        <StatusMessage status={exportStatus} />
        <div className="compare-grid">
          <CompareStat label="Patient age" value={`${oaExp.age_years.toFixed(0)} yrs`} active={oaExp.dominant_factor === "age"} />
          <CompareStat label="Mean meniscus thickness" value={`${oaExp.thickness_mm.toFixed(1)} mm`} active={oaExp.dominant_factor === "thickness"} />
        </div>
        <p className="muted-copy">
          {oaExp.explanation}
          <Grounding citation={oaExp.citation} reasoning={oaExp.reasoning} />
        </p>
        {result.segmentation?.note ? <p className="muted-copy">{result.segmentation.note}</p> : null}
        <SafetyNotice />
      </section>

      <section className="panel">
        <h2>Meniscus findings</h2>
        <FindingList findings={interp.meniscus_findings} />
        <Divider />
        <h2>Compartment comparison</h2>
        <GroundedParagraph note={interp.compartment_comparison} />
      </section>

      <NexoraPanel nexora={result.nexora_medial_meniscus} />

      <ImageViewer
        title="Slice views"
        text="Three sagittal views are shown so central bone alignment and medial or lateral meniscus tissue can be inspected separately."
        images={mriImages}
      />

      <SummaryPanel summary={summary} status={summaryStatus} busy={summaryBusy} onSummary={onSummary} />

      <details className="panel detail-panel">
        <summary>Detailed measurements and raw JSON</summary>
        <div className="measurement-grid">
          <MeasurementPanel title="Femur" pairs={[["Mediolateral ML", fmtMm(result.femur.ML_mm)], ["Anteroposterior AP", fmtMm(result.femur.AP_mm)]]} />
          <MeasurementPanel title="Tibia" pairs={[["Mediolateral ML", fmtMm(result.tibia.ML_mm)], ["Anteroposterior AP", fmtMm(result.tibia.AP_mm)]]} />
        </div>
        <MeniscusTable meniscus={result.meniscus} />
        <RawJson value={rawJson} />
      </details>

      <ScopePanel notes={interp.bone_geometry_notes} scope={interp.scope_note} sexNote={interp.sex_note} />
    </div>
  );
}

function CtResults({
  currentCase,
  summary,
  summaryStatus,
  summaryBusy,
  onSummary,
  onReset
}: {
  currentCase: CtCase;
  summary: string;
  summaryStatus: Status;
  summaryBusy: boolean;
  onSummary: () => void;
  onReset: () => void;
}) {
  const { result, id, apiBase } = currentCase;
  const interp = result.interpretation;
  const rawJson = useMemo(() => JSON.stringify(result, null, 2), [result]);
  const [exportBusy, setExportBusy] = useState(false);
  const [exportStatus, setExportStatus] = useState<Status>({ tone: "idle", text: "" });

  const ctImages = [
    { src: `${apiBase}/image_ct/${id}`, alt: "Plain CT slice", caption: "Plain slice, bone window" },
    { src: `${apiBase}/segmentation_ct/${id}`, alt: "CT segmentation overlay", caption: "Segmentation overlay" },
    ...(result.implant_fit_overlay
      ? [{ src: `${apiBase}/implant_overlay_ct/${id}`, alt: "Synthetic implant fit overlay", caption: "Synthetic fit overlay" }]
      : [])
  ];

  async function handleExport() {
    setExportBusy(true);
    setExportStatus({ tone: "info", text: "Building report..." });
    try {
      await exportCtReport(result, id, ctImages);
      setExportStatus({ tone: "success", text: "Report downloaded." });
    } catch (error) {
      setExportStatus({ tone: "error", text: messageFromError(error) });
    } finally {
      setExportBusy(false);
    }
  }

  return (
    <div className="result-stack">
      <DoctorActionBar caseId={id} summary={summary} onReset={onReset} />
      <section className="panel analysis-panel">
        <ClinicalResultHeader
          title="CT analysis"
          caseId={id}
          headline={interp.headline}
          metricLabel="Best femoral match"
          metricValue={result.implant.femoral[0]?.label ? `Size ${result.implant.femoral[0].label}` : "Pending"}
          onExport={handleExport}
          exportBusy={exportBusy}
        />
        <StatusMessage status={exportStatus} />
        <p className="validation-note">
          Reference implant sizing table for review support. Confirm manufacturer data before operative planning.
        </p>
        <h2>Femoral implant sizing</h2>
        <ImplantList ranking={result.implant.femoral} />
        <GroundedParagraph note={interp.femoral_sizing_explanation} />
        <SafetyNotice />
      </section>

      <section className="panel">
        <div className="section-header-row">
          <h2>Tibial implant sizing</h2>
          {result.implant.tibial ? <SourceBadge source={result.tibia_source} /> : null}
        </div>
        {result.implant.tibial ? (
          <>
            {/* A tibial size derived from anything other than this CT's own licensed
                appendicular_bones tibia segmentation is NOT a CT measurement -- flagged
                before the numbers, not after, so the ranking below is never read as
                CT-grade. See backend/knee_ai/ct_pipeline.py's three tibial sizing tiers. */}
            {result.tibia_source === "mri_linked" ? (
              <p className="validation-note">
                Estimated from a linked MRI case, not from this CT. MRI cortical bone edges are less
                precise than CT bone-window imaging, so treat this as lower confidence than the
                femoral sizing above.
              </p>
            ) : null}
            {result.tibia_source === "femur_ratio" ? (
              <p className="validation-note">
                No CT tibia and no linked MRI for this case. Estimated from this scan's own femoral
                width using a 1:1 proxy, not a validated clinical ratio -- the least confident of the
                three tibial sizing paths this project supports. Treat the size below as a rough
                starting point only.
              </p>
            ) : null}
            <ImplantList ranking={result.implant.tibial} />
            <GroundedParagraph note={interp.tibial_sizing_explanation} />
          </>
        ) : (
          <p className="muted-copy">
            {result.tibia_note ||
              "Requires the appendicular bones license described in the project README."}
          </p>
        )}
      </section>

      <ImageViewer
        title="Slice views"
        text="Plain CT and segmentation overlay views are kept together for quick comparison."
        images={ctImages}
      />
      {result.implant_fit_overlay ? (
        <section className="panel">
          <h2>Implant overlay legend</h2>
          <p className="muted-copy">{result.implant_fit_overlay.overlay_note}</p>
        </section>
      ) : null}

      <SummaryPanel summary={summary} status={summaryStatus} busy={summaryBusy} onSummary={onSummary} />

      <details className="panel detail-panel">
        <summary>Detailed measurements and raw JSON</summary>
        <div className="measurement-grid">
          <MeasurementPanel title="Femur CT" pairs={[["Mediolateral ML", fmtMm(result.femur.ML_mm)], ["Anteroposterior AP", fmtMm(result.femur.AP_mm)]]} />
          {result.tibia ? (
            <MeasurementPanel title="Tibia CT" pairs={[["Mediolateral ML", fmtMm(result.tibia.ML_mm)], ["Anteroposterior AP", fmtMm(result.tibia.AP_mm)]]} />
          ) : (
            <section className="measurement-panel">
              <h3>Tibia CT</h3>
              <p className="muted-copy">{result.tibia_note || "Tibia not available for this case."}</p>
            </section>
          )}
        </div>
        <RawJson value={rawJson} />
      </details>

      <ScopePanel notes={interp.bone_geometry_notes} scope={interp.scope_note} sexNote={interp.sex_note} />
    </div>
  );
}

function PanelHeader({
  icon,
  title,
  text,
  action
}: {
  icon: ReactNode;
  title: string;
  text: string;
  action?: ReactNode;
}) {
  return (
    <div className="panel-header">
      <div className="icon-tile">{icon}</div>
      <div className="panel-header-body">
        <h2>{title}</h2>
        <p>{text}</p>
      </div>
      {action ? <div className="panel-header-action">{action}</div> : null}
    </div>
  );
}

function CaseSummaryCard({
  modality,
  fileName,
  caseId,
  details
}: {
  modality: string;
  fileName?: string;
  caseId?: string;
  details: string[];
}) {
  return (
    <section className="case-summary-card" aria-label={`${modality} case summary`}>
      <div>
        <span className="case-label">{modality} case</span>
        <strong>{caseId ? `Case ${caseId}` : "No active case"}</strong>
      </div>
      <p>{fileName || "Choose a study file to begin."}</p>
      <div className="case-meta">
        {details.map((detail) => (
          <span key={detail}>{detail}</span>
        ))}
      </div>
    </section>
  );
}

function AnalysisProgress({ stage }: { stage: AnalysisStage }) {
  const steps: Array<[AnalysisStage, string]> = [
    ["uploading", "Upload"],
    ["fetching", "Fetch result"],
    ["complete", "Ready"]
  ];
  const activeIndex = stage === "idle" || stage === "error" ? -1 : steps.findIndex(([step]) => step === stage);

  return (
    <ol className={`analysis-progress ${stage}`} aria-label="Analysis progress">
      {steps.map(([step, label], index) => (
        <li key={step} className={index <= activeIndex ? "done" : ""}>
          <span>{index + 1}</span>
          {label}
        </li>
      ))}
    </ol>
  );
}

function DoctorActionBar({ caseId, summary, onReset }: { caseId: string; summary: string; onReset: () => void }) {
  const [copyStatus, setCopyStatus] = useState("");

  async function copySummary() {
    if (!summary) return;
    await navigator.clipboard.writeText(summary);
    setCopyStatus("Summary copied.");
    window.setTimeout(() => setCopyStatus(""), 2200);
  }

  return (
    <section className="doctor-action-bar" aria-label="Doctor actions">
      <div>
        <span className="case-label">Review actions</span>
        <strong>Case {caseId}</strong>
      </div>
      <div className="doctor-actions">
        <button className="button button-secondary" onClick={() => window.print()}>
          Print
        </button>
        <button className="button button-secondary" disabled={!summary} onClick={copySummary}>
          Copy summary
        </button>
        <button className="button button-secondary" onClick={onReset}>
          Start new case
        </button>
      </div>
      <p className="status-message success" aria-live="polite">{copyStatus}</p>
    </section>
  );
}

function ClinicalResultHeader({
  title,
  caseId,
  headline,
  metricLabel,
  metricValue,
  onExport,
  exportBusy
}: {
  title: string;
  caseId: string;
  headline: string;
  metricLabel: string;
  metricValue: string;
  onExport?: () => void;
  exportBusy?: boolean;
}) {
  return (
    <div className="clinical-result-header">
      <PanelHeader
        icon={<Icon name="chart" />}
        title={title}
        text={`Case ${caseId}`}
        action={
          onExport ? (
            <button className="button button-secondary button-small" onClick={onExport} disabled={exportBusy}>
              <Icon name="download" />
              {exportBusy ? "Exporting..." : "Export"}
            </button>
          ) : undefined
        }
      />
      <p className="clinical-headline">{headline}</p>
      <div className="metric-highlight">
        <span>{metricLabel}</span>
        <strong>{metricValue}</strong>
      </div>
    </div>
  );
}

function SafetyNotice() {
  return (
    <section className="safety-notice" aria-label="Clinical safety note">
      <Icon name="warning" />
      <p>
        Decision-support output only. Final diagnosis, treatment planning, and patient-care decisions require qualified medical review.
      </p>
    </section>
  );
}

function Field({ label, htmlFor, children }: { label: string; htmlFor: string; children: ReactNode }) {
  return (
    <div className="field">
      <label htmlFor={htmlFor}>{label}</label>
      {children}
    </div>
  );
}

function StatusMessage({ status }: { status: Status }) {
  if (!status.text) return <p className="status-message" aria-live="polite" />;
  return (
    <p className={`status-message ${status.tone}`} aria-live="polite">
      {status.text}
    </p>
  );
}

function EmptyResult({ title, text }: { title: string; text: string }) {
  return (
    <section className="empty-result">
      <div className="empty-orbit">
        <Icon name="scan" />
      </div>
      <h2>{title}</h2>
      <p>{text}</p>
    </section>
  );
}

function CompareStat({ label, value, active }: { label: string; value: string; active: boolean }) {
  return (
    <div className={active ? "compare-stat active" : "compare-stat"}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

// Renders the small-print grounding under any metric: where the number/range
// comes from, and why this method over an alternative. Kept lowercase and
// visually secondary so it never competes with the finding itself.
function Grounding({ citation, reasoning }: { citation?: string | null; reasoning?: string | null }) {
  if (!citation && !reasoning) return null;
  return (
    <>
      {citation ? <span className="grounding">grounded in: {citation}</span> : null}
      {reasoning ? <span className="grounding">why: {reasoning}</span> : null}
    </>
  );
}

// A GroundedNote rendered as a paragraph plus its citation/reasoning.
function GroundedParagraph({ note }: { note?: GroundedNote | null }) {
  if (!note) return null;
  return (
    <p className="muted-copy">
      {note.text}
      <Grounding citation={note.citation} reasoning={note.reasoning} />
    </p>
  );
}

// Small at-a-glance label distinguishing the licensed CT measurement from
// the two estimate tiers -- visible even before reading the validation-note
// paragraph, so a licensed vs. estimated value is never ambiguous at a
// glance. See ct_pipeline.py's three tibial sizing tiers.
function SourceBadge({ source }: { source?: "ct" | "mri_linked" | "femur_ratio" | null }) {
  if (!source || source === "ct") {
    return <span className="source-badge source-badge-precise">Licensed measurement</span>;
  }
  const label = source === "mri_linked" ? "Estimated (linked MRI)" : "Estimated (unlicensed model)";
  return <span className="source-badge source-badge-estimate">{label}</span>;
}

function FindingList({ findings }: { findings: MriResult["interpretation"]["meniscus_findings"] }) {
  if (!findings.length) {
    return <p className="muted-copy">All measured regions fall within the typical thickness range.</p>;
  }

  return (
    <ul className="finding-list">
      {findings.map((finding, index) => (
        <li key={`${finding.classification}-${index}`}>
          <span>{finding.classification}</span>
          {finding.detail}
          <Grounding citation={finding.citation} reasoning={finding.reasoning} />
        </li>
      ))}
    </ul>
  );
}

// Independent SKM-TEA-trained medial-meniscus model. Shown as a second
// opinion beside the nnU-Net result, never as a replacement -- it is trained
// on 10 volumes vs. the primary model's 342, so it is not claimed to be more
// accurate. Dice/IoU are deliberately absent for a live scan (no ground truth
// exists to compute them against); the model's real cross-validated numbers
// live in skmtea_meniscus/results/metrics.json.
function NexoraPanel({ nexora }: { nexora?: NexoraResult }) {
  if (!nexora) return null;

  if (nexora.status !== "success") {
    return (
      <section className="panel">
        <h2>NEXORA medial meniscus model</h2>
        <p className="muted-copy">
          Unavailable for this case. {nexora.message || nexora.status}
        </p>
      </section>
    );
  }

  const t = nexora.timing_sec;
  return (
    <section className="panel">
      <h2>NEXORA medial meniscus model</h2>
      <p className="validation-note">
        Independent second opinion from a separately trained model. Trained on far less data than the
        primary segmentation model, so it is reported alongside rather than in place of it.
      </p>
      <div className="measurement-grid">
        <MeasurementPanel
          title="Medial meniscus geometry"
          pairs={[
            ["Mean thickness", fmtMm(nexora.mean_thickness_mm)],
            ["Max thickness", fmtMm(nexora.max_thickness_mm)],
            [
              "Volume",
              typeof nexora.meniscus_volume === "number" ? `${nexora.meniscus_volume.toFixed(0)} mm³` : "-"
            ],
            [
              "Max cross-section",
              typeof nexora.meniscus_area === "number" ? `${nexora.meniscus_area.toFixed(1)} mm²` : "-"
            ]
          ]}
        />
        <MeasurementPanel
          title="Model run"
          pairs={[
            [
              "Confidence (uncalibrated)",
              typeof nexora.confidence === "number" ? `${(nexora.confidence * 100).toFixed(0)}%` : "-"
            ],
            ["Inference time", t ? `${t.total_time.toFixed(1)} s` : "-"],
            ["Dice", "n/a (no ground truth)"],
            ["IoU", "n/a (no ground truth)"]
          ]}
        />
      </div>
      <p className="muted-copy">
        Dice and IoU are not reported for a live scan: there is no ground truth segmentation to
        measure against. Confidence is the model's mean probability across predicted meniscus voxels
        and is uncalibrated, so it is not a probability that the segmentation is correct.
      </p>
    </section>
  );
}

function ImplantList({ ranking }: { ranking: ImplantRanking[] }) {
  // A 0% fit size can never be the relevant match (it's past the ranking's
  // own tolerance band -- see implant.py's FIT_TOLERANCE_MM) and listing
  // all 10 sizes regardless just buries the sizes that matter under noise.
  const relevant = ranking.filter((entry) => entry.fit_score_pct > 0);

  if (relevant.length === 0) {
    return (
      <p className="muted-copy">
        No implant sizes matched -- check scan measurement quality.
      </p>
    );
  }

  return (
    <ol className="implant-list">
      {relevant.map((entry, index) => (
        <li key={`${entry.label}-${entry.size_ml_mm}`} className={index === 0 ? "best" : ""}>
          <span>Size {entry.label}</span>
          <strong>{entry.size_ml_mm.toFixed(0)} mm</strong>
          <em>{entry.fit_score_pct.toFixed(0)}% fit</em>
        </li>
      ))}
    </ol>
  );
}

function ImageViewer({
  title,
  text,
  images
}: {
  title: string;
  text: string;
  images: Array<{ src: string; alt: string; caption: string }>;
}) {
  const [activeIndex, setActiveIndex] = useState(0);
  const [compare, setCompare] = useState(images.length > 1);
  const [zoom, setZoom] = useState(100);
  const [overlayOpacity, setOverlayOpacity] = useState(100);
  const activeImage = images[activeIndex] || images[0];
  const baseImage = images[0];
  const selectedIsOverlay = activeImage.caption.toLowerCase().includes("overlay");

  return (
    <section className="panel viewer-panel">
      <div className="viewer-header">
        <div>
          <h2>{title}</h2>
          <p className="muted-copy">{text}</p>
        </div>
        <div className="viewer-mode" role="group" aria-label="Viewer mode">
          <button className={!compare ? "active" : ""} onClick={() => setCompare(false)}>
            Selected
          </button>
          <button className={compare ? "active" : ""} onClick={() => setCompare(true)} disabled={images.length < 2}>
            Compare
          </button>
        </div>
      </div>

      <div className="viewer-controls">
        <label>
          Zoom
          <input type="range" min="80" max="160" value={zoom} onChange={(event) => setZoom(Number(event.target.value))} />
          <span>{zoom}%</span>
        </label>
        <label>
          Overlay opacity
          <input type="range" min="35" max="100" value={overlayOpacity} onChange={(event) => setOverlayOpacity(Number(event.target.value))} />
          <span>{overlayOpacity}%</span>
        </label>
        <a className="button button-secondary" href={activeImage.src} download>
          Download image
        </a>
      </div>

      <div className={compare ? "viewer-stage compare" : "viewer-stage"}>
        {compare && activeIndex !== 0 ? (
          <ScanFrame image={baseImage} zoom={zoom} opacity={100} label="Reference" />
        ) : null}
        <ScanFrame image={activeImage} zoom={zoom} opacity={selectedIsOverlay ? overlayOpacity : 100} label={compare && activeIndex !== 0 ? "Selected" : undefined} />
      </div>

      <div className="viewer-thumbnails" aria-label="Available image views">
        {images.map((image, index) => (
          <button key={image.src} className={index === activeIndex ? "active" : ""} onClick={() => setActiveIndex(index)}>
            <span>{image.caption}</span>
          </button>
        ))}
      </div>
    </section>
  );
}

function ScanFrame({
  image,
  zoom,
  opacity,
  label
}: {
  image: { src: string; alt: string; caption: string };
  zoom: number;
  opacity: number;
  label?: string;
}) {
  return (
    <figure className="image-frame viewer-frame">
      <div className="scan-canvas">
        {label ? <span className="viewer-badge">{label}</span> : null}
        <img src={image.src} alt={image.alt} style={{ transform: `scale(${zoom / 100})`, opacity: opacity / 100 }} />
      </div>
      <figcaption>{image.caption}</figcaption>
    </figure>
  );
}

function SummaryPanel({
  summary,
  status,
  busy,
  onSummary
}: {
  summary: string;
  status: Status;
  busy: boolean;
  onSummary: () => void;
}) {
  return (
    <section className="panel">
      <h2>AI-assisted report summary</h2>
      <p className="muted-copy">
        Sends the measurements above to an LLM via Featherless for plain-language phrasing. It is not a diagnosis.
      </p>
      <button className="button button-secondary" disabled={busy} onClick={onSummary}>
        {busy ? "Generating" : "Generate summary"}
      </button>
      <StatusMessage status={status} />
      {summary ? <p className="summary-text">{summary}</p> : null}
    </section>
  );
}

function MeasurementPanel({ title, pairs }: { title: string; pairs: Array<[string, string]> }) {
  return (
    <section className="measurement-panel">
      <h3>{title}</h3>
      {pairs.map(([label, value]) => (
        <div className="measurement-row" key={label}>
          <span>{label}</span>
          <strong>{value}</strong>
        </div>
      ))}
    </section>
  );
}

function MeniscusTable({ meniscus }: { meniscus: MriResult["meniscus"] }) {
  const regions: Array<keyof MeniscusRegions> = ["anterior", "middle", "posterior"];
  return (
    <section className="table-panel">
      <h3>Meniscus thickness, mean and max</h3>
      <table>
        <thead>
          <tr>
            <th>Region</th>
            <th>Medial</th>
            <th>Lateral</th>
          </tr>
        </thead>
        <tbody>
          {regions.map((region) => (
            <tr key={region}>
              <td>{capitalize(region)}</td>
              <td>{fmtPair(meniscus.medial[region])}</td>
              <td>{fmtPair(meniscus.lateral[region])}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

function RawJson({ value }: { value: string }) {
  return (
    <details className="raw-json">
      <summary>Raw JSON result</summary>
      <pre>{value}</pre>
    </details>
  );
}

function ScopePanel({
  notes,
  scope,
  sexNote
}: {
  notes: GroundedNote[];
  scope: string;
  sexNote?: GroundedNote | null;
}) {
  return (
    <section className="panel scope-panel">
      <h2>Scope of this analysis</h2>
      <p className="muted-copy">{scope}</p>
      <GroundedParagraph note={sexNote} />
      <Divider />
      <h2>Bone geometry notes</h2>
      <ul className="notes-list">
        {notes.map((note) => (
          <li key={note.text}>
            {note.text}
            <Grounding citation={note.citation} reasoning={note.reasoning} />
          </li>
        ))}
      </ul>
    </section>
  );
}

function Divider() {
  return <div className="divider" aria-hidden="true" />;
}

function normalizeApiBase(value: string) {
  return value.trim().replace(/\/$/, "");
}

async function readApiError(resp: Response, label: string) {
  const body = (await resp.json().catch(() => null)) as { detail?: string } | null;
  return body?.detail || `${label} failed with HTTP ${resp.status}`;
}

function messageFromError(error: unknown) {
  return error instanceof Error ? error.message : "Unexpected failure";
}

function fmtMm(value: unknown) {
  return typeof value === "number" ? `${value.toFixed(1)} mm` : "-";
}

function fmtPair(pair: NumberPair) {
  return `${fmtMm(pair.mean_mm)} / ${fmtMm(pair.max_mm)}`;
}

// --- Report export (fix #3) -------------------------------------------
//
// No PDF library is wired up anywhere in this codebase (package.json has
// only react/react-dom/vite/typescript) -- adding one (jsPDF, html2canvas,
// etc.) for a single button would be a real new dependency, not a small
// fix. Falls back to a self-contained HTML document instead, per the
// task's explicit fallback allowance: images are embedded as base64 data
// URIs (no external asset links), styling is inlined, so the file opens
// and reads correctly on its own. A browser's own "Print to PDF" on the
// downloaded file covers the PDF case without adding a dependency.

function escapeHtml(value: string): string {
  const div = document.createElement("div");
  div.textContent = value;
  return div.innerHTML;
}

async function fetchAsDataUri(url: string): Promise<string> {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Could not fetch ${url} for export (HTTP ${resp.status})`);
  const blob = await resp.blob();
  return await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(reader.error || new Error("Could not read image for export"));
    reader.readAsDataURL(blob);
  });
}

function downloadHtmlFile(filename: string, html: string) {
  const blob = new Blob([html], { type: "text/html" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

// Mirrors GroundedParagraph's rendering, for the raw-HTML report.
function groundedNoteHtml(note?: GroundedNote | null): string {
  if (!note) return "";
  let html = `<p>${escapeHtml(note.text)}`;
  if (note.citation) html += `<span class="grounding">grounded in: ${escapeHtml(note.citation)}</span>`;
  if (note.reasoning) html += `<span class="grounding">why: ${escapeHtml(note.reasoning)}</span>`;
  html += "</p>";
  return html;
}

// Same 0%-fit filter as the on-screen ImplantList (fix #2) -- the export
// must match what's actually shown, not the full unfiltered backend table.
function implantListHtml(ranking: ImplantRanking[]): string {
  const relevant = ranking.filter((entry) => entry.fit_score_pct > 0);
  if (relevant.length === 0) {
    return "<p>No implant sizes matched -- check scan measurement quality.</p>";
  }
  const rows = relevant
    .map(
      (entry, index) =>
        `<li class="${index === 0 ? "best" : ""}"><span>Size ${escapeHtml(entry.label)}</span>` +
        `<strong>${entry.size_ml_mm.toFixed(0)} mm</strong>` +
        `<em>${entry.fit_score_pct.toFixed(0)}% fit</em></li>`
    )
    .join("");
  return `<ol class="implant-list">${rows}</ol>`;
}

function sourceBadgeHtml(source?: "ct" | "mri_linked" | "femur_ratio" | null): string {
  if (!source || source === "ct") {
    return '<span class="source-badge source-badge-precise">Licensed measurement</span>';
  }
  const label = source === "mri_linked" ? "Estimated (linked MRI)" : "Estimated (unlicensed model)";
  return `<span class="source-badge source-badge-estimate">${label}</span>`;
}

// Inlined subset of styles.css's report-relevant classes -- kept separate
// (not the full stylesheet) so the exported file stays small and doesn't
// carry unrelated app-shell/upload-form CSS it will never use.
const REPORT_STYLE = `
  * { box-sizing: border-box; }
  body { font-family: Geist, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; background: #f7f9fa; color: #102027; margin: 0; padding: 2.5rem; line-height: 1.5; }
  .report { max-width: 860px; margin: 0 auto; }
  h1 { font-size: 1.5rem; margin: 0 0 0.25rem; }
  h2 { font-size: 1.05rem; margin: 1.75rem 0 0.6rem; color: #075e68; }
  .meta { color: #5b6b76; font-size: 0.9rem; margin-bottom: 1.5rem; }
  .meta span { display: inline-block; margin-right: 1.25rem; }
  section { border: 1px solid #d6e0e3; border-radius: 12px; padding: 1.1rem 1.3rem; margin-bottom: 1rem; background: #fbfdfd; }
  p { margin: 0.5rem 0; }
  .grounding { display: block; font-size: 0.72rem; color: #5b6b76; text-transform: lowercase; margin-top: 0.15rem; }
  .implant-list { list-style: none; padding: 0; margin: 0.5rem 0; }
  .implant-list li { display: flex; gap: 0.75rem; padding: 0.4rem 0.6rem; border-bottom: 1px solid #eef3f4; }
  .implant-list li.best { background: #d8f0f2; border-radius: 8px; font-weight: 600; }
  .implant-list em { color: #5b6b76; margin-left: auto; }
  .source-badge { display: inline-block; padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.72rem; font-weight: 600; margin-left: 0.5rem; }
  .source-badge-precise { color: #075e68; background: #d8f0f2; }
  .source-badge-estimate { color: #b87900; background: #f5e6cc; }
  .validation-note { color: #b87900; background: #fbf3e4; border: 1px solid #e8c98a; border-radius: 8px; padding: 0.6rem 0.8rem; font-size: 0.88rem; }
  .measurement-row { display: flex; justify-content: space-between; padding: 0.2rem 0; font-size: 0.9rem; }
  table { width: 100%; border-collapse: collapse; margin: 0.5rem 0; font-size: 0.88rem; }
  th, td { text-align: left; padding: 0.35rem 0.5rem; border-bottom: 1px solid #eef3f4; }
  .images { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.75rem; }
  .images figure { margin: 0; }
  .images img { width: 100%; border-radius: 8px; border: 1px solid #d6e0e3; }
  .images figcaption { font-size: 0.78rem; color: #5b6b76; margin-top: 0.25rem; }
  footer { margin-top: 2rem; font-size: 0.78rem; color: #5b6b76; }
`;

function reportDocument(title: string, bodyHtml: string): string {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>${escapeHtml(title)}</title>
<style>${REPORT_STYLE}</style>
</head>
<body>
<div class="report">
${bodyHtml}
</div>
</body>
</html>`;
}

async function imagesToHtml(images: Array<{ src: string; alt: string; caption: string }>): Promise<string> {
  const withData = await Promise.all(
    images.map(async (image) => ({ ...image, dataUri: await fetchAsDataUri(image.src) }))
  );
  const figures = withData
    .map(
      (image) =>
        `<figure><img src="${image.dataUri}" alt="${escapeHtml(image.alt)}">` +
        `<figcaption>${escapeHtml(image.caption)}</figcaption></figure>`
    )
    .join("");
  return `<div class="images">${figures}</div>`;
}

async function exportMriReport(
  result: MriResult,
  id: string,
  images: Array<{ src: string; alt: string; caption: string }>
) {
  const interp = result.interpretation;
  const oaExp = interp.oa_score_explanation;
  const timestamp = new Date().toISOString();
  const imagesHtml = await imagesToHtml(images);

  const meniscusRows = (["medial", "lateral"] as const)
    .flatMap((side) =>
      (["anterior", "middle", "posterior"] as const).map((region) => {
        const pair = result.meniscus[side][region];
        return `<tr><td>${capitalize(side)}</td><td>${capitalize(region)}</td><td>${fmtPair(pair)}</td></tr>`;
      })
    )
    .join("");

  const findingsHtml = interp.meniscus_findings.length
    ? interp.meniscus_findings
        .map((f) => `<p><strong>${escapeHtml(f.classification)}</strong> -- ${escapeHtml(f.detail)}</p>`)
        .join("")
    : "<p>All measured regions fall within the typical thickness range.</p>";

  const body = `
    <h1>MRI analysis report</h1>
    <div class="meta">
      <span>Case ${escapeHtml(id)}</span>
      <span>Generated ${timestamp}</span>
      ${interp.sex_note ? `<span>${escapeHtml(interp.sex_note.text)}</span>` : ""}
    </div>
    <p><em>Values above are the licensed measurement pipeline's direct output. Estimated values (if any) are labeled inline where they appear, distinct from measured ones.</em></p>

    <section>
      <h2>Headline</h2>
      <p>${escapeHtml(interp.headline)}</p>
      <div class="measurement-row"><span>Patient age</span><strong>${oaExp.age_years.toFixed(0)} yrs</strong></div>
      <div class="measurement-row"><span>Mean meniscus thickness</span><strong>${oaExp.thickness_mm.toFixed(1)} mm</strong></div>
      ${groundedNoteHtml({ text: oaExp.explanation, citation: oaExp.citation, reasoning: oaExp.reasoning })}
    </section>

    <section>
      <h2>Meniscus findings</h2>
      ${findingsHtml}
      <h2>Compartment comparison</h2>
      ${groundedNoteHtml(interp.compartment_comparison)}
    </section>

    <section>
      <h2>Bone geometry</h2>
      <div class="measurement-row"><span>Femur ML / AP</span><strong>${fmtMm(result.femur.ML_mm)} / ${fmtMm(result.femur.AP_mm)}</strong></div>
      <div class="measurement-row"><span>Tibia ML / AP</span><strong>${fmtMm(result.tibia.ML_mm)} / ${fmtMm(result.tibia.AP_mm)}</strong></div>
      ${interp.bone_geometry_notes.map(groundedNoteHtml).join("")}
    </section>

    <section>
      <h2>Meniscus thickness by region (mean / max)</h2>
      <table><thead><tr><th>Side</th><th>Region</th><th>Thickness</th></tr></thead><tbody>${meniscusRows}</tbody></table>
    </section>

    <section>
      <h2>Slice views</h2>
      ${imagesHtml}
    </section>

    <section>
      <h2>Scope of this analysis</h2>
      <p>${escapeHtml(interp.scope_note)}</p>
    </section>

    <footer>Decision-support output only. Final diagnosis, treatment planning, and patient-care decisions require qualified medical review. Generated ${timestamp}.</footer>
  `;

  downloadHtmlFile(`mri-analysis-${id}.html`, reportDocument(`MRI analysis - case ${id}`, body));
}

async function exportCtReport(
  result: CtResult,
  id: string,
  images: Array<{ src: string; alt: string; caption: string }>
) {
  const interp = result.interpretation;
  const timestamp = new Date().toISOString();
  const imagesHtml = await imagesToHtml(images);

  const tibiaSection = result.implant.tibial
    ? `<div class="measurement-row"><span>Tibia sizing source</span>${sourceBadgeHtml(result.tibia_source)}</div>
       ${implantListHtml(result.implant.tibial)}
       ${groundedNoteHtml(interp.tibial_sizing_explanation)}`
    : `<p>${escapeHtml(result.tibia_note || "Requires the appendicular bones license described in the project README.")}</p>`;

  const body = `
    <h1>CT analysis report</h1>
    <div class="meta">
      <span>Case ${escapeHtml(id)}</span>
      <span>Generated ${timestamp}</span>
      ${interp.sex_note ? `<span>${escapeHtml(interp.sex_note.text)}</span>` : ""}
    </div>
    <p><em>Femoral sizing below is the licensed measurement pipeline's direct output. Tibial sizing is labeled by source -- "Licensed measurement" (this CT's own segmentation) vs. "Estimated" (linked MRI or same-scan femur proxy) -- so measured and estimated values are never conflated.</em></p>

    <section>
      <h2>Femoral implant sizing <span class="source-badge source-badge-precise">Licensed measurement</span></h2>
      ${implantListHtml(result.implant.femoral)}
      ${groundedNoteHtml(interp.femoral_sizing_explanation)}
    </section>

    <section>
      <h2>Tibial implant sizing</h2>
      ${tibiaSection}
    </section>

    <section>
      <h2>Bone geometry</h2>
      <div class="measurement-row"><span>Femur ML / AP</span><strong>${fmtMm(result.femur.ML_mm)} / ${fmtMm(result.femur.AP_mm)}</strong></div>
      ${result.tibia ? `<div class="measurement-row"><span>Tibia ML / AP</span><strong>${fmtMm(result.tibia.ML_mm)} / ${fmtMm(result.tibia.AP_mm)}</strong></div>` : ""}
      ${interp.bone_geometry_notes.map(groundedNoteHtml).join("")}
    </section>

    <section>
      <h2>Slice views</h2>
      ${imagesHtml}
    </section>

    <section>
      <h2>Scope of this analysis</h2>
      <p>${escapeHtml(interp.scope_note)}</p>
    </section>

    <footer>Decision-support output only. Final diagnosis, treatment planning, and patient-care decisions require qualified medical review. Generated ${timestamp}.</footer>
  `;

  downloadHtmlFile(`ct-analysis-${id}.html`, reportDocument(`CT analysis - case ${id}`, body));
}

function capitalize(value: string) {
  return `${value.charAt(0).toUpperCase()}${value.slice(1)}`;
}

function Icon({ name }: { name: string }) {
  return <span className={`css-icon css-icon-${name}`} aria-hidden="true" />;
}
