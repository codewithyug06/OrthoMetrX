import type { ReactNode } from "react";
import { useEffect, useMemo, useState } from "react";

type StatusTone = "idle" | "info" | "success" | "error";

type Status = {
  tone: StatusTone;
  text: string;
};

type Sex = "" | "female" | "male";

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

type MriResult = {
  femur: { ML_mm: number; AP_mm: number };
  tibia: { ML_mm: number; AP_mm: number };
  meniscus: {
    medial: MeniscusRegions;
    lateral: MeniscusRegions;
  };
  oa: { probability: number };
  interpretation: {
    headline: string;
    oa_score_explanation: {
      age_years: number;
      thickness_mm: number;
      dominant_factor: string;
      explanation: string;
    };
    meniscus_findings: Array<{ classification: string; detail: string }>;
    compartment_comparison: string;
    bone_geometry_notes: string[];
    scope_note: string;
    sex_note?: string;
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
  interpretation: {
    headline: string;
    femoral_sizing_explanation: string;
    bone_geometry_notes: string[];
    scope_note: string;
    sex_note?: string;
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
  (import.meta.env.VITE_API_BASE_URL as string | undefined) || "http://127.0.0.1:8010";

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
      <main>
        <section className="hero-section">
          <div className="hero-copy reveal-up">
            <p className="eyebrow">Orthopedic imaging research prototype</p>
            <h1>Quantified knee review for MRI and CT workflows.</h1>
            <p className="hero-lede">
              Upload knee studies, review segmentation outputs, compare measurements, and inspect implant sizing signals.
            </p>
            <div className="hero-actions">
              <button className="button button-primary" onClick={() => onNavigate("/app")}>
                Get started <Icon name="arrow" />
              </button>
              <a className="button button-secondary" href="#capabilities">
                View capabilities
              </a>
            </div>
          </div>
          <figure className="hero-visual reveal-scale">
            <img src="/assets/clinical-workstation.png" alt="Clinical workstation reviewing knee imaging and segmentation overlays" />
          </figure>
        </section>

        <section className="trust-band" aria-label="Clinical safeguards">
          <div>
            <Icon name="shield" />
            <span>Research prototype only</span>
          </div>
          <div>
            <Icon name="scan" />
            <span>MRI segmentation review</span>
          </div>
          <div>
            <Icon name="ruler" />
            <span>CT implant sizing support</span>
          </div>
        </section>

        <section className="section-block" id="capabilities">
          <div className="section-heading">
            <h2>Built around the two workflows already in the prototype.</h2>
            <p>
              The redesign keeps the existing analysis surface intact while making the review path clearer for clinical users.
            </p>
          </div>
          <div className="capability-grid">
            <CapabilityCard
              icon={<Icon name="activity" />}
              title="MRI meniscus and OA"
              text="Submit knee MRI NIfTI studies, inspect meniscus findings, compare compartments, and review OA heuristic output."
            />
            <CapabilityCard
              icon={<Icon name="pulse" />}
              title="CT implant sizing"
              text="Submit CT NIfTI or DICOM zip studies, review bone geometry, and inspect femoral and tibial sizing rankings."
            />
            <CapabilityCard
              icon={<Icon name="images" />}
              title="Image-first results"
              text="Review plain slices, segmentation overlays, detailed measurements, generated summaries, and raw JSON evidence."
            />
          </div>
        </section>

        <section className="disclaimer-panel" aria-label="Prototype disclaimer">
          <Icon name="warning" />
          <div>
            <h2>Not a diagnostic tool.</h2>
            <p>
              OrthoMetrX is a research prototype. Results must not be used for clinical decisions or patient care without independent validation.
            </p>
          </div>
          <button className="button button-primary" onClick={() => onNavigate("/app")}>
            Open workspace
          </button>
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
        <button className="button button-small" onClick={() => onNavigate("/app")}>
          Get started
        </button>
      </nav>
    </header>
  );
}

function CapabilityCard({ icon, title, text }: { icon: ReactNode; title: string; text: string }) {
  return (
    <article className="capability-card">
      <div className="icon-tile">{icon}</div>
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
          <strong>Research prototype</strong>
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
  const [apiBase, setApiBase] = useState(defaultApiBase);
  const [file, setFile] = useState<File | null>(null);
  const [age, setAge] = useState("60");
  const [sex, setSex] = useState<Sex>("");
  const [status, setStatus] = useState<Status>({ tone: "idle", text: "" });
  const [busy, setBusy] = useState(false);
  const [currentCase, setCurrentCase] = useState<MriCase | null>(null);
  const [summary, setSummary] = useState("");
  const [summaryStatus, setSummaryStatus] = useState<Status>({ tone: "idle", text: "" });
  const [summaryBusy, setSummaryBusy] = useState(false);

  async function analyze() {
    if (!file) {
      setStatus({ tone: "error", text: "Pick a .nii.gz MRI file first." });
      return;
    }

    setBusy(true);
    setCurrentCase(null);
    setSummary("");
    setStatus({ tone: "info", text: "Uploading and analyzing. New scans may take a while." });

    try {
      const base = normalizeApiBase(apiBase);
      const form = new FormData();
      form.append("file", file);
      form.append("age_years", age);
      if (sex) form.append("patient_sex", sex);

      const analyzeResp = await fetch(`${base}/analyze`, { method: "POST", body: form });
      if (!analyzeResp.ok) throw new Error(await readApiError(analyzeResp, "/analyze"));
      const { id } = (await analyzeResp.json()) as { id: string };

      setStatus({ tone: "info", text: `Case ${id} received. Fetching results.` });
      const resultResp = await fetch(`${base}/results/${id}`);
      if (!resultResp.ok) throw new Error(await readApiError(resultResp, "/results"));
      const result = (await resultResp.json()) as MriResult;

      setCurrentCase({ id, result, apiBase: base });
      setStatus({ tone: "success", text: "Analysis complete." });
    } catch (error) {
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
      const body = (await resp.json()) as { summary: string };
      setSummary(body.summary);
      setSummaryStatus({ tone: "success", text: "" });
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
        <Field label="MRI file (.nii.gz)" htmlFor="mri-file">
          <input id="mri-file" type="file" accept=".nii.gz,.gz" onChange={(event) => setFile(event.target.files?.[0] || null)} />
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
        <details className="advanced-settings">
          <summary>Advanced API settings</summary>
          <Field label="API base URL" htmlFor="mri-api-base">
            <input id="mri-api-base" type="text" value={apiBase} onChange={(event) => setApiBase(event.target.value)} />
          </Field>
        </details>
        <button className="button button-primary button-wide" disabled={busy} onClick={analyze}>
          {busy ? "Analyzing" : "Upload and analyze"}
        </button>
        <StatusMessage status={status} />
      </section>

      <section className="result-column" aria-live="polite">
        {currentCase ? (
          <MriResults currentCase={currentCase} summary={summary} summaryStatus={summaryStatus} summaryBusy={summaryBusy} onSummary={generateSummary} />
        ) : (
          <EmptyResult title="MRI results appear here" text="Upload a knee MRI study to review scores, findings, measurements, slice views, and raw JSON." />
        )}
      </section>
    </div>
  );
}

function CtWorkflow() {
  const [apiBase, setApiBase] = useState(defaultApiBase);
  const [file, setFile] = useState<File | null>(null);
  const [sex, setSex] = useState<Sex>("");
  const [status, setStatus] = useState<Status>({ tone: "idle", text: "" });
  const [busy, setBusy] = useState(false);
  const [currentCase, setCurrentCase] = useState<CtCase | null>(null);
  const [summary, setSummary] = useState("");
  const [summaryStatus, setSummaryStatus] = useState<Status>({ tone: "idle", text: "" });
  const [summaryBusy, setSummaryBusy] = useState(false);

  async function analyze() {
    if (!file) {
      setStatus({ tone: "error", text: "Pick a .nii.gz CT file or DICOM .zip first." });
      return;
    }

    setBusy(true);
    setCurrentCase(null);
    setSummary("");
    setStatus({ tone: "info", text: "Uploading and segmenting. CT processing may take a minute." });

    try {
      const base = normalizeApiBase(apiBase);
      const form = new FormData();
      form.append("file", file);
      if (sex) form.append("patient_sex", sex);

      const analyzeResp = await fetch(`${base}/analyze_ct`, { method: "POST", body: form });
      if (!analyzeResp.ok) throw new Error(await readApiError(analyzeResp, "/analyze_ct"));
      const { id } = (await analyzeResp.json()) as { id: string };

      setStatus({ tone: "info", text: `Case ${id} received. Fetching results.` });
      const resultResp = await fetch(`${base}/results_ct/${id}`);
      if (!resultResp.ok) throw new Error(await readApiError(resultResp, "/results_ct"));
      const result = (await resultResp.json()) as CtResult;

      setCurrentCase({ id, result, apiBase: base });
      setStatus({ tone: "success", text: "Analysis complete." });
    } catch (error) {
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
      const body = (await resp.json()) as { summary: string };
      setSummary(body.summary);
      setSummaryStatus({ tone: "success", text: "" });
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
        <Field label="CT file (.nii.gz, .nii, .gz, or DICOM .zip)" htmlFor="ct-file">
          <input id="ct-file" type="file" accept=".nii.gz,.gz,.nii,.zip" onChange={(event) => setFile(event.target.files?.[0] || null)} />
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
        <details className="advanced-settings">
          <summary>Advanced API settings</summary>
          <Field label="API base URL" htmlFor="ct-api-base">
            <input id="ct-api-base" type="text" value={apiBase} onChange={(event) => setApiBase(event.target.value)} />
          </Field>
        </details>
        <button className="button button-primary button-wide" disabled={busy} onClick={analyze}>
          {busy ? "Analyzing" : "Upload and analyze"}
        </button>
        <StatusMessage status={status} />
      </section>

      <section className="result-column" aria-live="polite">
        {currentCase ? (
          <CtResults currentCase={currentCase} summary={summary} summaryStatus={summaryStatus} summaryBusy={summaryBusy} onSummary={generateSummary} />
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
  onSummary
}: {
  currentCase: MriCase;
  summary: string;
  summaryStatus: Status;
  summaryBusy: boolean;
  onSummary: () => void;
}) {
  const { result, id, apiBase } = currentCase;
  const interp = result.interpretation;
  const oaExp = interp.oa_score_explanation;
  const rawJson = useMemo(() => JSON.stringify(result, null, 2), [result]);

  return (
    <div className="result-stack">
      <section className="panel analysis-panel">
        <PanelHeader icon={<Icon name="chart" />} title="MRI analysis" text={`Case ${id}`} />
        <p className="clinical-headline">{interp.headline}</p>
        <div className="metric-highlight">
          <span>OA heuristic score</span>
          <strong>{Math.round(result.oa.probability * 100)}%</strong>
        </div>
        <div className="compare-grid">
          <CompareStat label="Patient age" value={`${oaExp.age_years.toFixed(0)} yrs`} active={oaExp.dominant_factor === "age"} />
          <CompareStat label="Mean meniscus thickness" value={`${oaExp.thickness_mm.toFixed(1)} mm`} active={oaExp.dominant_factor === "meniscus thickness"} />
        </div>
        <p className="muted-copy">{oaExp.explanation}</p>
      </section>

      <section className="panel">
        <h2>Meniscus findings</h2>
        <FindingList findings={interp.meniscus_findings} />
        <Divider />
        <h2>Compartment comparison</h2>
        <p className="muted-copy">{interp.compartment_comparison}</p>
      </section>

      <ImageGrid
        title="Slice views"
        text="Three sagittal views are shown so central bone alignment and medial or lateral meniscus tissue can be inspected separately."
        images={[
          { src: `${apiBase}/image/${id}?view=central`, alt: "Plain MRI central slice", caption: "Plain slice, central" },
          { src: `${apiBase}/segmentation/${id}?view=central`, alt: "MRI central segmentation overlay", caption: "Segmentation overlay, central" },
          { src: `${apiBase}/segmentation/${id}?view=medial`, alt: "MRI medial segmentation overlay", caption: "Segmentation overlay, medial" },
          { src: `${apiBase}/segmentation/${id}?view=lateral`, alt: "MRI lateral segmentation overlay", caption: "Segmentation overlay, lateral" }
        ]}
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
  onSummary
}: {
  currentCase: CtCase;
  summary: string;
  summaryStatus: Status;
  summaryBusy: boolean;
  onSummary: () => void;
}) {
  const { result, id, apiBase } = currentCase;
  const interp = result.interpretation;
  const rawJson = useMemo(() => JSON.stringify(result, null, 2), [result]);

  return (
    <div className="result-stack">
      <section className="panel analysis-panel">
        <PanelHeader icon={<Icon name="chart" />} title="CT analysis" text={`Case ${id}`} />
        <p className="clinical-headline">{interp.headline}</p>
        <h2>Femoral implant sizing</h2>
        <ImplantList ranking={result.implant.femoral} />
        <p className="muted-copy">{interp.femoral_sizing_explanation}</p>
      </section>

      <section className="panel">
        <h2>Tibial implant sizing</h2>
        {result.implant.tibial ? (
          <ImplantList ranking={result.implant.tibial} />
        ) : (
          <p className="muted-copy">Requires the appendicular bones license described in the project README.</p>
        )}
      </section>

      <ImageGrid
        title="Slice views"
        text="Plain CT and segmentation overlay views are kept together for quick comparison."
        images={[
          { src: `${apiBase}/image_ct/${id}`, alt: "Plain CT slice", caption: "Plain slice, bone window" },
          { src: `${apiBase}/segmentation_ct/${id}`, alt: "CT segmentation overlay", caption: "Segmentation overlay" }
        ]}
      />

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

function PanelHeader({ icon, title, text }: { icon: ReactNode; title: string; text: string }) {
  return (
    <div className="panel-header">
      <div className="icon-tile">{icon}</div>
      <div>
        <h2>{title}</h2>
        <p>{text}</p>
      </div>
    </div>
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
        </li>
      ))}
    </ul>
  );
}

function ImplantList({ ranking }: { ranking: ImplantRanking[] }) {
  return (
    <ol className="implant-list">
      {ranking.map((entry, index) => (
        <li key={`${entry.label}-${entry.size_ml_mm}`} className={index === 0 ? "best" : ""}>
          <span>Size {entry.label}</span>
          <strong>{entry.size_ml_mm.toFixed(0)} mm</strong>
          <em>{entry.fit_score_pct.toFixed(0)}% fit</em>
        </li>
      ))}
    </ol>
  );
}

function ImageGrid({
  title,
  text,
  images
}: {
  title: string;
  text: string;
  images: Array<{ src: string; alt: string; caption: string }>;
}) {
  return (
    <section className="panel">
      <h2>{title}</h2>
      <p className="muted-copy">{text}</p>
      <div className="image-grid">
        {images.map((image) => (
          <figure key={image.src} className="image-frame">
            <div className="scan-canvas">
              <img src={image.src} alt={image.alt} />
            </div>
            <figcaption>{image.caption}</figcaption>
          </figure>
        ))}
      </div>
    </section>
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
      <h2>AI-generated summary</h2>
      <p className="muted-copy">
        Sends the analysis above to an LLM via Featherless to phrase it in plain language. It is not a diagnosis.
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

function ScopePanel({ notes, scope, sexNote }: { notes: string[]; scope: string; sexNote?: string }) {
  return (
    <section className="panel scope-panel">
      <h2>Scope of this analysis</h2>
      <p className="muted-copy">{scope}</p>
      {sexNote ? <p className="muted-copy">{sexNote}</p> : null}
      <Divider />
      <h2>Bone geometry notes</h2>
      <ul className="notes-list">
        {notes.map((note) => (
          <li key={note}>{note}</li>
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

function capitalize(value: string) {
  return `${value.charAt(0).toUpperCase()}${value.slice(1)}`;
}

function Icon({ name }: { name: string }) {
  return <span className={`css-icon css-icon-${name}`} aria-hidden="true" />;
}
