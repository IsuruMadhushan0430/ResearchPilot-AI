
import { useCallback, useEffect, useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";

const navigation = [
  { id: "overview", icon: "◈", label: "Command Center", group: "WORKSPACE" },
  { id: "projects", icon: "▦", label: "Research Projects", group: "WORKSPACE" },
  { id: "agents", icon: "✳", label: "Agent Network", group: "INTELLIGENCE" },
  { id: "papers", icon: "▤", label: "Paper Library", group: "INTELLIGENCE" },
  { id: "analysis", icon: "⌁", label: "Analysis", group: "INTELLIGENCE" },
  { id: "reports", icon: "▧", label: "Research Reports", group: "OUTPUT" },
];

function App() {
  const [activeView, setActiveView] = useState("overview");
  const [projects, setProjects] = useState([]);
  const [selectedProject, setSelectedProject] = useState(null);
  const [projectDetails, setProjectDetails] = useState(null);

  const [backendStatus, setBackendStatus] = useState("checking");
  const [databaseStatus, setDatabaseStatus] = useState(null);

  const [loading, setLoading] = useState(true);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState("");
  const [showCreateForm, setShowCreateForm] = useState(false);

  const [title, setTitle] = useState("");
  const [question, setQuestion] = useState("");

  // Research workflow state
  const [workflowQuestionDraft, setWorkflowQuestionDraft] = useState(null);
  const [workflowRunning, setWorkflowRunning] = useState(false);
  const [workflowResult, setWorkflowResult] = useState(null);
  const [workflowError, setWorkflowError] = useState("");

  const [workflowConfig, setWorkflowConfig] = useState({
    max_discovered_papers: 10,
    max_retrieval_papers: 5,
    analysis_max_chunks: 10,
    synthesis_max_papers: 5,
    synthesis_max_chunks_per_paper: 5,
    persist_verification: true,
  });

  const loadProjects = useCallback(async () => {
    try {
      const response = await fetch(`${API}/api/projects`);

      if (!response.ok) {
        throw new Error("Unable to load research projects.");
      }

      const data = await response.json();
      setProjects(data);

      setSelectedProject((current) => {
        if (!current) return data[0] || null;
        return data.find((item) => item.id === current.id) || data[0] || null;
      });

      setError("");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  const checkSystem = useCallback(async () => {
    try {
      const response = await fetch(`${API}/health`);
      if (!response.ok) throw new Error("Backend unavailable");
      setBackendStatus("online");
    } catch {
      setBackendStatus("offline");
    }

    try {
      const response = await fetch(`${API}/health/databases`);
      if (!response.ok) throw new Error("Database status unavailable");
      const data = await response.json();
      setDatabaseStatus(data.databases);
    } catch {
      setDatabaseStatus(null);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function initialize() {
      // Load projects
      try {
        const response = await fetch(`${API}/api/projects`);

        if (!response.ok) {
          throw new Error("Unable to load research projects.");
        }

        const data = await response.json();

        if (cancelled) return;

        setProjects(data);
        setSelectedProject((current) => {
          if (!current) return data[0] || null;
          return data.find((item) => item.id === current.id) || data[0] || null;
        });

        setError("");
      } catch (err) {
        if (!cancelled) setError(err.message);
      } finally {
        if (!cancelled) setLoading(false);
      }

      // Check backend
      try {
        const response = await fetch(`${API}/health`);

        if (!response.ok) {
          throw new Error("Backend unavailable");
        }

        if (!cancelled) setBackendStatus("online");
      } catch {
        if (!cancelled) setBackendStatus("offline");
      }

      // Check databases
      try {
        const response = await fetch(`${API}/health/databases`);

        if (!response.ok) {
          throw new Error("Database status unavailable");
        }

        const data = await response.json();

        if (!cancelled) setDatabaseStatus(data.databases);
      } catch {
        if (!cancelled) setDatabaseStatus(null);
      }
    }

    initialize();

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const projectId = selectedProject?.id;

    if (!projectId) return;

    let cancelled = false;

    async function loadDetails() {
      try {
        const response = await fetch(
          `${API}/api/projects/${projectId}`
        );

        if (!response.ok) {
          throw new Error("Unable to load project details.");
        }

        const data = await response.json();

        if (!cancelled) {
          setProjectDetails(data);
        }
      } catch {
        if (!cancelled) {
          setProjectDetails(null);
        }
      }
    }

    loadDetails();

    return () => {
      cancelled = true;
    };
  }, [selectedProject?.id]);

  const workflowQuestion =
    workflowQuestionDraft &&
    workflowQuestionDraft.projectId === selectedProject?.id &&
    workflowQuestionDraft.researchQuestion === selectedProject?.research_question
      ? workflowQuestionDraft.value
      : selectedProject?.research_question || "";

  function selectProject(project) {
    if (selectedProject?.id !== project.id) {
      setWorkflowQuestionDraft(null);
    }

    setSelectedProject(project);
  }

  async function createProject(event) {
    event.preventDefault();
    setCreating(true);
    setError("");

    try {
      const response = await fetch(`${API}/api/projects`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: title.trim(),
          research_question: question.trim(),
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Project creation failed.");
      }

      setProjects((current) => [data, ...current]);
      setSelectedProject(data);
      setWorkflowQuestionDraft(null);
      setTitle("");
      setQuestion("");
      setShowCreateForm(false);
      setActiveView("projects");
    } catch (err) {
      setError(err.message);
    } finally {
      setCreating(false);
    }
  }

  async function deleteProject(project) {
    const confirmed = window.confirm(
      `Delete "${project.title}"? This action cannot be undone.`
    );

    if (!confirmed) return;

    try {
      const response = await fetch(`${API}/api/projects/${project.id}`, {
        method: "DELETE",
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Project deletion failed.");
      }

      setProjects((current) =>
        current.filter((item) => item.id !== project.id)
      );

      setSelectedProject((current) =>
        current?.id === project.id ? null : current
      );

      setError("");
    } catch (err) {
      setError(err.message);
    }
  }

  async function runResearchWorkflow(event) {
    event.preventDefault();

    if (!selectedProject) {
      setWorkflowError("Please select a research project first.");
      return;
    }

    if (workflowQuestion.trim().length < 10) {
      setWorkflowError(
        "The research question must contain at least 10 characters."
      );
      return;
    }

    setWorkflowRunning(true);
    setWorkflowError("");
    setWorkflowResult(null);

    try {
      const response = await fetch(
        `${API}/api/research/${selectedProject.id}/run-workflow`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            research_question: workflowQuestion.trim(),
            ...workflowConfig,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Research workflow request failed."
        );
      }

      if (!data.workflow) {
        throw new Error("The backend returned an unexpected workflow response.");
      }

      setWorkflowResult(data);

    } catch (err) {
      setWorkflowError(err.message || "An unexpected error occurred.");
    } finally {
      setWorkflowRunning(false);
    }
  }

  const databaseEntries = databaseStatus
    ? Object.entries(databaseStatus)
    : [];

  const activeNavigation = navigation.find(
    (item) => item.id === activeView
  );

  const currentProjectDetails =
  selectedProject && projectDetails?.id === selectedProject.id
    ? projectDetails
    : null;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-symbol">R<span>✳</span></div>
          <div>
            <div className="brand-name">RESEARCH<span>PILOT</span></div>
            <div className="brand-subtitle">AUTONOMOUS INTELLIGENCE</div>
          </div>
        </div>

        <div className="workspace-selector">
          <div className="workspace-icon">⌘</div>
          <div className="workspace-info">
            <span>WORKSPACE</span>
            <strong>Research Laboratory</strong>
          </div>
          <span className="workspace-arrow">⌄</span>
        </div>

        {["WORKSPACE", "INTELLIGENCE", "OUTPUT"].map((group) => (
          <div className="nav-group" key={group}>
            <div className="nav-heading">{group}</div>

            {navigation
              .filter((item) => item.group === group)
              .map((item) => (
                <button
                  key={item.id}
                  className={`nav-item ${
                    activeView === item.id ? "active" : ""
                  }`}
                  onClick={() => setActiveView(item.id)}
                >
                  <span className="nav-icon">{item.icon}</span>
                  <span>{item.label}</span>
                  {activeView === item.id && (
                    <span className="nav-active-indicator" />
                  )}
                </button>
              ))}
          </div>
        ))}

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-card-heading">
              <span className="pulse-dot" />
              SYSTEM STATUS
            </div>
            <div className="system-row">
              <span>API SERVER</span>
              <strong className={backendStatus}>
                {backendStatus === "checking"
                  ? "CHECKING"
                  : backendStatus.toUpperCase()}
              </strong>
            </div>
            {databaseEntries.map(([name, status]) => (
              <div className="system-row" key={name}>
                <span>{name.replaceAll("_", " ").toUpperCase()}</span>
                <strong className={status === "connected" ? "online" : "offline"}>
                  {status.toUpperCase()}
                </strong>
              </div>
            ))}
            {!databaseStatus && (
              <div className="system-row">
                <span>DATABASES</span>
                <strong className="offline">UNKNOWN</strong>
              </div>
            )}
            <button className="refresh-status" onClick={checkSystem}>
              ↻ Refresh system status
            </button>
          </div>

          <div className="sidebar-footer">
            <span>RESEARCHPILOT AI</span>
            <span>VERSION 1.0</span>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">
            <span>RESEARCHPILOT</span>
            <span className="breadcrumb-divider">/</span>
            <strong>{activeNavigation?.label || "Command Center"}</strong>
          </div>

          <div className="topbar-right">
            <div className="connection-indicator">
              <span className={`status-dot ${backendStatus}`} />
              {backendStatus === "online" ? "SYSTEM CONNECTED" : "SYSTEM " + backendStatus.toUpperCase()}
            </div>
            <div className="version-tag">LOCAL ENVIRONMENT</div>
          </div>
        </header>

        <div className="page-content">
          {error && (
            <div className="error-banner">
              <span>!</span>
              {error}
              <button onClick={() => setError("")}>×</button>
            </div>
          )}

          {activeView === "overview" && (
            <>
              <section className="hero-section">
                <div className="hero-copy">
                  <div className="eyebrow">
                    <span className="eyebrow-line" />
                    AUTONOMOUS RESEARCH ENVIRONMENT
                  </div>
                  <h1>
                    Think deeper.
                    <br />
                    <span>Research smarter.</span>
                  </h1>
                  <p>
                    An intelligent research environment that transforms
                    complex questions into evidence-backed knowledge.
                  </p>
                  <div className="hero-actions">
                    <button
                      className="primary-button"
                      onClick={() => setShowCreateForm(true)}
                    >
                      <span>＋</span> New research project
                    </button>
                    <button
                      className="secondary-button"
                      onClick={() => setActiveView("projects")}
                    >
                      Explore projects <span>↗</span>
                    </button>
                  </div>
                </div>

                <div className="hero-visual" aria-hidden="true">
                  <div className="orbital orbital-one" />
                  <div className="orbital orbital-two" />
                  <div className="orbital orbital-three" />
                  <div className="orb-core">
                    <span>R</span>
                    <small>AI</small>
                  </div>
                  <div className="orbit-label label-top">RESEARCH</div>
                  <div className="orbit-label label-right">INTELLIGENCE</div>
                  <div className="orbit-label label-bottom">DISCOVERY</div>
                  <div className="orbit-label label-left">EVIDENCE</div>
                </div>
                <div className="hero-index">01 — RESEARCH INTELLIGENCE</div>
              </section>

              <section className="metrics-section">
                <div className="section-intro">
                  <div>
                    <div className="eyebrow">LIVE ENVIRONMENT</div>
                    <h2>Research overview</h2>
                  </div>
                  <span className="live-label">
                    <span className="pulse-dot" /> DATABASE CONNECTED VIEW
                  </span>
                </div>

                <div className="metrics-grid">
                  <Metric
                    icon="◈"
                    label="TOTAL PROJECTS"
                    value={loading ? "—" : projects.length}
                    note="Registered research projects"
                    accent="cyan"
                  />
                  <Metric
                    icon="▤"
                    label="ACTIVE PROJECT"
                    value={currentProjectDetails ? "01" : "—"}
                    note={projectDetails ? "Selected workspace" : "No project selected"}
                    accent="violet"
                  />
                  <Metric
                    icon="✳"
                    label="AGENT EXECUTIONS"
                    value={currentProjectDetails?.agent_executions_count ?? "—"}
                    note="Recorded for selected project"
                    accent="blue"
                  />
                  <Metric
                    icon="⌁"
                    label="PAPERS IN PROJECT"
                    value={currentProjectDetails?.papers_count ?? "—"}
                    note="Linked research papers"
                    accent="orange"
                  />
                </div>
              </section>

              <section className="dashboard-lower">
                <div className="projects-panel">
                  <div className="panel-heading">
                    <div>
                      <div className="eyebrow">YOUR WORKSPACE</div>
                      <h2>Research projects</h2>
                    </div>
                    <button
                      className="text-action"
                      onClick={() => setActiveView("projects")}
                    >
                      View all ↗
                    </button>
                  </div>

                  {loading ? (
                    <div className="empty-state">Loading projects...</div>
                  ) : projects.length === 0 ? (
                    <div className="empty-state">
                      <div className="empty-symbol">◈</div>
                      <h3>Your research starts here.</h3>
                      <p>Create your first project to begin building your research workspace.</p>
                      <button
                        className="primary-button"
                        onClick={() => setShowCreateForm(true)}
                      >
                        ＋ Create first project
                      </button>
                    </div>
                  ) : (
                    <div className="project-list">
                      {projects.slice(0, 4).map((project, index) => (
                        <ProjectRow
                          key={project.id}
                          project={project}
                          index={index}
                          selected={selectedProject?.id === project.id}
                          onSelect={() => selectProject(project)}
                          onDelete={() => deleteProject(project)}
                        />
                      ))}
                    </div>
                  )}
                </div>

                <div className="network-panel">
                  <div className="eyebrow">MULTI-AGENT ARCHITECTURE</div>
                  <h2>Research agent network</h2>
                  <p>
                    Six specialized agents collaborate to transform a research
                    question into a structured academic investigation.
                  </p>
                  <div className="network-visual">
                    <div className="network-center">AI</div>
                    {["PLAN", "DISC", "RETR", "ANLY", "SYN", "VER"].map(
                      (agent, index) => (
                        <div
                          className={`network-node node-${index + 1}`}
                          key={agent}
                        >
                          {agent}
                        </div>
                      )
                    )}
                    <div className="network-ring" />
                  </div>
                  <button
                    className="text-action"
                    onClick={() => setActiveView("agents")}
                  >
                    Explore agent architecture ↗
                  </button>
                </div>
              </section>
            </>
          )}

          {activeView === "projects" && (
            <section className="inner-page">
              <div className="page-title-row">
                <div>
                  <div className="eyebrow">RESEARCH WORKSPACE / PROJECTS</div>
                  <h1>Research projects<span>.</span></h1>
                  <p>Manage your research investigations and project workspaces.</p>
                </div>
                <button
                  className="primary-button"
                  onClick={() => setShowCreateForm(true)}
                >
                  ＋ New project
                </button>
              </div>

              <div className="project-page-summary">
                <span>{projects.length} PROJECTS REGISTERED</span>
                <button className="text-action" onClick={loadProjects}>
                  ↻ Refresh
                </button>
              </div>

              {loading ? (
                <div className="empty-state">Loading projects...</div>
              ) : projects.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-symbol">◈</div>
                  <h3>No research projects yet.</h3>
                  <p>Create a project to start your first investigation.</p>
                </div>
              ) : (
                <div className="project-grid">
                  {projects.map((project, index) => (
                    <ProjectCard
                      key={project.id}
                      project={project}
                      index={index}
                      selected={selectedProject?.id === project.id}
                      onSelect={() => selectProject(project)}
                      onDelete={() => deleteProject(project)}
                    />
                  ))}
                </div>
              )}

              {selectedProject && (
                <div className="selected-project-panel">
                  <div className="eyebrow">SELECTED RESEARCH WORKSPACE</div>
                  <h2>{selectedProject.title}</h2>
                  <p>{selectedProject.research_question}</p>
                  <div className="selected-project-meta">
                    <span>PROJECT ID: #{selectedProject.id}</span>
                    <span>STATUS: {selectedProject.status?.toUpperCase()}</span>
                    <span>
                      PAPERS: {projectDetails?.papers_count ?? "Loading..."}
                    </span>
                  </div>
                </div>
              )}
            </section>
          )}

          {activeView === "analysis" && (
            <section className="inner-page workflow-page">

              <div className="page-title-row">
                <div>
                  <div className="eyebrow">
                    AUTONOMOUS INTELLIGENCE / EXECUTION
                  </div>

                  <h1>
                    Research execution<span>.</span>
                  </h1>

                  <p>
                    Transform a research question into structured,
                    evidence-backed academic findings.
                  </p>
                </div>
              </div>

              {!selectedProject ? (
                <div className="empty-state">
                  <div className="empty-symbol">◈</div>
                  <h3>No research project selected.</h3>
                  <p>
                    Create or select a research project before starting
                    an investigation.
                  </p>

                  <button
                    className="primary-button"
                    onClick={() => setActiveView("projects")}
                  >
                    Explore projects →
                  </button>
                </div>
              ) : (
                <>
                  {/* PROJECT CONTEXT */}

                  <div className="workflow-project-context">
                    <div>
                      <div className="eyebrow">ACTIVE RESEARCH PROJECT</div>
                      <h2>{selectedProject.title}</h2>
                      <p>{selectedProject.research_question}</p>
                    </div>

                    <span className="workflow-project-id">
                      PROJECT #{selectedProject.id}
                    </span>
                  </div>

                  {/* EXECUTION CONFIGURATION */}

                  <div className="workflow-config-panel">
                    <div className="panel-heading">
                      <div>
                        <div className="eyebrow">INVESTIGATION PARAMETERS</div>
                        <h2>Configure research workflow</h2>
                      </div>
                    </div>

                    <form onSubmit={runResearchWorkflow}>
                      <label htmlFor="workflow-question">
                        RESEARCH QUESTION
                      </label>

                      <textarea
                        id="workflow-question"
                        value={workflowQuestion}
                        onChange={(event) =>
                          setWorkflowQuestionDraft({
                            projectId: selectedProject.id,
                            researchQuestion: selectedProject.research_question,
                            value: event.target.value,
                          })
                        }
                        placeholder="Enter the research question for this investigation..."
                        minLength={10}
                        maxLength={2000}
                        rows={4}
                        required
                        disabled={workflowRunning}
                      />

                      <div className="workflow-config-heading">
                        <div>
                          <div className="eyebrow">AGENT CONFIGURATION</div>
                          <h3>Processing limits</h3>
                        </div>

                        <span>LOCAL OLLAMA ENVIRONMENT</span>
                      </div>

                      <div className="workflow-config-grid">

                        <div className="workflow-config-field">
                          <label htmlFor="max-discovered">
                            DISCOVERY PAPER LIMIT
                          </label>

                          <input
                            id="max-discovered"
                            type="number"
                            min="1"
                            max="25"
                            value={workflowConfig.max_discovered_papers}
                            disabled={workflowRunning}
                            onChange={(event) =>
                              setWorkflowConfig((current) => ({
                                ...current,
                                max_discovered_papers: Number(event.target.value),
                              }))
                            }
                          />
                          <small>Maximum papers discovered (1–25)</small>
                        </div>

                        <div className="workflow-config-field">
                          <label htmlFor="max-retrieval">
                            RETRIEVAL PAPER LIMIT
                          </label>

                          <input
                            id="max-retrieval"
                            type="number"
                            min="1"
                            max="15"
                            value={workflowConfig.max_retrieval_papers}
                            disabled={workflowRunning}
                            onChange={(event) =>
                              setWorkflowConfig((current) => ({
                                ...current,
                                max_retrieval_papers: Number(event.target.value),
                              }))
                            }
                          />
                          <small>Maximum papers retrieved (1–15)</small>
                        </div>

                        <div className="workflow-config-field">
                          <label htmlFor="analysis-chunks">
                            ANALYSIS CHUNK LIMIT
                          </label>

                          <input
                            id="analysis-chunks"
                            type="number"
                            min="1"
                            max="30"
                            value={workflowConfig.analysis_max_chunks}
                            disabled={workflowRunning}
                            onChange={(event) =>
                              setWorkflowConfig((current) => ({
                                ...current,
                                analysis_max_chunks: Number(event.target.value),
                              }))
                            }
                          />
                          <small>Maximum chunks for analysis (1–30)</small>
                        </div>

                        <div className="workflow-config-field">
                          <label htmlFor="synthesis-papers">
                            SYNTHESIS PAPER LIMIT
                          </label>

                          <input
                            id="synthesis-papers"
                            type="number"
                            min="1"
                            max="10"
                            value={workflowConfig.synthesis_max_papers}
                            disabled={workflowRunning}
                            onChange={(event) =>
                              setWorkflowConfig((current) => ({
                                ...current,
                                synthesis_max_papers: Number(event.target.value),
                              }))
                            }
                          />
                          <small>Maximum papers compared (1–10)</small>
                        </div>

                        <div className="workflow-config-field">
                          <label htmlFor="synthesis-chunks">
                            SYNTHESIS CHUNKS PER PAPER
                          </label>

                          <input
                            id="synthesis-chunks"
                            type="number"
                            min="1"
                            max="15"
                            value={workflowConfig.synthesis_max_chunks_per_paper}
                            disabled={workflowRunning}
                            onChange={(event) =>
                              setWorkflowConfig((current) => ({
                                ...current,
                                synthesis_max_chunks_per_paper: Number(
                                  event.target.value
                                ),
                              }))
                            }
                          />
                          <small>Maximum chunks per paper (1–15)</small>
                        </div>

                      </div>

                      <label className="workflow-checkbox">
                        <input
                          type="checkbox"
                          checked={workflowConfig.persist_verification}
                          disabled={workflowRunning}
                          onChange={(event) =>
                            setWorkflowConfig((current) => ({
                              ...current,
                              persist_verification: event.target.checked,
                            }))
                          }
                        />

                        <span>
                          Persist citation and evidence verification results
                        </span>
                      </label>

                      <div className="workflow-run-area">
                        <div className="workflow-run-description">
                          <span className="pulse-dot" />
                          SIX SPECIALIZED AGENTS · LOCAL EXECUTION
                        </div>

                        <button
                          type="submit"
                          className="primary-button workflow-run-button"
                          disabled={workflowRunning}
                        >
                          {workflowRunning ? (
                            <>
                              <span className="workflow-spinner" />
                              Executing research workflow...
                            </>
                          ) : (
                            <>✳ Run research workflow →</>
                          )}
                        </button>
                      </div>
                    </form>

                    {workflowRunning && (
                      <div className="workflow-executing">
                        <div className="workflow-executing-line" />

                        <div>
                          <strong>Research agents are working.</strong>
                          <p>
                            Planning, paper discovery, document retrieval,
                            analysis and synthesis may take several minutes
                            with local Ollama.
                          </p>
                          <small>
                            Execution is in progress. Final stage results
                            will appear when the backend responds.
                          </small>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* WORKFLOW ERROR */}

                  {workflowError && (
                    <div className="error-banner workflow-error">
                      <span>!</span>
                      {workflowError}
                      <button onClick={() => setWorkflowError("")}>×</button>
                    </div>
                  )}

                  {/* WORKFLOW RESULTS */}

                  {workflowResult && (() => {
                    const workflow = workflowResult.workflow;
                    const stages = workflow.stages || {};

                    const discovery = stages.discovery;
                    const retrieval = stages.retrieval;
                    const analysis = stages.analysis;
                    const synthesis = stages.comparative_synthesis;
                    const verification = stages.verification;

                    const overallStatus = workflow.workflow_status || "unknown";

                    const discoveredCount =
                      discovery?.unique_papers_found ??
                      discovery?.papers_found ??
                      "—";

                    const retrievedCount =
                      retrieval?.successful ??
                      retrieval?.successful_papers ??
                      "—";

                    return (
                      <div className="workflow-results">

                        <div className="workflow-results-heading">
                          <div>
                            <div className="eyebrow">EXECUTION REPORT</div>
                            <h2>Research workflow results</h2>
                          </div>

                          <span
                            className={`workflow-overall-status ${overallStatus}`}
                          >
                            {overallStatus.replaceAll("_", " ").toUpperCase()}
                          </span>
                        </div>

                        <div className="workflow-api-notice">
                          <span>✓</span>
                          API REQUEST SUCCESSFUL

                          <small>
                            Workflow outcome: {overallStatus.replaceAll("_", " ")}
                          </small>
                        </div>

                        {workflow.message && (
                          <div className="workflow-result-message">
                            {workflow.message}
                          </div>
                        )}

                        {/* SUMMARY METRICS */}

                        <div className="workflow-metrics-grid">
                          <WorkflowMetric
                            label="DISCOVERED PAPERS"
                            value={discoveredCount}
                            note="Unique research publications"
                          />

                          <WorkflowMetric
                            label="RETRIEVED PAPERS"
                            value={retrievedCount}
                            note="Successfully processed"
                          />

                          <WorkflowMetric
                            label="RETRIEVAL FAILED"
                            value={retrieval?.failed ?? "—"}
                            note="Failed retrieval attempts"
                          />

                          <WorkflowMetric
                            label="RETRIEVAL SKIPPED"
                            value={retrieval?.skipped ?? "—"}
                            note="Skipped publications"
                          />
                        </div>

                        {/* SIX AGENT PIPELINE */}

                        <div className="workflow-section">
                          <div className="eyebrow">AUTONOMOUS PIPELINE</div>
                          <h2>Agent execution timeline</h2>

                          <div className="workflow-stage-list">

                            <WorkflowStage
                              number={1}
                              name="Planning Agent"
                              description="Research objectives, concepts and search strategy."
                              stage={stages.planning}
                            />

                            <WorkflowStage
                              number={2}
                              name="Discovery Agent"
                              description="Academic publication discovery and relevance selection."
                              stage={stages.discovery}
                            />

                            <WorkflowStage
                              number={3}
                              name="Retrieval Agent"
                              description="Document acquisition, extraction and vector indexing."
                              stage={stages.retrieval}
                            />

                            <WorkflowStage
                              number={4}
                              name="Analysis Agent"
                              description="Evidence extraction and research fact identification."
                              stage={stages.analysis}
                            />

                            <WorkflowStage
                              number={5}
                              name="Comparative Synthesis Agent"
                              description="Cross-study comparison, research gaps and conclusions."
                              stage={stages.comparative_synthesis}
                            />

                            <WorkflowStage
                              number={6}
                              name="Verification Agent"
                              description="Citation and evidence verification."
                              stage={stages.verification}
                            />

                          </div>
                        </div>

                        {/* DISCOVERY RESULTS */}

                        {discovery && (
                          <div className="workflow-section">
                            <div className="eyebrow">AGENT 02 / DISCOVERY</div>
                            <h2>Paper discovery results</h2>

                            <div className="workflow-detail-card">
                              <pre>
                                {JSON.stringify(discovery, null, 2)}
                              </pre>
                            </div>
                          </div>
                        )}

                        {/* RETRIEVAL RESULTS */}

                        {retrieval && (
                          <div className="workflow-section">
                            <div className="eyebrow">AGENT 03 / RETRIEVAL</div>
                            <h2>Document processing results</h2>

                            <div className="workflow-detail-card">
                              <pre>
                                {JSON.stringify(retrieval, null, 2)}
                              </pre>
                            </div>
                          </div>
                        )}

                        {/* ANALYSIS RESULTS */}

                        {analysis && (() => {
                          const findings = analysis.analysis || {};
                          const evidenceFacts = analysis.evidence_facts || [];

                          const findingSections = [
                            {
                              key: "main_findings",
                              label: "01 / MAIN FINDINGS",
                              title: "What the research reveals",
                              description: "Key findings extracted from the retrieved publications.",
                            },
                            {
                              key: "methodologies",
                              label: "02 / METHODOLOGIES",
                              title: "Research methodologies",
                              description: "Methods and approaches used in the studies.",
                            },
                            {
                              key: "technical_approaches",
                              label: "03 / TECHNICAL APPROACHES",
                              title: "Technologies and techniques",
                              description: "Technical approaches identified in the evidence.",
                            },
                            {
                              key: "supporting_approaches",
                              label: "04 / SUPPORTING APPROACHES",
                              title: "Supporting approaches",
                              description: "Additional approaches related to the research question.",
                            },
                            {
                              key: "reported_results",
                              label: "05 / REPORTED RESULTS",
                              title: "Reported results",
                              description: "Results reported in the analyzed research material.",
                            },
                            {
                              key: "limitations",
                              label: "06 / LIMITATIONS",
                              title: "Research limitations",
                              description: "Limitations and challenges identified in the studies.",
                            },
                            {
                              key: "research_gaps",
                              label: "07 / RESEARCH GAPS",
                              title: "Unanswered questions",
                              description: "Potential research gaps identified by the analysis.",
                            },
                          ];

                          return (
                            <>
                              <ResultSection
                                eyebrow="AGENT 04 / ANALYSIS"
                                title="Evidence analysis"
                                description="An evidence-based examination of the retrieved research."
                              >
                                <div className="result-summary-panel">
                                  <div className="eyebrow">RESEARCH QUESTION</div>
                                  <p>{analysis.research_question || workflow.research_question}</p>
                                </div>

                                <div className="result-analysis-grid">
                                  {findingSections.map((section) => (
                                    <ResultCard key={section.key} label={section.label}>
                                      <h3>{section.title}</h3>
                                      <p className="result-card-description">
                                        {section.description}
                                      </p>
                                      <ResultList
                                        items={findings[section.key]}
                                      />
                                    </ResultCard>
                                  ))}
                                </div>

                                {findings.relevance_to_question && (
                                  <ResultCard label="RELEVANCE TO RESEARCH QUESTION">
                                    <p className="result-long-text">
                                      {typeof findings.relevance_to_question === "string"
                                        ? findings.relevance_to_question
                                        : JSON.stringify(findings.relevance_to_question)}
                                    </p>
                                  </ResultCard>
                                )}

                                {findings.overall_summary && (
                                  <ResultCard label="OVERALL SUMMARY">
                                    <p className="result-long-text">
                                      {typeof findings.overall_summary === "string"
                                        ? findings.overall_summary
                                        : JSON.stringify(findings.overall_summary)}
                                    </p>
                                  </ResultCard>
                                )}

                                {findings.evidence_quality_notes && (
                                  <ResultCard label="EVIDENCE QUALITY NOTES">
                                    <ResultList
                                      items={findings.evidence_quality_notes}
                                    />
                                  </ResultCard>
                                )}
                              </ResultSection>

                              <ResultSection
                                eyebrow="EVIDENCE / ATTRIBUTION"
                                title="Evidence quality"
                                description="How the extracted evidence is attributed to research sources."
                              >
                                <EvidenceQuality facts={evidenceFacts} />

                                <div className="result-evidence-note">
                                  Evidence attribution marked as unclear should not be
                                  interpreted as a confirmed result of the current study.
                                  Verification of a quotation does not independently establish
                                  the scientific truth of its claim.
                                </div>

                                <ResultCard label="EXTRACTED EVIDENCE RECORDS">
                                  <p className="result-card-description">
                                    {evidenceFacts.length} evidence records were returned by
                                    the Analysis Agent.
                                  </p>
                                  <RawDataDisclosure
                                    data={evidenceFacts}
                                    label="Inspect extracted evidence records"
                                  />
                                </ResultCard>
                              </ResultSection>

                              <RawDataDisclosure
                                data={analysis}
                                label="Inspect complete Analysis Agent response"
                              />
                            </>
                          );
                        })()}

                        {/* SYNTHESIS RESULTS */}

                        {synthesis && (
                          <div className="workflow-section">
                            <div className="eyebrow">AGENT 05 / COMPARATIVE SYNTHESIS</div>
                            <h2>Cross-study findings</h2>

                            <div className="workflow-detail-card">
                              <pre>
                                {JSON.stringify(synthesis, null, 2)}
                              </pre>
                            </div>
                          </div>
                        )}

                        {/* VERIFICATION RESULTS */}

                        <div className="workflow-section">
                          <div className="eyebrow">AGENT 06 / VERIFICATION</div>
                          <h2>Citation and evidence verification</h2>

                          {verification ? (
                            <div className="workflow-detail-card">
                              <pre>
                                {JSON.stringify(verification, null, 2)}
                              </pre>
                            </div>
                          ) : (
                            <div className="workflow-not-started">
                              <span>○</span>
                              <div>
                                <strong>Verification not started</strong>
                                <p>
                                  The comparative synthesis stage did not
                                  complete, so evidence verification was
                                  not initiated.
                                </p>
                              </div>
                            </div>
                          )}
                        </div>

                        <div className="workflow-result-footer">
                          <span>
                            PROJECT #{workflowResult.project_id}
                          </span>
                          <span>
                            RESEARCH EXECUTION REPORT
                          </span>
                        </div>

                      </div>
                    );
                  })()}
                </>
              )}
            </section>
          )}

          {!["overview", "projects", "analysis"].includes(activeView) && (
            <section className="inner-page coming-soon">
              <div className="eyebrow">RESEARCHPILOT INTELLIGENCE SYSTEM</div>
              <h1>{activeNavigation?.label}<span>.</span></h1>
              <div className="coming-card">
                <div className="coming-icon">{activeNavigation?.icon}</div>
                <h2>This workspace is being developed.</h2>
                <p>
                  This section will connect to the existing research agents
                  and backend services in the next implementation phase.
                </p>
                <button
                  className="secondary-button"
                  onClick={() => setActiveView("overview")}
                >
                  ← Return to command center
                </button>
              </div>
            </section>
          )}
        </div>

        <footer className="main-footer">
          <span>RESEARCHPILOT AI <span className="footer-divider">/</span> AUTONOMOUS RESEARCH SYSTEM</span>
          <span>LOCAL INSTANCE <span className="footer-divider">•</span> 2026</span>
        </footer>
      </main>

      {showCreateForm && (
        <div
          className="modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) {
              setShowCreateForm(false);
            }
          }}
        >
          <div className="create-modal">
            <div className="modal-heading">
              <div>
                <div className="eyebrow">NEW INVESTIGATION</div>
                <h2>Create research project</h2>
              </div>
              <button
                className="modal-close"
                onClick={() => setShowCreateForm(false)}
              >
                ×
              </button>
            </div>

            <form onSubmit={createProject}>
              <label htmlFor="project-title">PROJECT NAME</label>
              <input
                id="project-title"
                value={title}
                onChange={(event) => setTitle(event.target.value)}
                placeholder="e.g. Intelligent workplace safety systems"
                minLength={3}
                maxLength={255}
                required
              />

              <label htmlFor="project-question">RESEARCH QUESTION</label>
              <textarea
                id="project-question"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="Describe the research problem you want the AI agents to investigate..."
                minLength={10}
                required
                rows={5}
              />

              <div className="modal-note">
                <span>✳</span>
                Your research question will guide the planning and discovery agents.
              </div>

              <div className="modal-actions">
                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => setShowCreateForm(false)}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="primary-button"
                  disabled={creating}
                >
                  {creating ? "Creating..." : "Create project →"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

function getStageStatus(stage) {
  if (!stage) return "not-started";

  const status = String(stage.status || "").toLowerCase();

  if (
    status === "completed" ||
    status === "success" ||
    status === "verified"
  ) {
    return "completed";
  }

  if (
    status === "failed" ||
    status === "error"
  ) {
    return "failed";
  }

  if (
    status === "no_verified_facts" ||
    status === "insufficient_papers" ||
    status === "partially_completed"
  ) {
    return "partial";
  }

  return "partial";
}

function formatStageStatus(status) {
  const labels = {
    completed: "COMPLETED",
    failed: "FAILED",
    partial: "PARTIAL",
    "not-started": "NOT STARTED",
  };

  return labels[status] || status.toUpperCase();
}

function WorkflowStage({
  number,
  name,
  description,
  stage,
}) {
  const status = getStageStatus(stage);

  return (
    <div className={`workflow-stage ${status}`}>
      <div className="workflow-stage-number">
        {String(number).padStart(2, "0")}
      </div>

      <div className="workflow-stage-content">
        <div className="workflow-stage-heading">
          <h3>{name}</h3>
          <span className={`workflow-status ${status}`}>
            {formatStageStatus(status)}
          </span>
        </div>

        <p>{description}</p>

        {stage?.message && (
          <div className="workflow-stage-message">
            {stage.message}
          </div>
        )}
      </div>

      <div className={`workflow-stage-indicator ${status}`} />
    </div>
  );
}

function WorkflowMetric({ label, value, note }) {
  return (
    <div className="workflow-metric">
      <span>{label}</span>
      <strong>{value ?? "—"}</strong>
      <small>{note}</small>
    </div>
  );
}


function ResultSection({ eyebrow, title, description, children }) {
  return (
    <section className="workflow-section result-section">
      <div className="eyebrow">{eyebrow}</div>
      <h2>{title}</h2>
      {description && <p className="result-section-description">{description}</p>}
      {children}
    </section>
  );
}

function ResultList({ items, emptyMessage = "No supported information was returned." }) {
  if (!Array.isArray(items) || items.length === 0) {
    return <div className="result-empty">{emptyMessage}</div>;
  }

  return (
    <div className="result-list">
      {items.map((item, index) => {
        const content =
          typeof item === "string"
            ? item
            : item?.claim || item?.text || item?.description || JSON.stringify(item);

        return (
          <div className="result-list-item" key={item?.id || index}>
            <span className="result-list-index">
              {String(index + 1).padStart(2, "0")}
            </span>
            <p>{content}</p>
          </div>
        );
      })}
    </div>
  );
}

function ResultCard({ label, children }) {
  return (
    <div className="result-card">
      <div className="eyebrow">{label}</div>
      {children}
    </div>
  );
}

function RawDataDisclosure({ data, label = "Inspect raw agent response" }) {
  if (!data) return null;

  return (
    <details className="result-raw-data">
      <summary>{label}</summary>
      <pre>{JSON.stringify(data, null, 2)}</pre>
    </details>
  );
}

function EvidenceQuality({ facts = [] }) {
  if (!Array.isArray(facts) || facts.length === 0) {
    return (
      <div className="result-empty">
        No evidence records are available.
      </div>
    );
  }

  const origins = facts.reduce((counts, fact) => {
    const origin = fact?.evidence_origin || "unclear";
    counts[origin] = (counts[origin] || 0) + 1;
    return counts;
  }, {});

  return (
    <div className="evidence-quality-grid">
      <ResultMetric label="Evidence records" value={facts.length} />
      <ResultMetric label="Current study" value={origins.current_study || 0} />
      <ResultMetric label="Previous study" value={origins.previous_study || 0} />
      <ResultMetric label="Unclear attribution" value={origins.unclear || 0} />
    </div>
  );
}

function ResultMetric({ label, value }) {
  return (
    <div className="result-mini-metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function Metric({ icon, label, value, note, accent }) {
  return (
    <div className="metric-card">
      <div className={`metric-icon ${accent}`}>{icon}</div>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-note">{note}</div>
      <div className={`metric-accent ${accent}`} />
    </div>
  );
}

function ProjectRow({ project, index, selected, onSelect, onDelete }) {
  return (
    <div className={`project-row ${selected ? "selected" : ""}`}>
      <div className="project-number">
        {String(index + 1).padStart(2, "0")}
      </div>
      <button className="project-row-main" onClick={onSelect}>
        <strong>{project.title}</strong>
        <span>{project.research_question}</span>
      </button>
      <span className={`project-status ${project.status}`}>
        {project.status?.toUpperCase()}
      </span>
      <button className="delete-button" onClick={onDelete} title="Delete project">
        ×
      </button>
    </div>
  );
}

function ProjectCard({ project, index, selected, onSelect, onDelete }) {
  return (
    <div className={`project-card ${selected ? "selected" : ""}`}>
      <div className="project-card-top">
        <span className="project-card-index">
          PROJECT / {String(index + 1).padStart(2, "0")}
        </span>
        <span className={`project-status ${project.status}`}>
          {project.status?.toUpperCase()}
        </span>
      </div>
      <div className="project-card-symbol">◈</div>
      <h3>{project.title}</h3>
      <p>{project.research_question}</p>
      <div className="project-card-bottom">
        <span>ID: #{project.id}</span>
        <div>
          <button className="text-action" onClick={onSelect}>
            {selected ? "Selected ✓" : "Open project →"}
          </button>
          <button className="delete-button" onClick={onDelete} title="Delete project">
            ×
          </button>
        </div>
      </div>
    </div>
  );
}

export default App;
