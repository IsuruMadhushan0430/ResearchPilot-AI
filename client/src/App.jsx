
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
                          onSelect={() => setSelectedProject(project)}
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
                      onSelect={() => setSelectedProject(project)}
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

          {!["overview", "projects"].includes(activeView) && (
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
