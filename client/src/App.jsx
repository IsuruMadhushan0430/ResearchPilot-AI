
import { useEffect, useState } from "react";
import "./App.css";

function App() {
  const [backendStatus, setBackendStatus] = useState("Checking...");

  useEffect(() => {
    fetch("http://127.0.0.1:8000/health")
      .then((response) => {
        if (!response.ok) {
          throw new Error("Backend unavailable");
        }
        return response.json();
      })
      .then(() => setBackendStatus("Connected"))
      .catch(() => setBackendStatus("Disconnected"));
  }, []);

  return (
    <div className="app">
      <header className="navbar">
        <h2>ResearchPilot <span>AI</span></h2>
        <div className="backend-status">
          <span className={backendStatus === "Connected" ? "online" : "offline"} />
          Backend: {backendStatus}
        </div>
      </header>

      <main className="main-content">
        <p className="eyebrow">AUTONOMOUS RESEARCH ASSISTANT</p>

        <h1>Turn research questions into<br />
          <span>evidence-backed knowledge.</span>
        </h1>

        <p className="description">
          Discover academic papers, analyse research findings,
          identify research gaps and generate literature reviews
          with a team of AI research agents.
        </p>

        <section className="research-card">
          <label htmlFor="research-question">Your research question</label>
          <textarea
            id="research-question"
            placeholder="Example: How can deep learning improve real-time workplace safety monitoring?"
          />
          <button disabled>Start Research (Coming Soon)</button>
          <small>Research workflow will be connected in a later development step.</small>
        </section>

        <section className="agents-section">
          <h2>Our Research Agents</h2>
          <div className="agent-grid">
            {[
              "Planning Agent",
              "Discovery Agent",
              "Retrieval Agent",
              "Analysis Agent",
              "Synthesis Agent",
              "Verification Agent",
            ].map((agent) => (
              <div className="agent-card" key={agent}>
                <span>✦</span>
                <h3>{agent}</h3>
                <p>Ready for development</p>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
