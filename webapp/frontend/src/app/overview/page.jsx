"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { fetchJson } from "../../lib/api";
import { useI18n } from "../../lib/i18n";

export default function OverviewPage() {
  const { t } = useI18n();
  const [status, setStatus] = useState(null);
  const [models, setModels] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([fetchJson("/api/status"), fetchJson("/api/models")])
      .then(([st, md]) => {
        setStatus(st);
        setModels(md.models || []);
      })
      .catch((err) => setError(err.message));
  }, []);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      <div className="card">
        <h1 style={{ margin: "0 0 6px 0", fontSize: "1.45rem" }}>{t("overview.title")}</h1>
        <p style={{ margin: 0, color: "var(--muted)", fontSize: "0.92rem" }}>
          {t("overview.description")}
        </p>
      </div>

      {error && <div className="alert error">{error}</div>}

      {status && (
        <>
          <div className="grid-4">
            <div className="card">
              <div style={{ color: "var(--muted)", fontSize: "0.8rem" }}>{t("overview.classes")}</div>
              <div style={{ fontSize: "1.65rem", fontWeight: 700 }}>{status.num_classes}</div>
            </div>
            <div className="card">
              <div style={{ color: "var(--muted)", fontSize: "0.8rem" }}>{t("overview.clips")}</div>
              <div style={{ fontSize: "1.65rem", fontWeight: 700 }}>{status.total_clips}</div>
            </div>
            <div className="card">
              <div style={{ color: "var(--muted)", fontSize: "0.8rem" }}>{t("overview.device")}</div>
              <div style={{ fontSize: "1.65rem", fontWeight: 700, textTransform: "uppercase" }}>
                {status.environment.device}
              </div>
            </div>
            <div className="card">
              <div style={{ color: "var(--muted)", fontSize: "0.8rem" }}>{t("overview.landmarks_version")}</div>
              <div style={{ fontSize: "1.65rem", fontWeight: 700, color: "var(--accent)" }}>
                {status.landmarks_version}
              </div>
            </div>
          </div>

          <div className="card">
            <h2 style={{ margin: "0 0 12px 0", fontSize: "1.1rem" }}>{t("pipeline.heading")}</h2>
            <div className="pipeline-row">
              {status.stages.map((st) => (
                <div key={st.id} className="pipeline-step">
                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", gap: "6px", alignItems: "center", marginBottom: "6px" }}>
                      <strong style={{ fontSize: "0.88rem" }}>{t(st.title_key)}</strong>
                    </div>
                    <span className={`pill ${st.status}`}>{t(`status.${st.status}`)}</span>
                    <p style={{ fontSize: "0.78rem", color: "var(--muted)", margin: "8px 0 0 0" }}>
                      {st.detail}
                    </p>
                  </div>
                  <div style={{ fontSize: "0.74rem", color: "var(--muted)" }}>
                    {st.planned_api && <div style={{ fontFamily: "monospace" }}>{st.planned_api}</div>}
                    {st.route && !st.stub && (
                      <Link href={st.route.endsWith("/") ? st.route : `${st.route}/`} style={{ color: "var(--accent)", display: "inline-block", marginTop: "4px" }}>
                        Open →
                      </Link>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h2 style={{ margin: "0 0 12px 0", fontSize: "1.1rem" }}>{t("overview.models_heading")}</h2>
              <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                {models.map((m) => (
                  <div
                    key={m.name}
                    style={{
                      padding: "10px 12px",
                      background: "var(--panel-alt)",
                      borderRadius: "8px",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                      <strong>{m.display_name}</strong>
                      <span className={`pill ${m.status === "available" ? "done" : "unavailable"}`}>
                        {m.status}
                      </span>
                    </div>
                    <div style={{ fontSize: "0.8rem", color: "var(--muted)", marginTop: "4px" }}>
                      {m.status === "available" ? (
                        <>
                          Modality: <code>{m.modality}</code> · Best Val Seed:{" "}
                          <code>{m.selected_seed}</code> (val top-1:{" "}
                          <code>{m.best_val_top1}</code>, epochs:{" "}
                          <code>{m.epochs_run}/{m.max_epochs}</code>)
                          {m.reason && <div style={{ color: "var(--amber)", marginTop: "4px" }}>{m.reason}</div>}
                        </>
                      ) : (
                        <span>{m.reason}</span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="card">
              <h2 style={{ margin: "0 0 12px 0", fontSize: "1.1rem" }}>{t("overview.env_heading")}</h2>
              <div className="table-wrap">
                <table>
                  <tbody>
                    <tr><th>OS</th><td>{status.environment.os}</td></tr>
                    <tr><th>Chip</th><td>{status.environment.chip}</td></tr>
                    <tr><th>Python</th><td>{status.environment.python}</td></tr>
                    <tr><th>PyTorch</th><td>{status.environment.torch} (device: {status.environment.device})</td></tr>
                    <tr><th>torchvision</th><td>{status.environment.torchvision}</td></tr>
                    <tr><th>MediaPipe</th><td>{status.environment.mediapipe}</td></tr>
                    <tr><th>FastAPI / Uvicorn</th><td>{status.environment.fastapi} / {status.environment.uvicorn}</td></tr>
                    <tr><th>Landmarks Version</th><td>{status.environment.landmarks_version}</td></tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
