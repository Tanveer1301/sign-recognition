"use client";

import React, { useEffect, useMemo, useState } from "react";
import { apiUrl, fetchJson } from "../../lib/api";
import { useI18n } from "../../lib/i18n";

export default function ResultsPage() {
  const { t } = useI18n();
  const [summary, setSummary] = useState(null);
  const [perClass, setPerClass] = useState(null);
  const [reports, setReports] = useState(null);
  const [selectedModel, setSelectedModel] = useState("spoter");
  const [showAllSeeds, setShowAllSeeds] = useState(false);
  const [sortCol, setSortCol] = useState("top1_mean");
  const [sortAsc, setSortAsc] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      fetchJson("/api/results/summary"),
      fetchJson("/api/results/reports"),
    ])
      .then(([sumRes, repRes]) => {
        setSummary(sumRes);
        setReports(repRes);
        const firstModel = sumRes.aggregated?.[0]?.model || "spoter";
        setSelectedModel(firstModel);
      })
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    if (!selectedModel) return;
    fetchJson(`/api/results/per_class?model=${encodeURIComponent(selectedModel)}`)
      .then((res) => setPerClass(res))
      .catch(() => setPerClass(null));
  }, [selectedModel]);

  const sortedAggregated = useMemo(() => {
    if (!summary?.aggregated) return [];
    const copy = [...summary.aggregated];
    copy.sort((a, b) => {
      const va = a[sortCol];
      const vb = b[sortCol];
      if (typeof va === "string") return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      return sortAsc ? va - vb : vb - va;
    });
    return copy;
  }, [summary, sortCol, sortAsc]);

  const handleSort = (col) => {
    if (sortCol === col) setSortAsc((p) => !p);
    else {
      setSortCol(col);
      setSortAsc(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      <div className="card">
        <h1 style={{ margin: 0, fontSize: "1.45rem" }}>{t("results.title")}</h1>
      </div>

      {error && <div className="alert error">{error}</div>}

      {summary && (
        <>
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px", marginBottom: "12px" }}>
              <h2 style={{ margin: 0, fontSize: "1.1rem" }}>{t("results.comparison_table")}</h2>
              <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "0.86rem" }}>
                <input
                  type="checkbox"
                  checked={showAllSeeds}
                  onChange={(e) => setShowAllSeeds(e.target.checked)}
                />
                {t("results.show_all_seeds")}
              </label>
            </div>

            {sortedAggregated.length === 0 ? (
              <div className="alert warn">No evaluation results found in results/summary.csv yet.</div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th className="sortable" onClick={() => handleSort("model")}>Model</th>
                      <th>Landmarks</th>
                      <th>Seeds</th>
                      <th className="sortable" onClick={() => handleSort("top1_mean")}>Top-1</th>
                      <th className="sortable" onClick={() => handleSort("top5_mean")}>Top-5</th>
                      <th className="sortable" onClick={() => handleSort("macro_f1_mean")}>Macro-F1</th>
                      <th className="sortable" onClick={() => handleSort("params_M")}>Params (M)</th>
                      <th className="sortable" onClick={() => handleSort("latency_ms_mean")}>Latency (ms)</th>
                      <th className="sortable" onClick={() => handleSort("sec_per_epoch_mean")}>Sec/Epoch</th>
                      <th>Device</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sortedAggregated.map((r) => (
                      <tr key={`${r.model}-${r.landmarks_version}`}>
                        <td><strong>{r.model}</strong></td>
                        <td><span className="pill accent">{r.landmarks_version}</span></td>
                        <td>{r.seeds.join(", ")}</td>
                        <td>
                          {r.top1_mean.toFixed(4)}
                          {r.seeds.length > 1 ? ` ± ${r.top1_std.toFixed(4)}` : ""}
                        </td>
                        <td>
                          {r.top5_mean.toFixed(4)}
                          {r.seeds.length > 1 ? ` ± ${r.top5_std.toFixed(4)}` : ""}
                        </td>
                        <td>
                          {r.macro_f1_mean.toFixed(4)}
                          {r.seeds.length > 1 ? ` ± ${r.macro_f1_std.toFixed(4)}` : ""}
                        </td>
                        <td>{r.params_M.toFixed(3)}</td>
                        <td>{r.latency_ms_mean.toFixed(2)}</td>
                        <td>{r.sec_per_epoch_mean.toFixed(2)}</td>
                        <td>{r.device}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {showAllSeeds && summary.raw_rows.length > 0 && (
              <div className="table-wrap" style={{ marginTop: "14px" }}>
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Seed</th>
                      <th>Top-1</th>
                      <th>Top-5</th>
                      <th>Macro-F1</th>
                      <th>Latency (ms)</th>
                      <th>Train (min)</th>
                      <th>Epochs</th>
                    </tr>
                  </thead>
                  <tbody>
                    {summary.raw_rows.map((r) => (
                      <tr key={`${r.model}-${r.seed}-${r.landmarks_version}`}>
                        <td>{r.model}</td>
                        <td>{r.seed}</td>
                        <td>{r.top1.toFixed(4)}</td>
                        <td>{r.top5.toFixed(4)}</td>
                        <td>{r.macro_f1.toFixed(4)}</td>
                        <td>{r.latency_ms.toFixed(2)}</td>
                        <td>{r.train_time_min.toFixed(2)}</td>
                        <td>{r.epochs_run}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {summary.missing_models.length > 0 && (
            <div className="card">
              <h2 style={{ margin: "0 0 10px 0", fontSize: "1.05rem" }}>{t("results.unavailable_models")}</h2>
              <div className="grid-3">
                {summary.missing_models.map((m) => (
                  <div
                    key={m.model}
                    style={{
                      padding: "10px 12px",
                      background: "var(--panel-alt)",
                      borderRadius: "8px",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong>{m.model}</strong>
                      <span className="pill unavailable">{m.status}</span>
                    </div>
                    <p style={{ margin: "6px 0 0 0", fontSize: "0.8rem", color: "var(--muted)" }}>
                      {m.reason}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {Object.keys(summary.version_comparison || {}).length > 1 && (
            <div className="card">
              <h2 style={{ margin: "0 0 10px 0", fontSize: "1.05rem" }}>{t("results.version_compare")}</h2>
              <div className="grid-2">
                {Object.entries(summary.version_comparison).map(([ver, rows]) => (
                  <div key={ver} className="table-wrap">
                    <h3>Landmarks {ver}</h3>
                    <table>
                      <thead>
                        <tr><th>Model</th><th>Top-1</th><th>Top-5</th><th>Macro-F1</th></tr>
                      </thead>
                      <tbody>
                        {rows.map((r) => (
                          <tr key={r.model}>
                            <td>{r.model}</td>
                            <td>{r.top1_mean.toFixed(4)}</td>
                            <td>{r.top5_mean.toFixed(4)}</td>
                            <td>{r.macro_f1_mean.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}

      {perClass && (
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "10px", marginBottom: "10px" }}>
            <h2 style={{ margin: 0, fontSize: "1.05rem" }}>{t("results.per_class_title")}</h2>
            <select
              className="select"
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
            >
              {perClass.available_models.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </div>
          <div className="table-wrap" style={{ maxHeight: "360px", overflowY: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th>Gloss</th>
                  <th>Support</th>
                  <th>Accuracy</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1</th>
                </tr>
              </thead>
              <tbody>
                {perClass.rows.map((r) => (
                  <tr key={r.class_id}>
                    <td><strong>{r.gloss}</strong></td>
                    <td>{r.support}</td>
                    <td>{r.accuracy.toFixed(4)}</td>
                    <td>{r.precision.toFixed(4)}</td>
                    <td>{r.recall.toFixed(4)}</td>
                    <td>{r.f1.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {reports && (
        <>
          {reports.artifacts.length > 0 && (
            <div className="card">
              <h2 style={{ margin: "0 0 12px 0", fontSize: "1.05rem" }}>{t("results.plots_title")}</h2>
              <div className="grid-2">
                {reports.artifacts.map((fname) => (
                  <div key={fname} style={{ background: "var(--bg)", padding: "10px", borderRadius: "8px", border: "1px solid var(--border)" }}>
                    <div style={{ fontSize: "0.82rem", color: "var(--muted)", marginBottom: "6px" }}>{fname}</div>
                    <img
                      src={apiUrl(`/api/results/artifact/${fname}`)}
                      alt={fname}
                      style={{ width: "100%", borderRadius: "6px" }}
                    />
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="grid-2">
            <div className="card">
              <h2 style={{ margin: "0 0 10px 0", fontSize: "1.05rem" }}>comparison.md</h2>
              <pre className="markdown-box">{reports.comparison_md}</pre>
            </div>
            <div className="card">
              <h2 style={{ margin: "0 0 10px 0", fontSize: "1.05rem" }}>data_report.md</h2>
              <pre className="markdown-box">{reports.data_report_md}</pre>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
