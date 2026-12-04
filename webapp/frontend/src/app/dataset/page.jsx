"use client";

import React, { useEffect, useMemo, useState } from "react";
import ChartCanvas from "../../components/ChartCanvas";
import SkeletonCanvas from "../../components/SkeletonCanvas";
import { apiUrl, fetchJson } from "../../lib/api";
import { useI18n } from "../../lib/i18n";

export default function DatasetExplorerPage() {
  const { t } = useI18n();
  const [glosses, setGlosses] = useState([]);
  const [search, setSearch] = useState("");
  const [splitFilter, setSplitFilter] = useState("");
  const [selectedGloss, setSelectedGloss] = useState("");
  const [clips, setClips] = useState([]);
  const [selectedClipId, setSelectedClipId] = useState("");
  const [clipFrames, setClipFrames] = useState(null);
  const [clipLandmarks, setClipLandmarks] = useState(null);
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [dataReport, setDataReport] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([fetchJson("/api/glosses"), fetchJson("/api/data/report")])
      .then(([gRes, rRes]) => {
        const list = gRes.glosses || [];
        setGlosses(list);
        setDataReport(rRes);
        if (list.length > 0) setSelectedGloss(list[0].gloss);
      })
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    if (!selectedGloss) return;
    const params = new URLSearchParams({ gloss: selectedGloss, limit: "200" });
    if (splitFilter) params.set("split", splitFilter);
    fetchJson(`/api/clips?${params.toString()}`)
      .then((res) => {
        const list = res.clips || [];
        setClips(list);
        if (list.length > 0) setSelectedClipId(list[0].clip_id);
        else {
          setSelectedClipId("");
          setClipFrames(null);
          setClipLandmarks(null);
        }
      })
      .catch((err) => setError(err.message));
  }, [selectedGloss, splitFilter]);

  useEffect(() => {
    if (!selectedClipId) return;
    setPlaying(false);
    setFrameIdx(0);
    Promise.all([
      fetchJson(`/api/clip/${selectedClipId}/frames`),
      fetchJson(`/api/clip/${selectedClipId}/landmarks`),
    ])
      .then(([fr, lm]) => {
        setClipFrames(fr);
        setClipLandmarks(lm);
      })
      .catch((err) => setError(err.message));
  }, [selectedClipId]);

  useEffect(() => {
    if (!playing || !clipFrames) return;
    const id = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % clipFrames.num_frames);
    }, 140);
    return () => window.clearInterval(id);
  }, [playing, clipFrames]);

  const filteredGlosses = useMemo(() => {
    const q = search.trim().toLowerCase();
    return q ? glosses.filter((g) => g.gloss.toLowerCase().includes(q)) : glosses;
  }, [glosses, search]);

  const splitChartConfig = useMemo(() => {
    if (!dataReport || !dataReport.split_counts) return null;
    const sc = dataReport.split_counts;
    return {
      type: "bar",
      data: {
        labels: ["train", "val", "test"],
        datasets: [
          {
            label: "Clips per Split",
            data: [sc.train || 0, sc.val || 0, sc.test || 0],
            backgroundColor: ["#38bdf8", "#22c55e", "#f59e0b"],
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
          y: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        },
      },
    };
  }, [dataReport]);

  const handChartConfig = useMemo(() => {
    if (!dataReport || !dataReport.landmark_summary) return null;
    const ls = dataReport.landmark_summary;
    const splits = ["train", "val", "test"].filter((s) => ls[s]);
    if (splits.length === 0) return null;
    return {
      type: "bar",
      data: {
        labels: splits,
        datasets: [
          { label: "Both Shoulders %", data: splits.map((s) => ls[s].both_shoulders), backgroundColor: "#38bdf8" },
          { label: "Left Hand %", data: splits.map((s) => ls[s].left_hand), backgroundColor: "#22c55e" },
          { label: "Right Hand %", data: splits.map((s) => ls[s].right_hand), backgroundColor: "#f97316" },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: "#e2e8f0" } } },
        scales: {
          x: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
          y: { min: 0, max: 100, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        },
      },
    };
  }, [dataReport]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      <div className="card">
        <h1 style={{ margin: 0, fontSize: "1.45rem" }}>{t("dataset.title")}</h1>
      </div>

      {error && <div className="alert error">{error}</div>}

      <div className="grid-2" style={{ gridTemplateColumns: "340px 1fr" }}>
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: "10px", maxHeight: "720px" }}>
          <input
            className="input"
            placeholder={t("dataset.search_gloss")}
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <select
            className="select"
            value={splitFilter}
            onChange={(e) => setSplitFilter(e.target.value)}
          >
            <option value="">{t("dataset.all_splits")}</option>
            <option value="train">train</option>
            <option value="val">val</option>
            <option value="test">test</option>
          </select>

          <div style={{ overflowY: "auto", flex: 1 }}>
            <table>
              <thead>
                <tr>
                  <th>Gloss</th>
                  <th>Tr</th>
                  <th>Va</th>
                  <th>Te</th>
                </tr>
              </thead>
              <tbody>
                {filteredGlosses.map((g) => (
                  <tr
                    key={g.gloss}
                    onClick={() => setSelectedGloss(g.gloss)}
                    style={{
                      cursor: "pointer",
                      background: selectedGloss === g.gloss ? "var(--accent-soft)" : "transparent",
                    }}
                  >
                    <td><strong>{g.gloss}</strong></td>
                    <td>{g.train}</td>
                    <td>{g.val}</td>
                    <td>{g.test}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card" style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "10px", alignItems: "center", justifyContent: "space-between" }}>
            <h2 style={{ margin: 0, fontSize: "1.1rem" }}>
              {t("dataset.clip_viewer")} — <span style={{ color: "var(--accent)" }}>{selectedGloss}</span>
            </h2>
            <select
              className="select"
              value={selectedClipId}
              onChange={(e) => setSelectedClipId(e.target.value)}
            >
              {clips.map((c) => (
                <option key={c.clip_id} value={c.clip_id}>
                  {c.clip_id} ({c.split})
                </option>
              ))}
            </select>
          </div>

          {clipFrames && (
            <>
              <div className="grid-2">
                <div>
                  <SkeletonCanvas
                    frameSrc={clipFrames.frame_urls[frameIdx]}
                    landmarksFrame={clipLandmarks?.landmarks_raw?.[frameIdx]}
                    poseConnections={clipLandmarks?.pose_connections || []}
                    handConnections={clipLandmarks?.hand_connections || []}
                    showOverlay={showOverlay}
                    width={320}
                    height={320}
                  />
                  <div style={{ display: "flex", gap: "10px", marginTop: "10px", alignItems: "center", flexWrap: "wrap" }}>
                    <button type="button" className="btn" onClick={() => setPlaying((p) => !p)}>
                      {playing ? t("dataset.pause") : t("dataset.play")}
                    </button>
                    <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "0.88rem" }}>
                      <input
                        type="checkbox"
                        checked={showOverlay}
                        onChange={(e) => setShowOverlay(e.target.checked)}
                      />
                      {t("dataset.show_landmarks")}
                    </label>
                    <span style={{ color: "var(--muted)", fontSize: "0.82rem" }}>
                      Frame {frameIdx + 1} / {clipFrames.num_frames}
                    </span>
                  </div>
                </div>

                {clipLandmarks && (
                  <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                    <h3 style={{ margin: 0, fontSize: "0.95rem" }}>{t("dataset.hand_rates_clip")}</h3>
                    <table>
                      <tbody>
                        <tr><th>Split</th><td>{clipLandmarks.split}</td></tr>
                        <tr><th>Nose Detection</th><td>{(clipLandmarks.detection.nose_rate * 100).toFixed(1)}%</td></tr>
                        <tr><th>Both Shoulders</th><td>{(clipLandmarks.detection.both_shoulders_rate * 100).toFixed(1)}%</td></tr>
                        <tr><th>Left Hand</th><td>{(clipLandmarks.detection.left_hand_rate * 100).toFixed(1)}%</td></tr>
                        <tr><th>Right Hand</th><td>{(clipLandmarks.detection.right_hand_rate * 100).toFixed(1)}%</td></tr>
                        <tr><th>Either Hand</th><td>{(clipLandmarks.detection.either_hand_rate * 100).toFixed(1)}%</td></tr>
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="filmstrip">
                {clipFrames.frame_urls.map((url, idx) => (
                  <img
                    key={url}
                    src={apiUrl(url)}
                    alt={`Frame ${idx + 1}`}
                    className={idx === frameIdx ? "active" : ""}
                    onClick={() => {
                      setPlaying(false);
                      setFrameIdx(idx);
                    }}
                  />
                ))}
              </div>
            </>
          )}
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2 style={{ margin: "0 0 12px 0", fontSize: "1.05rem" }}>{t("dataset.split_chart")}</h2>
          {splitChartConfig && <ChartCanvas config={splitChartConfig} height={240} />}
        </div>
        <div className="card">
          <h2 style={{ margin: "0 0 12px 0", fontSize: "1.05rem" }}>MediaPipe Detection Rates (%)</h2>
          {handChartConfig && <ChartCanvas config={handChartConfig} height={240} />}
        </div>
      </div>

      {dataReport && (
        <div className="card">
          <h2 style={{ margin: "0 0 10px 0", fontSize: "1.05rem" }}>{t("dataset.report_highlights")}</h2>
          <pre className="markdown-box">{dataReport.markdown}</pre>
        </div>
      )}
    </div>
  );
}
