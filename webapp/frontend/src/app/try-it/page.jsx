"use client";

import React, { useEffect, useRef, useState } from "react";
import SkeletonCanvas from "../../components/SkeletonCanvas";
import { apiUrl, fetchJson } from "../../lib/api";
import { useI18n } from "../../lib/i18n";

export default function TryItPage() {
  const { t } = useI18n();
  const [models, setModels] = useState([]);
  const [selectedModels, setSelectedModels] = useState([]);
  const [tab, setTab] = useState("clip"); // "clip" | "upload" | "webcam"

  // Dataset clip input
  const [testClips, setTestClips] = useState([]);
  const [clipId, setClipId] = useState("");

  // Video upload input
  const [uploadFile, setUploadFile] = useState(null);
  const [saveForTesting, setSaveForTesting] = useState(false);

  // Webcam state
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [countdown, setCountdown] = useState(0);
  const [recording, setRecording] = useState(false);
  const [webcamBlobs, setWebcamBlobs] = useState([]);

  // Prediction state
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);

  useEffect(() => {
    Promise.all([
      fetchJson("/api/models"),
      fetchJson("/api/clips?split=test&limit=300"),
    ])
      .then(([mRes, cRes]) => {
        const list = mRes.models || [];
        setModels(list);
        const avail = list.filter((m) => m.status === "available").map((m) => m.name);
        if (avail.includes("spoter")) setSelectedModels(["spoter"]);
        else if (avail.length > 0) setSelectedModels([avail[0]]);

        const clips = cRes.clips || [];
        setTestClips(clips);
        if (clips.length > 0) setClipId(clips[0].clip_id);
      })
      .catch((err) => setError(err.message));

    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((tr) => tr.stop());
      }
    };
  }, []);

  useEffect(() => {
    if (!playing || !result) return;
    const id = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % result.num_frames_sampled);
    }, 150);
    return () => window.clearInterval(id);
  }, [playing, result]);

  const toggleModel = (name) => {
    setSelectedModels((prev) =>
      prev.includes(name) ? prev.filter((x) => x !== name) : [...prev, name]
    );
  };

  const startCamera = async () => {
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraOn(true);
    } catch (err) {
      setError(`Camera unavailable: ${err.message}`);
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraOn(false);
    setCountdown(0);
    setRecording(false);
  };

  const handleCountdownAndRecord = async () => {
    if (!cameraOn || !videoRef.current) return;
    setError("");
    setWebcamBlobs([]);

    for (let c = 3; c >= 1; c--) {
      setCountdown(c);
      await new Promise((r) => setTimeout(r, 1000));
    }
    setCountdown(0);
    setRecording(true);

    const canvas = document.createElement("canvas");
    canvas.width = 320;
    canvas.height = 320;
    const ctx = canvas.getContext("2d");

    const captured = [];
    const totalMs = 3000;
    const intervalMs = 150;
    const steps = Math.floor(totalMs / intervalMs);

    for (let i = 0; i < steps; i++) {
      const v = videoRef.current;
      if (!v || v.readyState < 2) break;
      // Center square crop from webcam feed
      const side = Math.min(v.videoWidth || 320, v.videoHeight || 320);
      const sx = Math.max(0, ((v.videoWidth || side) - side) / 2);
      const sy = Math.max(0, ((v.videoHeight || side) - side) / 2);
      ctx.drawImage(v, sx, sy, side, side, 0, 0, 320, 320);
      // Convert to JPEG blob
      // eslint-disable-next-line no-await-in-loop
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
      if (blob) captured.push(blob);
      // eslint-disable-next-line no-await-in-loop
      await new Promise((r) => setTimeout(r, intervalMs));
    }

    setRecording(false);
    // Uniformly sample 16 frames in the browser
    if (captured.length > 16) {
      const sampled = [];
      for (let i = 0; i < 16; i++) {
        const idx = Math.round((i * (captured.length - 1)) / 15);
        sampled.push(captured[idx]);
      }
      setWebcamBlobs(sampled);
    } else {
      setWebcamBlobs(captured);
    }
  };

  const runPrediction = async () => {
    setError("");
    if (selectedModels.length === 0) {
      setError("Select at least one available model.");
      return;
    }

    const fd = new FormData();
    selectedModels.forEach((m) => fd.append("models", m));
    fd.append("save_for_testing", saveForTesting ? "true" : "false");

    if (tab === "clip") {
      if (!clipId) {
        setError("Select a dataset test clip.");
        return;
      }
      fd.append("clip_id", clipId);
    } else if (tab === "upload") {
      if (!uploadFile) {
        setError("Choose a video file to upload.");
        return;
      }
      if (uploadFile.size > 50 * 1024 * 1024) {
        setError("Video exceeds 50 MB limit.");
        return;
      }
      fd.append("video", uploadFile);
    } else {
      if (webcamBlobs.length === 0) {
        setError("Record a 3-second webcam clip first.");
        return;
      }
      webcamBlobs.forEach((b, idx) => fd.append("webcam_frames", b, `webcam_${idx}.jpg`));
    }

    setLoading(true);
    setPlaying(false);
    setFrameIdx(0);
    try {
      const data = await fetchJson("/api/predict", { method: "POST", body: fd });
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      <div className="card">
        <h1 style={{ margin: 0, fontSize: "1.45rem" }}>{t("try_it.title")}</h1>
      </div>

      {error && <div className="alert error">{error}</div>}

      <div className="grid-2">
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
          <h2 style={{ margin: 0, fontSize: "1.05rem" }}>{t("try_it.select_models")}</h2>
          <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
            {models.map((m) => {
              const avail = m.status === "available";
              return (
                <label
                  key={m.name}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: "10px",
                    padding: "8px 10px",
                    borderRadius: "8px",
                    background: "var(--panel-alt)",
                    border: "1px solid var(--border)",
                    opacity: avail ? 1 : 0.55,
                  }}
                >
                  <span style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                    <input
                      type="checkbox"
                      disabled={!avail}
                      checked={selectedModels.includes(m.name)}
                      onChange={() => toggleModel(m.name)}
                    />
                    <span>
                      <strong>{m.display_name}</strong>
                      <div style={{ fontSize: "0.76rem", color: "var(--muted)" }}>
                        {avail
                          ? `Best val seed ${m.selected_seed} (epochs: ${m.epochs_run}/${m.max_epochs})`
                          : m.reason}
                      </div>
                    </span>
                  </span>
                  <span className={`pill ${avail ? "done" : "unavailable"}`}>{m.status}</span>
                </label>
              );
            })}
          </div>
        </div>

        <div className="card" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
            {[
              { id: "clip", label: t("try_it.tab_clip") },
              { id: "upload", label: t("try_it.tab_upload") },
              { id: "webcam", label: t("try_it.tab_webcam") },
            ].map((item) => (
              <button
                key={item.id}
                type="button"
                className={`btn ${tab === item.id ? "" : "secondary"}`}
                onClick={() => setTab(item.id)}
              >
                {item.label}
              </button>
            ))}
          </div>

          {tab === "clip" && (
            <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
              <label style={{ fontSize: "0.86rem", color: "var(--muted)" }}>
                {t("try_it.pick_clip")}
              </label>
              <select
                className="select"
                value={clipId}
                onChange={(e) => setClipId(e.target.value)}
              >
                {testClips.map((c) => (
                  <option key={c.clip_id} value={c.clip_id}>
                    {c.clip_id} — {c.gloss} (test)
                  </option>
                ))}
              </select>
            </div>
          )}

          {tab === "upload" && (
            <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
              <p style={{ margin: 0, fontSize: "0.84rem", color: "var(--muted)" }}>
                {t("try_it.upload_hint")}
              </p>
              <input
                type="file"
                accept=".mp4,.mov,.avi,.webm,.mkv,video/*"
                onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
              />
              <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "0.84rem" }}>
                <input
                  type="checkbox"
                  checked={saveForTesting}
                  onChange={(e) => setSaveForTesting(e.target.checked)}
                />
                {t("try_it.save_for_testing")}
              </label>
            </div>
          )}

          {tab === "webcam" && (
            <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
              <p style={{ margin: 0, fontSize: "0.84rem", color: "var(--muted)" }}>
                {t("try_it.guide_hint")}
              </p>
              <div style={{ position: "relative", width: "100%", maxWidth: "340px" }}>
                <video
                  ref={videoRef}
                  muted
                  playsInline
                  style={{
                    width: "100%",
                    borderRadius: "10px",
                    background: "#08101f",
                    border: "1px solid var(--border)",
                  }}
                />
                <div
                  style={{
                    position: "absolute",
                    inset: "10% 15%",
                    border: "2px dashed rgba(56, 189, 248, 0.8)",
                    borderRadius: "10px",
                    pointerEvents: "none",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                  }}
                >
                  {countdown > 0 && (
                    <span style={{ fontSize: "2.4rem", fontWeight: 800, color: "#38bdf8" }}>
                      {countdown}
                    </span>
                  )}
                  {recording && (
                    <span className="pill in_progress">REC 3s...</span>
                  )}
                </div>
              </div>

              <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                {!cameraOn ? (
                  <button type="button" className="btn secondary" onClick={startCamera}>
                    {t("try_it.start_camera")}
                  </button>
                ) : (
                  <>
                    <button
                      type="button"
                      className="btn"
                      disabled={countdown > 0 || recording}
                      onClick={handleCountdownAndRecord}
                    >
                      {t("try_it.record_3s")}
                    </button>
                    <button type="button" className="btn secondary" onClick={stopCamera}>
                      {t("try_it.stop_camera")}
                    </button>
                  </>
                )}
              </div>

              {webcamBlobs.length > 0 && (
                <div style={{ fontSize: "0.82rem", color: "var(--green)" }}>
                  Sampled {webcamBlobs.length} frames ready for prediction.
                </div>
              )}

              <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "0.84rem" }}>
                <input
                  type="checkbox"
                  checked={saveForTesting}
                  onChange={(e) => setSaveForTesting(e.target.checked)}
                />
                {t("try_it.save_for_testing")}
              </label>
            </div>
          )}

          <div style={{ marginTop: "auto" }}>
            <button type="button" className="btn" disabled={loading} onClick={runPrediction}>
              {loading ? t("try_it.running") : t("try_it.run_predict")}
            </button>
          </div>
        </div>
      </div>

      {result && (
        <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
          {result.warnings.length > 0 && (
            <div className="alert warn">
              <strong>{t("try_it.warnings_heading")}:</strong>
              <ul style={{ margin: "6px 0 0 0", paddingLeft: "18px" }}>
                {result.warnings.map((w) => (
                  <li key={w}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px", marginBottom: "12px" }}>
              <h2 style={{ margin: 0, fontSize: "1.1rem" }}>{t("try_it.predictions_heading")}</h2>
              {result.ground_truth_gloss && (
                <span className="pill accent">
                  {t("try_it.ground_truth")}: {result.ground_truth_gloss}
                </span>
              )}
            </div>

            <div className="grid-3">
              {result.predictions.map((p) => (
                <div
                  key={p.model}
                  style={{
                    background: "var(--panel-alt)",
                    border: "1px solid var(--border)",
                    borderRadius: "10px",
                    padding: "12px",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
                    <strong>{p.model}</strong>
                    <span className="pill accent">
                      seed {p.selected_seed} · {p.latency_ms.toFixed(1)} ms
                    </span>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                    {p.top5.map((item, idx) => (
                      <div key={item.class_id}>
                        <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.84rem" }}>
                          <span>
                            {idx + 1}. <strong>{item.gloss}</strong>
                          </span>
                          <span>{(item.confidence * 100).toFixed(1)}%</span>
                        </div>
                        <div className="conf-bar-bg">
                          <div
                            className="conf-bar-fill"
                            style={{ width: `${Math.min(100, item.confidence * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <h2 style={{ margin: "0 0 12px 0", fontSize: "1.05rem" }}>{t("try_it.skeleton_heading")}</h2>
            <div className="grid-2">
              <div>
                <SkeletonCanvas
                  frameSrc={apiUrl(result.frames_data_urls[frameIdx])}
                  landmarksFrame={result.landmarks_raw?.[frameIdx]}
                  poseConnections={result.pose_connections}
                  handConnections={result.hand_connections}
                  showOverlay={showOverlay}
                  width={320}
                  height={320}
                />
                <div style={{ display: "flex", gap: "10px", marginTop: "10px", alignItems: "center" }}>
                  <button type="button" className="btn" onClick={() => setPlaying((p) => !p)}>
                    {playing ? t("dataset.pause") : t("dataset.play")}
                  </button>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "0.86rem" }}>
                    <input
                      type="checkbox"
                      checked={showOverlay}
                      onChange={(e) => setShowOverlay(e.target.checked)}
                    />
                    {t("dataset.show_landmarks")}
                  </label>
                  <span style={{ color: "var(--muted)", fontSize: "0.82rem" }}>
                    Frame {frameIdx + 1} / {result.num_frames_sampled}
                  </span>
                </div>
              </div>

              <div>
                <table>
                  <tbody>
                    <tr><th>Source</th><td>{result.input_source}</td></tr>
                    <tr><th>Landmarks Version</th><td>{result.landmarks_version}</td></tr>
                    <tr><th>Nose Detection</th><td>{(result.detection.nose_rate * 100).toFixed(1)}%</td></tr>
                    <tr><th>Both Shoulders</th><td>{(result.detection.both_shoulders_rate * 100).toFixed(1)}%</td></tr>
                    <tr><th>Left Hand</th><td>{(result.detection.left_hand_rate * 100).toFixed(1)}%</td></tr>
                    <tr><th>Right Hand</th><td>{(result.detection.right_hand_rate * 100).toFixed(1)}%</td></tr>
                    <tr><th>Either Hand</th><td>{(result.detection.either_hand_rate * 100).toFixed(1)}%</td></tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
