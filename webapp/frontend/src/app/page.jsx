"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import SkeletonCanvas from "../components/SkeletonCanvas";
import { apiUrl, fetchJson } from "../lib/api";
import { useI18n } from "../lib/i18n";

export default function LiveSignPromptPage() {
  const { t } = useI18n();

  // Models & benchmark accuracy metadata
  const [models, setModels] = useState([]);
  const [activeModel, setActiveModel] = useState("spoter");
  const [summaryData, setSummaryData] = useState(null);
  const [testClips, setTestClips] = useState([]);
  const [simClipId, setSimClipId] = useState("");

  // Camera & capture state
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const autoLoopRef = useRef(false);
  const [cameraOn, setCameraOn] = useState(false);
  const [autoRunning, setAutoRunning] = useState(false);
  const [phase, setPhase] = useState("idle"); // idle | countdown | capturing | detecting
  const [countdown, setCountdown] = useState(0);
  const [captureProgress, setCaptureProgress] = useState(0);
  const [windowSec, setWindowSec] = useState(2.5);
  const [confThreshold, setConfThreshold] = useState(0.15);

  // Prompt sequence state
  const [promptTokens, setPromptTokens] = useState([]); // [{ id, gloss, confidence, source }]
  const [manualText, setManualText] = useState("");
  const [copied, setCopied] = useState(false);

  // Latest prediction telemetry
  const [latestResult, setLatestResult] = useState(null);
  const [previewFrameIdx, setPreviewFrameIdx] = useState(0);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      fetchJson("/api/models"),
      fetchJson("/api/results/summary"),
      fetchJson("/api/clips?split=test&limit=300"),
    ])
      .then(([mRes, sRes, cRes]) => {
        const list = mRes.models || [];
        setModels(list);
        const avail = list.filter((m) => m.status === "available").map((m) => m.name);
        if (avail.includes("spoter")) setActiveModel("spoter");
        else if (avail.length > 0) setActiveModel(avail[0]);

        setSummaryData(sRes);
        const clips = cRes.clips || [];
        setTestClips(clips);
        if (clips.length > 0) setSimClipId(clips[0].clip_id);
      })
      .catch((err) => setError(err.message));

    return () => {
      autoLoopRef.current = false;
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((tr) => tr.stop());
      }
    };
  }, []);

  // Animate the compact 16-frame skeleton preview in the side panel
  useEffect(() => {
    if (!latestResult || !latestResult.num_frames_sampled) return;
    const id = window.setInterval(() => {
      setPreviewFrameIdx((p) => (p + 1) % latestResult.num_frames_sampled);
    }, 160);
    return () => window.clearInterval(id);
  }, [latestResult]);

  // Sync editable text box whenever tokens change
  useEffect(() => {
    setManualText(promptTokens.map((tok) => tok.gloss).join(" "));
  }, [promptTokens]);

  const activeModelMeta = useMemo(
    () => models.find((m) => m.name === activeModel) || null,
    [models, activeModel]
  );

  const activeBenchmark = useMemo(() => {
    if (!summaryData?.aggregated) return null;
    return summaryData.aggregated.find((r) => r.model === activeModel) || null;
  }, [summaryData, activeModel]);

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
      setError(`Camera error: ${err.message}`);
    }
  };

  const stopCamera = () => {
    autoLoopRef.current = false;
    setAutoRunning(false);
    setPhase("idle");
    setCountdown(0);
    setCaptureProgress(0);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraOn(false);
  };

  const capture16Frames = useCallback(async (durationSeconds) => {
    const v = videoRef.current;
    if (!v || v.readyState < 2) {
      throw new Error("Camera feed is not ready yet.");
    }
    const canvas = document.createElement("canvas");
    canvas.width = 320;
    canvas.height = 320;
    const ctx = canvas.getContext("2d");

    const numFrames = 16;
    const intervalMs = Math.max(80, Math.round((durationSeconds * 1000) / numFrames));
    const blobs = [];

    setPhase("capturing");
    for (let i = 0; i < numFrames; i++) {
      if (!streamRef.current) break;
      const side = Math.min(v.videoWidth || 320, v.videoHeight || 320);
      const sx = Math.max(0, ((v.videoWidth || side) - side) / 2);
      const sy = Math.max(0, ((v.videoHeight || side) - side) / 2);
      ctx.drawImage(v, sx, sy, side, side, 0, 0, 320, 320);
      // eslint-disable-next-line no-await-in-loop
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.84));
      if (blob) blobs.push(blob);
      setCaptureProgress(Math.round(((i + 1) / numFrames) * 100));
      if (i < numFrames - 1) {
        // eslint-disable-next-line no-await-in-loop
        await new Promise((r) => setTimeout(r, intervalMs));
      }
    }
    return blobs;
  }, []);

  const submitWebcamBlobs = useCallback(
    async (blobs, enforceThreshold) => {
      if (!blobs || blobs.length === 0) return;
      setPhase("detecting");
      const fd = new FormData();
      fd.append("models", activeModel);
      fd.append("save_for_testing", "false");
      blobs.forEach((b, idx) => fd.append("webcam_frames", b, `live_${idx}.jpg`));

      const data = await fetchJson("/api/predict", { method: "POST", body: fd });
      setLatestResult(data);
      setPreviewFrameIdx(0);

      const pred = data.predictions?.[0];
      const top1 = pred?.top5?.[0];
      if (top1) {
        const handOk = (data.detection?.either_hand_rate ?? 0) > 0;
        if (!enforceThreshold || (handOk && top1.confidence >= confThreshold)) {
          setPromptTokens((prev) => [
            ...prev,
            {
              id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              gloss: top1.gloss,
              confidence: top1.confidence,
              source: "webcam",
            },
          ]);
        }
      }
    },
    [activeModel, confThreshold]
  );

  const handleDetectOne = async () => {
    if (!cameraOn || phase !== "idle") return;
    setError("");
    try {
      setPhase("countdown");
      for (let c = 2; c >= 1; c--) {
        setCountdown(c);
        // eslint-disable-next-line no-await-in-loop
        await new Promise((r) => setTimeout(r, 750));
      }
      setCountdown(0);
      const blobs = await capture16Frames(windowSec);
      await submitWebcamBlobs(blobs, false);
    } catch (err) {
      setError(err.message);
    } finally {
      setPhase("idle");
      setCaptureProgress(0);
    }
  };

  const toggleAutoLoop = async () => {
    if (autoRunning) {
      autoLoopRef.current = false;
      setAutoRunning(false);
      return;
    }
    if (!cameraOn) {
      setError("Start the camera first.");
      return;
    }
    setError("");
    autoLoopRef.current = true;
    setAutoRunning(true);

    while (autoLoopRef.current && streamRef.current) {
      try {
        setPhase("countdown");
        setCountdown(1);
        // eslint-disable-next-line no-await-in-loop
        await new Promise((r) => setTimeout(r, 600));
        setCountdown(0);
        if (!autoLoopRef.current) break;

        // eslint-disable-next-line no-await-in-loop
        const blobs = await capture16Frames(windowSec);
        if (!autoLoopRef.current) break;

        // eslint-disable-next-line no-await-in-loop
        await submitWebcamBlobs(blobs, true);
      } catch (err) {
        setError(err.message);
        autoLoopRef.current = false;
        setAutoRunning(false);
        break;
      } finally {
        setCaptureProgress(0);
        setPhase("idle");
      }
    }
  };

  const handleSimulateClip = async () => {
    if (!simClipId) return;
    setError("");
    setPhase("detecting");
    try {
      const fd = new FormData();
      fd.append("models", activeModel);
      fd.append("clip_id", simClipId);
      const data = await fetchJson("/api/predict", { method: "POST", body: fd });
      setLatestResult(data);
      setPreviewFrameIdx(0);
      const top1 = data.predictions?.[0]?.top5?.[0];
      if (top1) {
        setPromptTokens((prev) => [
          ...prev,
          {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            gloss: top1.gloss,
            confidence: top1.confidence,
            source: "clip",
          },
        ]);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setPhase("idle");
    }
  };

  const swapLastWord = (gloss, confidence) => {
    setPromptTokens((prev) => {
      if (prev.length === 0) {
        return [{ id: `${Date.now()}`, gloss, confidence, source: "swap" }];
      }
      const next = [...prev];
      next[next.length - 1] = { ...next[next.length - 1], gloss, confidence };
      return next;
    });
  };

  const removeToken = (id) => {
    setPromptTokens((prev) => prev.filter((tok) => tok.id !== id));
  };

  const handleCopyPrompt = async () => {
    try {
      await navigator.clipboard.writeText(manualText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Ignore clipboard failures
    }
  };

  const latestPred = latestResult?.predictions?.[0] || null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
      <div className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "12px" }}>
        <div>
          <h1 style={{ margin: "0 0 4px 0", fontSize: "1.4rem" }}>{t("live.title")}</h1>
          <p style={{ margin: 0, color: "var(--muted)", fontSize: "0.88rem" }}>
            {t("live.subtitle")}
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
          <label style={{ fontSize: "0.82rem", color: "var(--muted)" }}>Model:</label>
          <select
            className="select"
            value={activeModel}
            onChange={(e) => setActiveModel(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.name} value={m.name} disabled={m.status !== "available"}>
                {m.display_name} ({m.status})
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && <div className="alert error">{error}</div>}

      <div className="live-grid">
        {/* LEFT COLUMN: Camera + Word-by-Word Prompt Composer */}
        <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px" }}>
              <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                {!cameraOn ? (
                  <button type="button" className="btn" onClick={startCamera}>
                    {t("live.start_cam")}
                  </button>
                ) : (
                  <>
                    <button
                      type="button"
                      className={`btn ${autoRunning ? "danger" : ""}`}
                      onClick={toggleAutoLoop}
                    >
                      {autoRunning ? t("live.stop_auto") : t("live.auto_mode")}
                    </button>
                    <button
                      type="button"
                      className="btn secondary"
                      disabled={autoRunning || phase !== "idle"}
                      onClick={handleDetectOne}
                    >
                      {t("live.detect_one")}
                    </button>
                    <button type="button" className="btn secondary" onClick={stopCamera}>
                      {t("live.stop_cam")}
                    </button>
                  </>
                )}
              </div>

              <span className={`pill ${phase === "capturing" ? "in_progress" : phase === "detecting" ? "accent" : cameraOn ? "done" : "not_started"}`}>
                {phase === "countdown" && `Ready: ${countdown}`}
                {phase === "capturing" && `${t("live.capturing")} ${captureProgress}%`}
                {phase === "detecting" && t("live.detecting")}
                {phase === "idle" && (cameraOn ? "Camera Live" : "Camera Off")}
              </span>
            </div>

            <div className="camera-stage">
              <video
                ref={videoRef}
                muted
                playsInline
                style={{
                  width: "100%",
                  height: "100%",
                  objectFit: "cover",
                  transform: "scaleX(-1)", // mirror locally for natural user framing; frames sent unmirrored from canvas
                }}
              />
              <div className="guide-box">
                {countdown > 0 && <span className="countdown-num">{countdown}</span>}
              </div>
              {!cameraOn && (
                <div className="camera-placeholder">
                  <span>{t("try_it.guide_hint")}</span>
                </div>
              )}
              {phase === "capturing" && (
                <div className="capture-progress-bar">
                  <div style={{ width: `${captureProgress}%` }} />
                </div>
              )}
            </div>

            <div style={{ display: "flex", flexWrap: "wrap", gap: "14px", alignItems: "center", justifyContent: "space-between", fontSize: "0.82rem", color: "var(--muted)" }}>
              <div style={{ display: "flex", gap: "12px", alignItems: "center", flexWrap: "wrap" }}>
                <label style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
                  {t("live.window_seconds")}:
                  <select
                    className="select"
                    style={{ padding: "4px 8px", fontSize: "0.8rem" }}
                    value={windowSec}
                    onChange={(e) => setWindowSec(Number(e.target.value))}
                  >
                    <option value={2.0}>2.0s</option>
                    <option value={2.5}>2.5s</option>
                    <option value={3.0}>3.0s</option>
                  </select>
                </label>

                <label style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
                  {t("live.confidence_threshold")}: <strong>{Math.round(confThreshold * 100)}%</strong>
                  <input
                    type="range"
                    min="0"
                    max="0.7"
                    step="0.05"
                    value={confThreshold}
                    onChange={(e) => setConfThreshold(Number(e.target.value))}
                  />
                </label>
              </div>

              <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
                <select
                  className="select"
                  style={{ padding: "4px 8px", fontSize: "0.8rem", maxWidth: "180px" }}
                  value={simClipId}
                  onChange={(e) => setSimClipId(e.target.value)}
                >
                  {testClips.map((c) => (
                    <option key={c.clip_id} value={c.clip_id}>
                      {c.gloss} ({c.clip_id})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn secondary"
                  style={{ padding: "5px 10px", fontSize: "0.8rem" }}
                  disabled={phase !== "idle"}
                  onClick={handleSimulateClip}
                >
                  {t("live.add_test_word")}
                </button>
              </div>
            </div>
          </div>

          {/* PROMPT COMPOSER BELOW CAMERA */}
          <div className="card prompt-box">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px" }}>
              <strong style={{ fontSize: "0.98rem" }}>{t("live.prompt_label")}</strong>
              <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn secondary"
                  style={{ padding: "5px 10px", fontSize: "0.8rem" }}
                  disabled={promptTokens.length === 0}
                  onClick={() => setPromptTokens((prev) => prev.slice(0, -1))}
                >
                  {t("live.undo")}
                </button>
                <button
                  type="button"
                  className="btn secondary"
                  style={{ padding: "5px 10px", fontSize: "0.8rem" }}
                  disabled={promptTokens.length === 0 && !manualText}
                  onClick={() => {
                    setPromptTokens([]);
                    setManualText("");
                  }}
                >
                  {t("live.clear")}
                </button>
                <button
                  type="button"
                  className="btn secondary"
                  style={{ padding: "5px 10px", fontSize: "0.8rem" }}
                  disabled={!manualText}
                  onClick={handleCopyPrompt}
                >
                  {copied ? t("live.copied") : t("live.copy")}
                </button>
                <button
                  type="button"
                  className="btn"
                  style={{ padding: "5px 12px", fontSize: "0.8rem" }}
                  disabled
                  title="Stage 3 Stub: POST /api/sentence/generate (Ollama LLM)"
                >
                  {t("live.send_llm")}
                </button>
              </div>
            </div>

            {promptTokens.length > 0 && (
              <div className="token-strip">
                {promptTokens.map((tok) => (
                  <span key={tok.id} className="gloss-chip">
                    <span>{tok.gloss}</span>
                    <span className="chip-conf">{Math.round(tok.confidence * 100)}%</span>
                    <button
                      type="button"
                      aria-label={`Remove ${tok.gloss}`}
                      onClick={() => removeToken(tok.id)}
                    >
                      ×
                    </button>
                  </span>
                ))}
              </div>
            )}

            <textarea
              className="prompt-textarea"
              rows={2}
              value={manualText}
              onChange={(e) => setManualText(e.target.value)}
              placeholder={t("live.prompt_placeholder")}
            />
          </div>
        </div>

        {/* RIGHT SIDE PANEL: Model Accuracy + Live Prediction Telemetry */}
        <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
          <div className="card">
            <h2 style={{ margin: "0 0 10px 0", fontSize: "1.05rem" }}>{t("live.side_accuracy")}</h2>
            {activeBenchmark ? (
              <div className="grid-2" style={{ gap: "10px" }}>
                <div className="stat-tile">
                  <div className="stat-label">Test Top-1</div>
                  <div className="stat-val" style={{ color: "var(--accent)" }}>
                    {(activeBenchmark.top1_mean * 100).toFixed(1)}%
                  </div>
                  <div className="stat-sub">
                    {activeBenchmark.seeds.length > 1
                      ? `± ${(activeBenchmark.top1_std * 100).toFixed(1)}% (${activeBenchmark.seeds.length} seeds)`
                      : `seed ${activeBenchmark.seeds[0]}`}
                  </div>
                </div>
                <div className="stat-tile">
                  <div className="stat-label">Test Top-5</div>
                  <div className="stat-val" style={{ color: "var(--green)" }}>
                    {(activeBenchmark.top5_mean * 100).toFixed(1)}%
                  </div>
                  <div className="stat-sub">Macro-F1: {(activeBenchmark.macro_f1_mean * 100).toFixed(1)}%</div>
                </div>
                <div className="stat-tile">
                  <div className="stat-label">Model Size</div>
                  <div className="stat-val">{activeBenchmark.params_M.toFixed(2)}M</div>
                  <div className="stat-sub">{activeBenchmark.model_size_MB.toFixed(1)} MB</div>
                </div>
                <div className="stat-tile">
                  <div className="stat-label">Eval Latency</div>
                  <div className="stat-val">{activeBenchmark.latency_ms_mean.toFixed(1)} ms</div>
                  <div className="stat-sub">
                    {activeBenchmark.device} · {activeBenchmark.landmarks_version}
                  </div>
                </div>
              </div>
            ) : (
              <div className="alert warn" style={{ marginBottom: 0 }}>
                {activeModelMeta?.reason || "No benchmark summary row in results/summary.csv for this model yet."}
              </div>
            )}
          </div>

          <div className="card" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
            <h2 style={{ margin: 0, fontSize: "1.05rem" }}>{t("live.side_telemetry")}</h2>

            {!latestResult ? (
              <p style={{ margin: 0, color: "var(--muted)", fontSize: "0.86rem" }}>
                {t("live.no_prediction_yet")}
              </p>
            ) : (
              <>
                {latestResult.warnings?.length > 0 && (
                  <div className="alert warn" style={{ marginBottom: 0, fontSize: "0.8rem" }}>
                    {latestResult.warnings[0]}
                  </div>
                )}

                {latestPred && (
                  <>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        padding: "10px 12px",
                        borderRadius: "8px",
                        background: "var(--panel-alt)",
                        border: "1px solid var(--border)",
                      }}
                    >
                      <div>
                        <div style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
                          Detected Word {latestResult.ground_truth_gloss ? `(GT: ${latestResult.ground_truth_gloss})` : ""}
                        </div>
                        <div style={{ fontSize: "1.45rem", fontWeight: 800, color: "var(--accent)" }}>
                          {latestPred.top5[0]?.gloss}
                        </div>
                      </div>
                      <div style={{ textAlign: "right" }}>
                        <div style={{ fontSize: "1.15rem", fontWeight: 700 }}>
                          {((latestPred.top5[0]?.confidence || 0) * 100).toFixed(1)}%
                        </div>
                        <div style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
                          {latestPred.latency_ms.toFixed(1)} ms
                        </div>
                      </div>
                    </div>

                    <div>
                      <div style={{ fontSize: "0.78rem", color: "var(--muted)", marginBottom: "6px" }}>
                        {t("live.top5_swap")}
                      </div>
                      <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                        {latestPred.top5.map((item, idx) => (
                          <button
                            key={item.class_id}
                            type="button"
                            onClick={() => swapLastWord(item.gloss, item.confidence)}
                            className="top5-btn"
                          >
                            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.82rem" }}>
                              <span>{idx + 1}. <strong>{item.gloss}</strong></span>
                              <span>{(item.confidence * 100).toFixed(1)}%</span>
                            </div>
                            <div className="conf-bar-bg">
                              <div
                                className="conf-bar-fill"
                                style={{ width: `${Math.min(100, item.confidence * 100)}%` }}
                              />
                            </div>
                          </button>
                        ))}
                      </div>
                    </div>
                  </>
                )}

                <div className="grid-2" style={{ gap: "10px", alignItems: "center" }}>
                  <SkeletonCanvas
                    frameSrc={apiUrl(latestResult.frames_data_urls?.[previewFrameIdx])}
                    landmarksFrame={latestResult.landmarks_raw?.[previewFrameIdx]}
                    poseConnections={latestResult.pose_connections || []}
                    handConnections={latestResult.hand_connections || []}
                    showOverlay
                    width={160}
                    height={160}
                  />
                  <div style={{ fontSize: "0.8rem" }}>
                    <div><strong>Shoulders:</strong> {(latestResult.detection.both_shoulders_rate * 100).toFixed(0)}%</div>
                    <div><strong>Left Hand:</strong> {(latestResult.detection.left_hand_rate * 100).toFixed(0)}%</div>
                    <div><strong>Right Hand:</strong> {(latestResult.detection.right_hand_rate * 100).toFixed(0)}%</div>
                    <div><strong>Either Hand:</strong> {(latestResult.detection.either_hand_rate * 100).toFixed(0)}%</div>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
