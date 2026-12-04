"use client";

import React, { useEffect, useRef } from "react";
import { apiUrl } from "../lib/api";

export default function SkeletonCanvas({
  frameSrc,
  landmarksFrame,
  poseConnections = [],
  handConnections = [],
  showOverlay = true,
  width = 320,
  height = 320,
}) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let cancelled = false;
    const drawOverlay = () => {
      if (!showOverlay || !landmarksFrame || landmarksFrame.length < 49) return;
      const W = canvas.width;
      const H = canvas.height;

      const drawEdgeList = (edges, offset, color, lineWidth) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        for (const [a, b] of edges) {
          const pa = landmarksFrame[offset + a];
          const pb = landmarksFrame[offset + b];
          if (!pa || !pb || pa[2] <= 0 || pb[2] <= 0) continue;
          ctx.beginPath();
          ctx.moveTo(pa[0] * W, pa[1] * H);
          ctx.lineTo(pb[0] * W, pb[1] * H);
          ctx.stroke();
        }
      };

      drawEdgeList(poseConnections, 0, "#38bdf8", 2.2);
      drawEdgeList(handConnections, 7, "#22c55e", 1.8);
      drawEdgeList(handConnections, 28, "#f97316", 1.8);

      for (let i = 0; i < landmarksFrame.length; i++) {
        const p = landmarksFrame[i];
        if (!p || p[2] <= 0) continue;
        ctx.fillStyle = i < 7 ? "#38bdf8" : i < 28 ? "#22c55e" : "#f97316";
        ctx.beginPath();
        ctx.arc(p[0] * W, p[1] * H, i < 7 ? 3.5 : 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    ctx.fillStyle = "#08101f";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    if (!frameSrc) {
      drawOverlay();
      return;
    }

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      drawOverlay();
    };
    img.src = apiUrl(frameSrc);

    return () => {
      cancelled = true;
    };
  }, [frameSrc, landmarksFrame, poseConnections, handConnections, showOverlay]);

  return (
    <div>
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        style={{
          width: "100%",
          maxWidth: `${width}px`,
          aspectRatio: "1",
          borderRadius: "10px",
          border: "1px solid var(--border)",
          background: "#08101f",
          display: "block",
        }}
      />
      {showOverlay && (
        <div
          style={{
            display: "flex",
            gap: "12px",
            marginTop: "8px",
            fontSize: "0.78rem",
            color: "var(--muted)",
          }}
        >
          <span>● <span style={{ color: "#38bdf8" }}>Pose (7)</span></span>
          <span>● <span style={{ color: "#22c55e" }}>Left Hand (21)</span></span>
          <span>● <span style={{ color: "#f97316" }}>Right Hand (21)</span></span>
        </div>
      )}
    </div>
  );
}
