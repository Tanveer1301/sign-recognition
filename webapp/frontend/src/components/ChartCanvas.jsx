"use client";

import React, { useEffect, useRef } from "react";
import Chart from "chart.js/auto";

export default function ChartCanvas({ config, height = 260 }) {
  const canvasRef = useRef(null);
  const chartRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !config) return;

    if (chartRef.current) {
      chartRef.current.destroy();
      chartRef.current = null;
    }
    chartRef.current = new Chart(canvas, config);

    return () => {
      if (chartRef.current) {
        chartRef.current.destroy();
        chartRef.current = null;
      }
    };
  }, [config]);

  return (
    <div style={{ position: "relative", height: `${height}px`, width: "100%" }}>
      <canvas ref={canvasRef} />
    </div>
  );
}
