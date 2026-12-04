"use client";

import React from "react";
import { useI18n } from "../lib/i18n";

export default function StubStageCard({ title, description, plannedRoutes }) {
  const { t } = useI18n();
  return (
    <div className="card" style={{ maxWidth: "720px", margin: "20px auto" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "12px" }}>
        <h1 style={{ margin: 0, fontSize: "1.35rem" }}>{title}</h1>
        <span className="pill not_started">{t("stubs.not_started")}</span>
      </div>
      <p style={{ color: "var(--muted)", marginTop: "12px" }}>{description}</p>
      <h3 style={{ fontSize: "0.95rem", marginBottom: "8px" }}>{t("stubs.planned_routes")}</h3>
      <ul style={{ margin: 0, paddingLeft: "18px", color: "var(--accent)", fontFamily: "monospace" }}>
        {plannedRoutes.map((r) => (
          <li key={r}>{r}</li>
        ))}
      </ul>
      <p style={{ color: "var(--muted)", fontSize: "0.84rem", marginTop: "16px", marginBottom: 0 }}>
        {t("stubs.extension_note")}
      </p>
    </div>
  );
}
