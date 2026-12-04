"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { apiUrl, fetchJson } from "../lib/api";
import { useI18n } from "../lib/i18n";

export default function NavShell({ children }) {
  const pathname = usePathname() || "/";
  const { lang, setLang, t } = useI18n();
  const [landmarksVersion, setLandmarksVersion] = useState("v1");
  const [licenseNote, setLicenseNote] = useState("");

  useEffect(() => {
    fetchJson("/api/status")
      .then((d) => {
        if (d.landmarks_version) setLandmarksVersion(d.landmarks_version);
        if (d.license_note) setLicenseNote(d.license_note);
      })
      .catch(() => {});
  }, []);

  const activeItems = [
    { href: "/", label: t("nav.live") },
    { href: "/overview/", label: t("nav.overview") },
    { href: "/dataset/", label: t("nav.dataset") },
    { href: "/results/", label: t("nav.results") },
    { href: "/try-it/", label: t("nav.try_it") },
  ];

  const stubItems = [
    {
      label: t("nav.sentence_builder"),
      title: "Stub: Gloss sequence -> Ollama LLM -> response gloss (POST /api/sentence/generate)",
    },
    {
      label: t("nav.animation"),
      title: "Stub: Landmark sequences -> canvas skeleton player (POST /api/animation/sequence)",
    },
    {
      label: t("nav.game"),
      title: "Stub: Interactive practice game (GET /api/game/challenge)",
    },
  ];

  const isActive = (href) => {
    if (href === "/") return pathname === "/" || pathname === "";
    return pathname.startsWith(href.replace(/\/$/, ""));
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-title">{t("app.title")}</span>
            <span className="brand-sub">{t("app.subtitle")}</span>
          </div>

          <nav className="nav-links" aria-label="Primary">
            {activeItems.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                className={`nav-link ${isActive(item.href) ? "active" : ""}`}
              >
                {item.label}
              </Link>
            ))}

            {stubItems.map((stub) => (
              <span
                key={stub.label}
                className="nav-link stub"
                aria-disabled="true"
                title={stub.title}
              >
                {stub.label}
                <span className="pill not_started">{t("nav.stub_badge")}</span>
              </span>
            ))}

            <a
              href={apiUrl("/docs")}
              target="_blank"
              rel="noreferrer"
              className="nav-link"
            >
              {t("nav.api_docs")}
            </a>
          </nav>

          <div className="topbar-controls">
            <span className="pill accent">
              {t("app.landmarks_badge")}: {landmarksVersion}
            </span>
            <div className="lang-toggle" role="group" aria-label="Language">
              <button
                type="button"
                className={lang === "en" ? "active" : ""}
                onClick={() => setLang("en")}
              >
                {t("app.lang_en")}
              </button>
              <button
                type="button"
                className={lang === "bn" ? "active" : ""}
                onClick={() => setLang("bn")}
              >
                {t("app.lang_bn")}
              </button>
            </div>
          </div>
        </div>
      </header>

      <main className="main-wrap">{children}</main>

      <footer className="license-banner">
        {licenseNote || t("app.local_license_banner")}
      </footer>
    </div>
  );
}
