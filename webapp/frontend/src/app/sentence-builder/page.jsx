"use client";

import React from "react";
import StubStageCard from "../../components/StubStageCard";
import { useI18n } from "../../lib/i18n";

export default function SentenceBuilderStubPage() {
  const { t } = useI18n();
  return (
    <StubStageCard
      title={t("nav.sentence_builder")}
      description="Converts continuous recognized gloss sequences into natural sentences and response glosses using a local Ollama LLM."
      plannedRoutes={[
        "GET /api/sentence/status",
        "POST /api/sentence/gloss-sequence",
        "POST /api/sentence/generate",
      ]}
    />
  );
}
