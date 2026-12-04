"use client";

import React from "react";
import StubStageCard from "../../components/StubStageCard";
import { useI18n } from "../../lib/i18n";

export default function AnimationStubPage() {
  const { t } = useI18n();
  return (
    <StubStageCard
      title={t("nav.animation")}
      description="Stitches and interpolates data/landmarks_raw gloss sequences into a continuous skeleton animation on an HTML5 canvas."
      plannedRoutes={[
        "GET /api/animation/status",
        "POST /api/animation/sequence",
        "GET /api/animation/gloss/{gloss}",
      ]}
    />
  );
}
