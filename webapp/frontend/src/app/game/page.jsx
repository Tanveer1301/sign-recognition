"use client";

import React from "react";
import StubStageCard from "../../components/StubStageCard";
import { useI18n } from "../../lib/i18n";

export default function GameStubPage() {
  const { t } = useI18n();
  return (
    <StubStageCard
      title={t("nav.game")}
      description="Interactive sign language practice game prompting target glosses, running live webcam verification, and scoring accuracy."
      plannedRoutes={[
        "GET /api/game/status",
        "GET /api/game/challenge",
        "POST /api/game/attempt",
      ]}
    />
  );
}
