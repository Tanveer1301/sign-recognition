"use client";

import React, { createContext, useContext, useEffect, useState } from "react";
import en from "../../../static/i18n/en.json";
import bn from "../../../static/i18n/bn.json";

const DICTS = { en, bn };
const I18nContext = createContext({
  lang: "en",
  setLang: () => {},
  t: (k) => k,
});

function lookup(dict, key) {
  return key.split(".").reduce((acc, part) => (acc && acc[part] !== undefined ? acc[part] : undefined), dict);
}

export function I18nProvider({ children }) {
  const [lang, setLangState] = useState("en");

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem("sign_app_lang");
      if (saved === "en" || saved === "bn") {
        setLangState(saved);
      }
    } catch {
      // Ignore storage failures
    }
  }, []);

  const setLang = (next) => {
    setLangState(next);
    try {
      window.localStorage.setItem("sign_app_lang", next);
    } catch {
      // Ignore
    }
  };

  const t = (key) => {
    return lookup(DICTS[lang], key) ?? lookup(DICTS.en, key) ?? key;
  };

  return (
    <I18nContext.Provider value={{ lang, setLang, t }}>
      {children}
    </I18nContext.Provider>
  );
}

export function useI18n() {
  return useContext(I18nContext);
}
