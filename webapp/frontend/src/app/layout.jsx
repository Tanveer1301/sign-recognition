import "./globals.css";
import { I18nProvider } from "../lib/i18n";
import NavShell from "../components/NavShell";

export const metadata = {
  title: "Sign Recognition Workbench",
  description: "Local Next.js + FastAPI workbench for WLASL100 / BdSL sign recognition",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        <I18nProvider>
          <NavShell>{children}</NavShell>
        </I18nProvider>
      </body>
    </html>
  );
}
