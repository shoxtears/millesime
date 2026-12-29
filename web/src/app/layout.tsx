import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import { STATIC } from "@/api/static";
import "./globals.css";

export const metadata: Metadata = {
  title: "Millésime: French tax law on a date",
  description: "The same question has different right answers on different dates.",
  // A static host has no /favicon.ico to give.
  ...(STATIC && { icons: { icon: "data:," } }),
};

export const viewport: Viewport = { width: "device-width", initialScale: 1 };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
