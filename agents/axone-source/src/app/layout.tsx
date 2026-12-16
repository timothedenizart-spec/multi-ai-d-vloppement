import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "AXONE — macro-neurones et paquets de calcul",
  description:
    "Un vrai réseau d'experts entraînable, avec routage par voisinage, versions retrouvables et inférence découpée en paquets adaptés à la puissance disponible.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="fr">
      <body>{children}</body>
    </html>
  );
}
