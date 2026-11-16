import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Igris | Personal assistant",
  description: "A local workspace for Igris.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
