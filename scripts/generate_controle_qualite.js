#!/usr/bin/env node
/**
 * Générateur du rapport de contrôle qualité (docx) — même charte sobre que le
 * rapport final (violet institutionnel #482870, Segoe UI titres, Times corps),
 * document de travail interne : 1 section, pas de couverture UEA complète.
 */
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  WidthType, AlignmentType, BorderStyle, TableLayoutType, ShadingType,
  VerticalAlign, HeadingLevel,
} = require("docx");

const SRC = "/home/z/my-project/download/SMART_STARTUP_AQUATECH/rapport_final/rapport_controle_qualite.md";
const OUT = "/home/z/my-project/download/SMART_STARTUP_AQUATECH/rapport_final/rapport_controle_qualite.docx";

const VIOLET = "482870", NOIR = "1A1A1A", GRIS = "687078";
const HFONT = "Segoe UI", BFONT = "Times New Roman";
const md = fs.readFileSync(SRC, "utf-8");

function inline(text) {
  const runs = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) runs.push({ text: text.slice(last, m.index) });
    const tok = m[0];
    if (tok.startsWith("**")) runs.push({ text: tok.slice(2, -2), bold: true });
    else if (tok.startsWith("`")) runs.push({ text: tok.slice(1, -1), font: "Consolas", size: 19 });
    else runs.push({ text: tok.slice(1, -1), italics: true });
    last = m.index + tok.length;
  }
  if (last < text.length) runs.push({ text: text.slice(last) });
  return runs;
}

function mdTable(rows) {
  const header = rows[0], body = rows.slice(2);
  const ncols = header.length;
  const mk = (txt, isHead) =>
    new TableCell({
      width: { size: Math.floor(9360 / ncols), type: WidthType.DXA },
      shading: isHead ? { type: ShadingType.CLEAR, fill: "EFEFEF" } : undefined,
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      verticalAlign: VerticalAlign.CENTER,
      children: [new Paragraph({
        children: inline(txt).map((r) => new TextRun({ font: BFONT, size: 19, color: NOIR, bold: isHead, ...r })),
        alignment: AlignmentType.LEFT, spacing: { line: 230 },
      })],
    });
  const border = (sz, col) => ({ style: BorderStyle.SINGLE, size: sz, color: col });
  return new Table({
    width: { size: 9360, type: WidthType.DXA },
    layout: TableLayoutType.FIXED,
    borders: {
      top: border(4, "B8B8B8"), bottom: border(4, "B8B8B8"),
      left: border(2, "D8D8D8"), right: border(2, "D8D8D8"),
      insideHorizontal: border(2, "D8D8D8"), insideVertical: border(2, "D8D8D8"),
    },
    rows: [
      new TableRow({ tableHeader: true, cantSplit: true, children: header.map((h) => mk(h, true)) }),
      ...body.map((r) => new TableRow({ cantSplit: true, children: r.map((c) => mk(c, false)) })),
    ],
  });
}

const lines = md.split("\n");
const out = [];
let tableBuf = [];
function flushTable() {
  if (tableBuf.length >= 2) out.push(mdTable(tableBuf));
  tableBuf = [];
}
for (const L of lines) {
  if (L.trim().startsWith("|")) {
    tableBuf.push(L.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(s => s.trim()));
    continue;
  }
  flushTable();
  if (L.startsWith("# ")) {
    out.push(new Paragraph({
      heading: HeadingLevel.HEADING_1, keepNext: true,
      children: [new TextRun({ text: L.slice(2).trim(), font: HFONT, size: 28, bold: true, color: VIOLET })],
      spacing: { before: 180, after: 80, line: 360 },
    }));
  } else if (L.startsWith("## ")) {
    out.push(new Paragraph({
      heading: HeadingLevel.HEADING_2, keepNext: true,
      children: [new TextRun({ text: L.slice(3).trim(), font: HFONT, size: 26, bold: true, color: VIOLET })],
      spacing: { before: 140, after: 70, line: 360 },
    }));
  } else if (L.startsWith("### ")) {
    out.push(new Paragraph({
      heading: HeadingLevel.HEADING_3, keepNext: true,
      children: [new TextRun({ text: L.slice(4).trim(), font: HFONT, size: 24, bold: true, color: VIOLET })],
      spacing: { before: 120, after: 60, line: 360 },
    }));
  } else if (L.trim() === "") continue;
  else {
    out.push(new Paragraph({
      children: inline(L.trim()).map((r) => new TextRun({ font: BFONT, size: 22, color: NOIR, ...r })),
      spacing: { line: 340, after: 60 }, alignment: AlignmentType.JUSTIFIED,
    }));
  }
}
flushTable();

const doc = new Document({
  creator: "Groupe 5 — Smart Startup Aquatech",
  title: "Rapport de contrôle qualité — passe compétences",
  styles: {
    default: {
      document: { run: { font: BFONT, size: 22, color: NOIR } },
      heading1: { run: { font: HFONT, size: 28, bold: true, color: VIOLET }, paragraph: { outlineLevel: 0 } },
      heading2: { run: { font: HFONT, size: 26, bold: true, color: VIOLET }, paragraph: { outlineLevel: 1 } },
      heading3: { run: { font: HFONT, size: 24, bold: true, color: VIOLET }, paragraph: { outlineLevel: 2 } },
    },
  },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin: { top: 1417, bottom: 1417, left: 1417, right: 1417 },
      },
    },
    children: [
      new Paragraph({
        alignment: AlignmentType.CENTER, spacing: { before: 200, after: 60 },
        children: [new TextRun({ text: "SMART STARTUP AQUATECH — GROUPE 5", font: HFONT, size: 20, bold: true, color: GRIS })],
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER, spacing: { after: 240 },
        children: [new TextRun({ text: "Rapport de contrôle qualité", font: HFONT, size: 36, bold: true, color: VIOLET })],
        border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: VIOLET, space: 8 } },
      }),
      ...out,
    ],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log("rapport_controle_qualite.docx écrit :", Math.round(buf.length / 1024), "Ko");
});
