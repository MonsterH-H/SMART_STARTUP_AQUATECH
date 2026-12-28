#!/usr/bin/env node
/**
 * Générateur du rapport final unique — Smart Startup Aquatech.
 *
 * Fidélité au template institutionnel (Université Abdelmalek Essaâdi) :
 *  - Couverture : en-têtes institutionnels UEA / FST Tanger / module,
 *    titre du rapport, tableau des membres, encadrement, année (p. 1 du template).
 *  - Bandeaux de partie : « PARTIE I — CLASSIFICATION » etc., aplats pastel
 *    pleine largeur, comme les pages 4-10 du template.
 *  - Charte du template : violet institutionnel #482870 (titres de partie),
 *    magenta #882078 (accents Partie I), vert #307830 (Parties II/III),
 *    Segoe UI pour les titres, Consolas pour le code.
 *  - Consignes de rédaction du cahier pédagogique §7.2 pour le corps :
 *    A4, marges 2,5 cm, Times New Roman 11 pt, titres 12/14 pt, interligne
 *    1,5, texte justifié.
 *  - Pied de page : « N SmartStartupAquatech | 2026–2027 » (template, p. 2-10),
 *    numérotation continue ; pages liminaires en romains.
 *
 * Usage : node generate_rapport_final.js  (depuis rapport_final/, NODE_PATH ajusté)
 */
const fs = require("fs");
const { imageSize } = require("image-size");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow,
  TableCell, WidthType, AlignmentType, BorderStyle, Footer, PageNumber,
  NumberFormat, TableLayoutType, ShadingType, PageBreak, VerticalAlign, ImageRun,
} = require("docx");

// ---------------------------------------------------------------- charte
const VIOLET = "482870";      // violet institutionnel (bandeaux, titres de partie)
const VIOLET_CLAIR = "E8D8E8"; // aplat pastel des pages de partie (template p. 4)
const ROSE_PASTEL = "F4EAF4";  // fond de tableau exemple du template p. 4
const VERT = "307830";         // accents Partie II/III (template p. 7-8)
const VERT_CLAIR = "E0E8E0";   // aplat pastel Partie II/III
const NOIR = "1A1A1A";
const GRIS = "687078";

const HFONT = "Segoe UI";      // titres (police du template)
const BFONT = "Times New Roman"; // corps (cahier pédagogique §7.2)
const CFONT = "Consolas";      // code (police du template)

const CM = 567;                // twips par cm — marges 2,5 cm
const BODY = 22;               // 11 pt en demi-points
const LIGNE15 = 360;           // interligne 1,5 (240 × 1,5)

// ---------------------------------------------------------------- source
const SRC = "/home/z/my-project/download/SMART_STARTUP_AQUATECH/rapport_final/rapport_final_aquatech.md";
const ROOT_PROJET = "/home/z/my-project/download/SMART_STARTUP_AQUATECH";
const OUTDIR = "/home/z/my-project/download/SMART_STARTUP_AQUATECH/rapport_final";
const md = fs.readFileSync(SRC, "utf-8");

// ---------------------------------------------------------------- helpers
function para(text, opts = {}) {
  const runs = (Array.isArray(text) ? text : [{ text }]).map(
    (r) => new TextRun({ font: BFONT, size: BODY, color: NOIR, ...r })
  );
  return new Paragraph({
    children: runs,
    spacing: { line: LIGNE15, after: 120 },
    alignment: AlignmentType.JUSTIFIED,
    ...opts.para,
  });
}

// Rendu inline : **gras**, *italique*, `code`
function inline(text) {
  const runs = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) runs.push({ text: text.slice(last, m.index) });
    const tok = m[0];
    if (tok.startsWith("**")) runs.push({ text: tok.slice(2, -2), bold: true });
    else if (tok.startsWith("`")) runs.push({ text: tok.slice(1, -1), font: CFONT, size: 19 });
    else runs.push({ text: tok.slice(1, -1), italics: true });
    last = m.index + tok.length;
  }
  if (last < text.length) runs.push({ text: text.slice(last) });
  return runs;
}

// Tableau markdown -> Table docx, style template (lignes fines, en-tête grisé)
function mdTable(rows) {
  const header = rows[0], body = rows.slice(2);
  const ncols = header.length;
  const mk = (txt, isHead) =>
    new TableCell({
      width: { size: Math.floor(9360 / ncols), type: WidthType.DXA },
      shading: isHead ? { type: ShadingType.CLEAR, fill: "EFEFEF" } : undefined,
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      verticalAlign: VerticalAlign.CENTER,
      children: [
        new Paragraph({
          children: inline(txt).map((r) => new TextRun({ font: BFONT, size: isHead ? 20 : 20, color: NOIR, bold: isHead, ...r })),
          alignment: AlignmentType.LEFT,
          spacing: { line: 240 },
        }),
      ],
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
      new TableRow({ tableHeader: true, children: header.map((h) => mk(h, true)) }),
      ...body.map((r) => new TableRow({ children: r.map((c) => mk(c, false)) })),
    ],
  });
}

// Bandeau de partie — reproduction du template (aplat pleine largeur, p. 4-10)
function bandeau(numero, titre, couleur, pageBreak = false) {
  return [
    new Paragraph({
      spacing: { before: 200, after: 0 },
      children: [new TextRun({
        text: `PARTIE ${numero} — ${titre.toUpperCase()}`,
        font: HFONT, size: 18, bold: true, color: "FFFFFF",
      })],
      shading: { type: ShadingType.CLEAR, fill: couleur },
      alignment: AlignmentType.CENTER,
      pageBreakBefore: pageBreak,
      border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: VIOLET, space: 4 } },
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

// ---------------------------------------------------------------- parsing
const lines = md.split("\n");
const blocks = [];
let i = 0, tableBuf = [], codeBuf = null;

function flushTable() {
  if (tableBuf.length >= 2) blocks.push({ type: "table", rows: tableBuf });
  tableBuf = [];
}

for (; i < lines.length; i++) {
  const L = lines[i];
  if (codeBuf !== null) {
    if (L.trim().startsWith("```")) { blocks.push({ type: "code", text: codeBuf.join("\n") }); codeBuf = null; }
    else codeBuf.push(L);
    continue;
  }
  if (L.trim().startsWith("```")) { flushTable(); codeBuf = []; continue; }
  if (L.trim().startsWith("|")) { tableBuf.push(L.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(s => s.trim())); continue; }
  const fm = L.trim().match(/^\[\[FIGURE:([^|]+)\|([^\]]+)\]\]$/);
  if (fm) { flushTable(); blocks.push({ type: "figure", src: fm[1].trim(), caption: fm[2].trim() }); continue; }
  flushTable();
  if (L.startsWith("# ")) blocks.push({ type: "h1", text: L.slice(2).trim() });
  else if (L.startsWith("## ")) blocks.push({ type: "h2", text: L.slice(3).trim() });
  else if (L.startsWith("### ")) blocks.push({ type: "h3", text: L.slice(4).trim() });
  else if (/^\*[^*].*\*$/.test(L.trim())) blocks.push({ type: "note", text: L.trim().slice(1, -1) });
  else if (L.trim() === "") continue;
  else blocks.push({ type: "p", text: L.trim() });
}
flushTable();

// ---------------------------------------------------------------- mapping
const children = [];
// Contenu liminaire (avant « Introduction générale ») : pages en romains
const ROMAN_UNTIL = "Introduction générale";

function addHeading(text, level) {
  const sizes = { h1: 28, h2: 26, h3: 24 };         // 14 / 13 / 12 pt
  const colors = { h1: VIOLET, h2: VIOLET, h3: "5A3E82" };
  children.push(new Paragraph({
    children: [new TextRun({ text, font: HFONT, size: sizes[level], bold: true, color: colors[level] })],
    spacing: { before: level === "h1" ? 220 : 170, after: 100 },
    alignment: AlignmentType.LEFT,
  }));
}

let seenIntro = false;
let figCounter = 1, tabCounter = 1;
let bandeauDone = { I: false, II: false, III: false, IV: false };
const titresPartie = {
  "I. Classification (suite)": null,
  "I. Classification": ["I", "CLASSIFICATION", VIOLET],
  "II. Régression": ["II", "RÉGRESSION", VIOLET],
  "III. Clustering": ["III", "CLUSTERING", VIOLET],
  "IV. Innovation et déploiement": ["IV", "INNOVATION ET DÉPLOIEMENT", VIOLET],
};

for (const b of blocks) {
  if (b.type === "h1" && b.text === ROMAN_UNTIL) {
    seenIntro = true;
    children.push(new Paragraph({
      children: [new TextRun({ text: "INTRODUCTION GÉNÉRALE", font: HFONT, size: 18, bold: true, color: "FFFFFF" })],
      shading: { type: ShadingType.CLEAR, fill: VIOLET },
      alignment: AlignmentType.CENTER, spacing: { before: 200, after: 160 },
      pageBreakBefore: true,
    }));
    continue;
  }
  if (b.type === "h1" && titresPartie[b.text] !== undefined && titresPartie[b.text]) {
    const [n, t, c] = titresPartie[b.text];
    bandeauDone[n] = true;
    children.push(...bandeau(n, t, c, true));
    continue;
  }
  if (b.type === "h1") {
    // liminaires en romain ; corps : grands titres Segoe UI violet
    addHeading(b.text, "h1");
    continue;
  }
  if (b.type === "h2") { addHeading(b.text, "h2"); continue; }
  if (b.type === "h3") {
    children.push(new Paragraph({
      children: [new TextRun({ text: b.text, font: HFONT, size: 24, bold: true, color: VIOLET })],
      spacing: { before: 150, after: 70 },
    }));
    continue;
  }
  if (b.type === "note") {
    children.push(new Paragraph({
      children: inline(b.text).map((r) => new TextRun({ font: BFONT, size: 18, color: GRIS, italics: true, ...r })),
      spacing: { line: 180, after: 20 }, alignment: AlignmentType.LEFT,
    }));
    continue;
  }
  if (b.type === "code") {
    children.push(new Paragraph({
      shading: { type: ShadingType.CLEAR, fill: "F4F4F8" },
      children: b.text.split("\n").flatMap((ln, k, arr) => {
        const runs = [new TextRun({ text: ln, font: CFONT, size: 19, color: "333344" })];
        if (k < arr.length - 1) runs.push(new TextRun({ break: 1 }));
        return runs;
      }),
      spacing: { before: 80, after: 160, line: 240 },
      border: {
        left: { style: BorderStyle.SINGLE, size: 10, color: VIOLET, space: 8 },
        top: { style: BorderStyle.SINGLE, size: 2, color: "CCCCCC", space: 4 },
        bottom: { style: BorderStyle.SINGLE, size: 2, color: "CCCCCC", space: 4 },
        right: { style: BorderStyle.SINGLE, size: 2, color: "CCCCCC", space: 4 },
      },
    }));
    continue;
  }
  if (b.type === "figure") {
    const rel = figCounter++;
    const abs = path.join(ROOT_PROJET, b.src);
    try {
      const buf = fs.readFileSync(abs);
      const dim = imageSize(buf);
      // DOCX transformation en pixels (96 dpi) ; borné à 15,5 cm de large
      const maxPx = 420;
      const ratio = Math.min(1, maxPx / dim.width);
      const wp = Math.round(dim.width * ratio);
      const hp = Math.round(dim.height * ratio);
      children.push(new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 60, after: 40 },
        children: [new ImageRun({
          data: buf,
          type: "png",
          transformation: { width: wp, height: hp },
        })],
      }));
    } catch (e) {
      children.push(new Paragraph({
        children: [new TextRun({ text: "[figure manquante : " + b.src + "]", font: CFONT, size: 18, color: "AA0000" })],
        alignment: AlignmentType.CENTER,
      }));
    }
    children.push(new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 100 },
      children: [new TextRun({ text: `Figure ${rel} — ${b.caption}`, font: HFONT, size: 19, italics: true, color: GRIS })],
    }));
    continue;
  }
  if (b.type === "table") {
    const rel = tabCounter++;
    children.push(mdTable(b.rows));
    children.push(new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { after: 160 },
      children: [new TextRun({ text: `Tableau ${rel}`, font: HFONT, size: 19, italics: true, color: GRIS })],
    }));
    continue;
  }
  children.push(new Paragraph({
    children: inline(b.text).map((r) => new TextRun({ font: BFONT, size: BODY, color: NOIR, ...r })),
    spacing: { line: LIGNE15, after: 90 },
    alignment: AlignmentType.JUSTIFIED,
  }));
}

// ---------------------------------------------------------------- couverture
// Reproduction fidèle de la page 1 du template (ordre des mentions, centrage)
function coverLine(text, opts = {}) {
  return new Paragraph({
    children: [new TextRun({ text, font: HFONT, size: opts.size || 22, bold: !!opts.bold, color: opts.color || NOIR, characterSpacing: opts.spread ? 40 : undefined })],
    alignment: AlignmentType.CENTER,
    spacing: { before: opts.before || 0, after: opts.after || 60 },
  });
}

const cover = [
  new Paragraph({ spacing: { after: 300 }, children: [] }),
  coverLine("Université Abdelmalek Essaâdi", { size: 30, bold: true, color: VIOLET, after: 80 }),
  coverLine("Faculté des sciences et techniques de Tanger", { size: 24, after: 240 }),
  coverLine("MODULE DIGITAL SKILLS & IA", { size: 26, bold: true, spread: true, after: 80 }),
  coverLine("Cycle d'ingénieur IAGE · Filière Aquaculture et Gestion des Exploitations", { size: 20, after: 500 }),
  coverLine("RAPPORT DE PROJET APPLIQUÉ", { size: 36, bold: true, color: VIOLET, before: 600, after: 160 }),
  coverLine("Smart Startup Aquatech", { size: 44, bold: true, after: 100 }),
  coverLine("Machine Learning appliqué à l'aquaculture", { size: 24, after: 520 }),
  // tableau des membres (structure du template : N° / Nom et prénom / Rôle)
  new Table({
    width: { size: 7000, type: WidthType.DXA },
    layout: TableLayoutType.FIXED,
    alignment: AlignmentType.CENTER,
    borders: {
      top: { style: BorderStyle.SINGLE, size: 6, color: VIOLET },
      bottom: { style: BorderStyle.SINGLE, size: 6, color: VIOLET },
      left: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
      right: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
      insideHorizontal: { style: BorderStyle.SINGLE, size: 2, color: "B8A8C8" },
      insideVertical: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
    },
    rows: [
      new TableRow({ children: ["N°", "Nom et prénom", "Rôle dans le groupe"].map(h =>
        new TableCell({
          width: { size: 2333, type: WidthType.DXA },
          shading: { type: ShadingType.CLEAR, fill: VIOLET_CLAIR },
          margins: { top: 50, bottom: 50, left: 100, right: 100 },
          children: [new Paragraph({ alignment: AlignmentType.CENTER,
            children: [new TextRun({ text: h, font: HFONT, size: 20, bold: true, color: VIOLET })] })],
        })) }),
      ...[1, 2, 3, 4, 5, 6].map(n => new TableRow({ children: [
        new TableCell({ width: { size: 800, type: WidthType.DXA }, margins: { top: 50, bottom: 50, left: 100, right: 100 },
          children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: String(n), font: HFONT, size: 20 })] })] }),
        new TableCell({ width: { size: 4200, type: WidthType.DXA }, margins: { top: 50, bottom: 50, left: 100, right: 100 },
          children: [new Paragraph({ children: [new TextRun({ text: " ", font: HFONT, size: 20 })] })] }),
        new TableCell({ width: { size: 2000, type: WidthType.DXA }, margins: { top: 50, bottom: 50, left: 100, right: 100 },
          children: [new Paragraph({ children: [new TextRun({ text: " ", font: HFONT, size: 20 })] })] }),
      ]})),
    ],
  }),
  new Paragraph({ spacing: { after: 400 }, children: [] }),
  coverLine("Supervision académique", { size: 20, bold: true, after: 40 }),
  coverLine("Pr. Abdellah AZMANI", { size: 22, after: 160 }),
  coverLine("Animation pédagogique", { size: 20, bold: true, after: 40 }),
  coverLine("Said AMGHAR et Houda LAHRACHE", { size: 22, after: 320 }),
  coverLine("Année universitaire 2026–2027", { size: 24, bold: true, after: 0 }),
  new Paragraph({ children: [new PageBreak()] }),
];

// ---------------------------------------------------------------- document
const doc = new Document({
  creator: "Groupe 5 — Smart Startup Aquatech",
  title: "Rapport de projet appliqué — Smart Startup Aquatech",
  description: "Machine Learning appliqué à l'aquaculture — classification, régression, clustering",
  styles: {
    default: {
      document: { run: { font: BFONT, size: BODY, color: NOIR } },
    },
  },
  numbering: { config: [] },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },       // A4
        margin: { top: CM * 2.5, bottom: CM * 2.5, left: CM * 2.5, right: CM * 2.5 },
      },
      titlePage: true,
    },
    headers: {},
    footers: {
      default: new Footer({
        children: [
          new Paragraph({
            alignment: AlignmentType.CENTER,
            border: { top: { style: BorderStyle.SINGLE, size: 4, color: VIOLET, space: 4 } },
            children: [
              new TextRun({ children: [PageNumber.CURRENT], font: HFONT, size: 18, color: GRIS }),
              new TextRun({ text: "  SmartStartupAquatech | 2026–2027", font: HFONT, size: 18, color: GRIS }),
            ],
          }),
        ],
      }),
      first: new Footer({ children: [new Paragraph({ children: [] })] }),
    },
    children: [...cover, ...children],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(OUTDIR, "rapport_final_aquatech.docx");
  fs.writeFileSync(out, buf);
  console.log("DOCX écrit :", out, `(${Math.round(buf.length / 1024)} Ko)`);
});
