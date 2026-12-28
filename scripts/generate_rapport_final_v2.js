#!/usr/bin/env node
/**
 * Générateur v2 du rapport final unique — Smart Startup Aquatech.
 * Conforme au template institutionnel (UEA/FST Tanger) + règles docx skill.
 *
 * Architecture 3 sections (toc.md) :
 *   S1 couverture — sans folio, sans pied
 *   S2 liminaires (remerciements, résumé 10 pt, sommaire, listes, abréviations) — romain i, ii…
 *   S3 corps (intro → annexes) — arabe reprend à 1
 *
 * Corps : Times New Roman 11 pt, interligne 1,5, justifié, marges 2,5 cm
 * (cahier pédagogique §7.2). Titres : Segoe UI 12-14 pt violet institutionnel
 * #482870 (template). Bandeaux de partie pleine largeur (template p. 4-10).
 * Sommaire : TableOfContents réel + add_toc_placeholders.py (post-traitement).
 */
const fs = require("fs");
const path = require("path");
const { imageSize } = require("image-size");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  WidthType, AlignmentType, BorderStyle, Footer, PageNumber, NumberFormat,
  TableLayoutType, ShadingType, VerticalAlign, ImageRun, HeadingLevel,
  TableOfContents, PageBreak, SectionType,
} = require("docx");

const SRC = "/home/z/my-project/download/SMART_STARTUP_AQUATECH/rapport_final/rapport_final_aquatech.md";
const OUTDIR = "/home/z/my-project/download/SMART_STARTUP_AQUATECH/rapport_final";
const ROOT_PROJET = "/home/z/my-project/download/SMART_STARTUP_AQUATECH";

// ---------------------------------------------------------------- charte
const VIOLET = "482870";
const VIOLET_CLAIR = "E8D8E8";
const NOIR = "1A1A1A";
const GRIS = "687078";
const HFONT = "Segoe UI";
const BFONT = "Times New Roman";
const CFONT = "Consolas";
const CM = 567;
const BODY = 22;
const LIGNE15 = 360;

const RAW_MD = fs.readFileSync(SRC, "utf-8");

// ---------------------------------------------------------------- jointeur de paragraphes
// Le MD source est coupé à ~80 colonnes ; on fusionne les lignes d'un même
// paragraphe (séparé par lignes vides) pour que l'emphase multi-lignes
// (*note*, **gras**) soit convertie et non rendue littéralement.
// Sections « une entrée par ligne » exclues ; blocs de code intouchés.
const NO_JOIN = new Set(["Liste des figures", "Liste des tableaux", "Liste des abréviations"]);
function preprocess(md) {
  const out = [];
  let cur = [];
  let inCode = false, noJoin = false;
  const flush = () => { if (cur.length) { out.push(cur.join(" ").replace(/\s+/g, " ").trim()); cur = []; } };
  for (const L of md.split("\n")) {
    const t = L.trim();
    if (t.startsWith("```")) { flush(); inCode = !inCode; out.push(L); continue; }
    if (inCode) { out.push(L); continue; }
    if (t.startsWith("# ")) { flush(); noJoin = NO_JOIN.has(t.slice(2).trim()); out.push(L); continue; }
    if (noJoin) { out.push(L); continue; }
    if (t === "") { flush(); continue; }
    if (t.startsWith("|") || t.startsWith("[[FIGURE:") || t.startsWith("## ") || t.startsWith("### ") || t.startsWith("- ") || /^\d+\.\s/.test(t)) {
      flush();
      if (t.startsWith("- ")) { cur = [t]; } // item de liste : nouveau paragraphe avec ses continuations
      else out.push(L);
      continue;
    }
    cur.push(t);
  }
  flush();
  return out.join("\n");
}
const md = preprocess(RAW_MD);

// ---------------------------------------------------------------- helpers
// Typographie française : espace insécable avant : ; ! ? %, et dans les milliers.
function fr(t) {
  return t
    .replace(/ ([!?;:])/g, "\u00A0$1")
    .replace(/ %/g, "\u00A0%")
    .replace(/(\d) (\d{3})(?!\d)/g, "$1\u00A0$2");
}
function inline(text) {
  text = fr(text);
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

// ---------------------------------------------------------------- titres des tableaux
// Récupérés depuis la « Liste des tableaux » du MD, pour des légendes complètes.
const tableTitles = {};
for (const L of md.split("\n")) {
  const m = L.trim().match(/^Tableau (\d+) — (.+) \(Partie [^)]+\)\.?$/);
  if (m) tableTitles[Number(m[1])] = m[2].trim();
}

function mdTable(rows) {
  const header = rows[0], body = rows.slice(2);
  const ncols = header.length;
  const mk = (txt, isHead) =>
    new TableCell({
      width: { size: Math.floor(9360 / ncols), type: WidthType.DXA },
      shading: isHead ? { type: ShadingType.CLEAR, fill: "EFEFEF" } : undefined,
      margins: { top: 40, bottom: 40, left: 80, right: 80 },
      verticalAlign: VerticalAlign.CENTER,
      children: [
        new Paragraph({
          children: inline(txt).map((r) => new TextRun({ font: BFONT, size: 18, color: NOIR, bold: isHead, ...r })),
          alignment: AlignmentType.LEFT,
          spacing: { line: 220 },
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
      new TableRow({ tableHeader: true, cantSplit: true, children: header.map((h) => mk(h, true)) }),
      ...body.map((r) => new TableRow({ cantSplit: true, children: r.map((c) => mk(c, false)) })),
    ],
  });
}

// ---------------------------------------------------------------- parsing
const lines = md.split("\n");
const blocks = [];
let tableBuf = [], codeBuf = null;
function flushTable() {
  if (tableBuf.length >= 2) blocks.push({ type: "table", rows: tableBuf });
  tableBuf = [];
}
for (const L of lines) {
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

// Les blocs sont répartis : liminaires = jusqu'à « Introduction générale » (exclu,
// l'intro ouvre le corps comme dans le sommaire-exemple du template p.3).
const LIMINAIRES = ["Remerciements", "Résumé", "Sommaire", "Liste des figures", "Liste des tableaux", "Liste des abréviations"];
const frontBlocks = [], bodyBlocks = [];
for (const b of blocks) {
  if (b.type === "h1" && b.text === "Introduction générale") {
    bodyBlocks.push(b);
    continue;
  }
  if (bodyBlocks.length === 0 && b.type === "h1" && LIMINAIRES.includes(b.text)) {
    frontBlocks.push(b);
    continue;
  }
  if (b.type === "h1" && LIMINAIRES.includes(b.text) && bodyBlocks.length === 0) {
    frontBlocks.push(b);
    continue;
  }
  (bodyBlocks.length === 0 && frontBlocks.length > 0 && !(b.type === "h1") ? frontBlocks : bodyBlocks).push(b);
}
// cas résiduel : les blocs qui suivent les listes et précèdent l'intro vont aux liminaires
// (traités par la garde ci-dessus : tout bloc avant le premier bodyBlock va au front
// une fois que frontBlocks est amorcé par un titre liminaire).

// ---------------------------------------------------------------- rendu
let figCounter = 1, tabCounter = 1;

function heading(text, level, opts = {}) {
  const sizes = { 1: 28, 2: 26, 3: 24 };
  const lv = { 1: HeadingLevel.HEADING_1, 2: HeadingLevel.HEADING_2, 3: HeadingLevel.HEADING_3 };
  return new Paragraph({
    heading: lv[level],
    keepNext: true,
    keepLines: true,
    children: [new TextRun({ text: fr(text), font: HFONT, size: sizes[level], bold: true, color: VIOLET })],
    spacing: { before: level === 1 ? 130 : 90, after: 60, line: LIGNE15 },
    alignment: AlignmentType.LEFT,
    ...opts.para,
  });
}

function renderBlocks(liste) {
  const out = [];
  let inBiblio = false, inAnnexes = false;
  const titresPartie = {
    "I. Classification": ["I", "CLASSIFICATION"],
    "II. Régression": ["II", "RÉGRESSION"],
    "III. Clustering": ["III", "CLUSTERING"],
    "IV. Innovation et déploiement": ["IV", "INNOVATION ET DÉPLOIEMENT"],
  };
  for (const b of liste) {
    if (b.type === "h1" && titresPartie[b.text]) {
      const [n, t] = titresPartie[b.text];
      out.push(new Paragraph({
        heading: HeadingLevel.HEADING_1,
        children: [new TextRun({ text: fr(`PARTIE ${n} — ${t}`), font: HFONT, size: 18, bold: true, color: "FFFFFF" })],
        shading: { type: ShadingType.CLEAR, fill: VIOLET },
        alignment: AlignmentType.CENTER,
        pageBreakBefore: true,
        border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: VIOLET, space: 4 } },
        spacing: { after: 120 },
      }));
      continue;
    }
    if (b.type === "h1") {
      inAnnexes = b.text === "Annexes" || (inAnnexes && b.text !== "Références bibliographiques");
      inBiblio = b.text === "Références bibliographiques" || inAnnexes;
      out.push(heading(b.text, 1, { para: b.text === "Introduction générale" ? { pageBreakBefore: true } : {} }));
      continue;
    }
    if (b.type === "h2") { out.push(heading(b.text, 2, { para: (inBiblio || inAnnexes) ? { keepNext: true, keepLines: true, spacing: { before: 60, after: 32, line: 240 } } : {} })); continue; }
    if (b.type === "h3") { out.push(heading(b.text, 3)); continue; }
    if (b.type === "note") {
      out.push(new Paragraph({
        children: inline(b.text).map((r) => new TextRun({ font: BFONT, size: 18, color: GRIS, italics: true, ...r })),
        spacing: { line: 180, after: 20 }, alignment: AlignmentType.LEFT,
      }));
      continue;
    }
    if (b.type === "code") {
      out.push(new Paragraph({
        shading: { type: ShadingType.CLEAR, fill: "F4F4F8" },
        children: b.text.split("\n").flatMap((ln, k, arr) => {
          const runs = [new TextRun({ text: ln, font: CFONT, size: 18, color: "333344" })];
          if (k < arr.length - 1) runs.push(new TextRun({ break: 1 }));
          return runs;
        }),
        spacing: { before: 40, after: 80, line: 200 },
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
        const maxPx = b.src.startsWith("figures/architecture/") ? 620 : 355;
        const ratio = Math.min(1, maxPx / dim.width);
        out.push(new Paragraph({
          alignment: AlignmentType.CENTER, keepNext: true,
          spacing: { before: 30, after: 30 },
          children: [new ImageRun({ data: buf, type: "png", transformation: { width: Math.round(dim.width * ratio), height: Math.round(dim.height * ratio) } })],
        }));
      } catch (e) {
        out.push(new Paragraph({ children: [new TextRun({ text: "[figure manquante : " + b.src + "]", font: CFONT, size: 18, color: "AA0000" })], alignment: AlignmentType.CENTER }));
      }
      out.push(new Paragraph({
        alignment: AlignmentType.CENTER, spacing: { after: 50 },
        children: [new TextRun({ text: fr(`Figure ${rel} — ${b.caption}`), font: HFONT, size: 18, italics: true, color: GRIS })],
      }));
      continue;
    }
    if (b.type === "table") {
      const rel = tabCounter++;
      out.push(mdTable(b.rows));
      out.push(new Paragraph({
        alignment: AlignmentType.CENTER, spacing: { after: 90 },
        children: [new TextRun({ text: fr(`Tableau ${rel}${tableTitles[rel] ? " — " + tableTitles[rel] : ""}`), font: HFONT, size: 18, italics: true, color: GRIS })],
      }));
      continue;
    }
    out.push(new Paragraph({
      children: inline(b.text).map((r) => new TextRun({ font: BFONT, size: inBiblio ? 20 : BODY, color: NOIR, ...r })),
      spacing: inBiblio ? { line: 240, after: 20 } : { line: LIGNE15, after: 50 },
      alignment: inBiblio ? AlignmentType.LEFT : AlignmentType.JUSTIFIED,
    }));
  }
  return out;
}

// ---------------------------------------------------------------- liminaires
// Résumé en 10 pt (template p. 2) ; listes compactes ; sommaire = TableOfContents
function buildFront() {
  const out = [];
  let inResume = false, inListe = false;
  for (const b of frontBlocks) {
    if (b.type === "h1") {
      const isSommaire = b.text === "Sommaire";
      // le titre du sommaire NE DOIT PAS être un Heading (auto-indexation)
      out.push(new Paragraph({
        heading: isSommaire ? undefined : HeadingLevel.HEADING_1,
        children: [new TextRun({ text: b.text, font: HFONT, size: 28, bold: true, color: VIOLET })],
        spacing: { before: 120, after: 60, line: LIGNE15 },
        alignment: isSommaire ? AlignmentType.CENTER : AlignmentType.LEFT,
      }));
      if (isSommaire) {
        out.push(new TableOfContents("Sommaire", { hyperlink: true, headingStyleRange: "1-2" }));
        out.push(new Paragraph({ children: [new PageBreak()] }));
      }
      inResume = b.text === "Résumé";
      inListe = ["Liste des figures", "Liste des tableaux", "Liste des abréviations"].includes(b.text);
      continue;
    }
    if (inResume) {
      out.push(new Paragraph({
        children: inline(b.text).map((r) => new TextRun({ font: BFONT, size: 20, color: NOIR, ...r })),
        spacing: { line: 300, after: 80 }, alignment: AlignmentType.JUSTIFIED,
      }));
      continue;
    }
    if (inListe) {
      out.push(new Paragraph({
        children: inline(b.text).map((r) => new TextRun({ font: BFONT, size: 20, color: NOIR, ...r })),
        spacing: { line: 180, after: 20 }, alignment: AlignmentType.LEFT,
      }));
      continue;
    }
    out.push(new Paragraph({
      children: inline(b.text).map((r) => new TextRun({ font: BFONT, size: BODY, color: NOIR, ...r })),
      spacing: { line: LIGNE15, after: 60 }, alignment: AlignmentType.JUSTIFIED,
    }));
  }
  return out;
}

// ---------------------------------------------------------------- couverture
function coverLine(text, opts = {}) {
  return new Paragraph({
    children: [new TextRun({ text: fr(text), font: HFONT, size: opts.size || 22, bold: !!opts.bold, color: opts.color || NOIR })],
    alignment: AlignmentType.CENTER,
    spacing: { before: opts.before || 0, after: opts.after || 60 },
  });
}

const cover = [
  new Paragraph({ spacing: { after: 300 }, children: [] }),
  coverLine("Université Abdelmalek Essaâdi", { size: 30, bold: true, color: VIOLET, after: 80 }),
  coverLine("Faculté des sciences et techniques de Tanger", { size: 24, after: 240 }),
  coverLine("MODULE DIGITAL SKILLS & IA", { size: 26, bold: true, after: 80 }),
  coverLine("Cycle d'ingénieur IAGE · Filière Aquaculture et Gestion des Exploitations", { size: 20, after: 500 }),
  coverLine("RAPPORT DE PROJET APPLIQUÉ", { size: 36, bold: true, color: VIOLET, before: 600, after: 160 }),
  coverLine("Smart Startup Aquatech", { size: 44, bold: true, after: 100 }),
  coverLine("Machine Learning appliqué à l'aquaculture", { size: 24, after: 520 }),
  coverLine("Startup présentée — « AquaSentinel » · Groupe n° 5", { size: 26, bold: true, color: VIOLET, after: 320 }),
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
      ...[1, 2, 3, 4, 5, 6].map(n => new TableRow({ cantSplit: true, children: [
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
];

// ---------------------------------------------------------------- pieds
function footerEcole() {
  return new Footer({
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
  });
}

// ---------------------------------------------------------------- document
const doc = new Document({
  creator: "Groupe 5 — Smart Startup Aquatech",
  title: "Rapport de projet appliqué — Smart Startup Aquatech",
  styles: {
    default: {
      document: { run: { font: BFONT, size: BODY, color: NOIR } },
      heading1: {
        run: { font: HFONT, size: 28, bold: true, color: VIOLET },
        paragraph: { spacing: { before: 220, after: 100, line: LIGNE15 }, outlineLevel: 0 },
      },
      heading2: {
        run: { font: HFONT, size: 26, bold: true, color: VIOLET },
        paragraph: { spacing: { before: 170, after: 100, line: LIGNE15 }, outlineLevel: 1 },
      },
      heading3: {
        run: { font: HFONT, size: 24, bold: true, color: VIOLET },
        paragraph: { spacing: { before: 120, after: 60, line: LIGNE15 }, outlineLevel: 2 },
      },
    },
  },
  sections: [
    { // S1 — couverture, sans folio
      properties: {
        page: { size: { width: 11906, height: 16838 }, margin: { top: CM * 2.5, bottom: CM * 2.5, left: CM * 2.5, right: CM * 2.5 } },
        titlePage: true,
      },
      children: cover,
    },
    { // S2 — liminaires, romain
      properties: {
        type: SectionType.NEXT_PAGE,
        page: {
          size: { width: 11906, height: 16838 },
          margin: { top: CM * 2.5, bottom: CM * 2.5, left: CM * 2.5, right: CM * 2.5 },
          pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN },
        },
      },
      footers: { default: footerEcole() },
      children: buildFront(),
    },
    { // S3 — corps, arabe reprend à 1
      properties: {
        type: SectionType.NEXT_PAGE,
        page: {
          size: { width: 11906, height: 16838 },
          margin: { top: CM * 2.5, bottom: CM * 2.5, left: CM * 2.5, right: CM * 2.5 },
          pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL },
        },
      },
      footers: { default: footerEcole() },
      children: renderBlocks(bodyBlocks),
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(OUTDIR, "rapport_final_aquatech.docx");
  fs.writeFileSync(out, buf);
  console.log("DOCX v2 écrit :", out, `(${Math.round(buf.length / 1024)} Ko)`);
  console.log(`frontBlocks : ${frontBlocks.length} | bodyBlocks : ${bodyBlocks.length}`);
});
