/* Générateur du rapport DOCX — Smart Startup Aquatech (Partie I).
 * Skill docx : recette R1 (Pure Paragraph Left) + palette FG-1 (Forest Mint,
 * environnement/aquaculture), 3 sections (couverture margin 0 / liminaires
 * romains / corps arabes), TOC par champ + placeholders, tables
 * Horizontal-Only aux couleurs FG-1, figures avec ratio préservé.
 * Source de contenu : scripts/rapport_blocks.json (parse du MD).
 */

const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  ImageRun, PageBreak, Header, Footer, PageNumber, NumberFormat,
  AlignmentType, HeadingLevel, WidthType, BorderStyle, ShadingType,
  TableOfContents, SectionType, TableLayoutType, LevelFormat,
} = require("docx");
const fs = require("fs");
const path = require("path");
const sizeOf = require("image-size");

// --------------------------------------------------------------------------
// Palette FG-1 (Forest Mint — ESG/environnement/aquaculture)
// --------------------------------------------------------------------------
const P = {
  bg: "0C1F1A", accent: "3DDBB5",
  titleColor: "FFFFFF", subtitleColor: "B0B8C0", metaColor: "90989F", footerColor: "687078",
  // tokens table (accent assombri pour pages blanches, règle Dark Cover → Light Table)
  table: { headerBg: "2A7A65", headerText: "FFFFFF", accentLine: "2A7A65", innerLine: "C5D8D0", surface: "EDF5F2" },
  primary: "0E2030",
};
const NB = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: NB, bottom: NB, left: NB, right: NB };
const allNoBorders = { top: NB, bottom: NB, left: NB, right: NB, insideHorizontal: NB, insideVertical: NB };

const ROOT = "/home/z/my-project/download/SMART_STARTUP_AQUATECH";
// Mode compact : rapport condensé (≤ 30 pages) au lieu de la version complète (53 p.)
const COMPACT = process.env.COMPACT === "1";
// Rapport à générer : classification (défaut) | regression | clustering
const REPORT = process.env.REPORT || "classification";
const BLOCKS_FILE = process.env.BLOCKS_FILE || (
  REPORT === "classification"
    ? (COMPACT ? "/home/z/my-project/scripts/rapport_blocks_compact.json"
               : "/home/z/my-project/scripts/rapport_blocks.json")
    : `/home/z/my-project/scripts/rapport_${REPORT}_blocks.json`);
const data = JSON.parse(fs.readFileSync(BLOCKS_FILE, "utf-8"));
const blocks = data.blocks;
const FIG_TITLES = data.fig_titles;
const FIG_SUBDIR = data.fig_subdir || "";   // ex. "regression", "clustering"

// --------------------------------------------------------------------------
// calcTitleLayout / splitTitleLines / calcCoverSpacing (design-system.md)
// --------------------------------------------------------------------------
function splitTitleLines(title, charsPerLine) {
  if (title.length <= charsPerLine) return [title];
  const breakAfter = new Set([..."，。、；：！？", ..."的与和及之在于为", ..."-_—–·/ \t", ...",.;:!?"]);
  const lines = [];
  let remaining = title;
  while (remaining.length > charsPerLine) {
    let breakAt = -1;
    for (let i = charsPerLine; i >= Math.floor(charsPerLine * 0.6); i--) {
      if (i < remaining.length && breakAfter.has(remaining[i - 1])) { breakAt = i; break; }
    }
    if (breakAt === -1) {
      const limit = Math.min(remaining.length, Math.ceil(charsPerLine * 1.3));
      for (let i = charsPerLine + 1; i < limit; i++) {
        if (breakAfter.has(remaining[i - 1])) { breakAt = i; break; }
      }
    }
    if (breakAt === -1) {
      breakAt = charsPerLine;
      const prevChar = remaining[breakAt - 1], nextChar = remaining[breakAt];
      if (prevChar && nextChar && !breakAfter.has(prevChar) && !breakAfter.has(nextChar)
          && /[\u4e00-\u9fff]/.test(prevChar) && /[\u4e00-\u9fff]/.test(nextChar)) breakAt -= 1;
    }
    lines.push(remaining.slice(0, breakAt).trim());
    remaining = remaining.slice(breakAt).trim();
  }
  if (remaining) lines.push(remaining);
  if (lines.length > 1 && lines[lines.length - 1].length <= 2) {
    const last = lines.pop();
    lines[lines.length - 1] += last;
  }
  return lines;
}

function estimateTextWidth(text, pt) {
  let width = 0;
  for (const ch of text) {
    const code = ch.codePointAt(0);
    const isCJK = (code >= 0x4e00 && code <= 0x9fff) || (code >= 0x3000 && code <= 0x303f) || (code >= 0xff00 && code <= 0xffef);
    width += isCJK ? pt * 20 : pt * 11;
  }
  return width;
}

function calcTitleLayout(title, maxWidthTwips, preferredPt = 40, minPt = 24) {
  // variante latine : largeur estimée par caractère ≈ pt × 11
  const charsPerLine = (pt) => Math.floor(maxWidthTwips / (pt * 11));
  let titlePt = preferredPt, lines;
  while (titlePt >= minPt) {
    const cpl = charsPerLine(titlePt);
    if (cpl < 2) { titlePt -= 2; continue; }
    lines = splitTitleLines(title, cpl);
    if (lines.length <= 3) break;
    titlePt -= 2;
  }
  if (!lines || lines.length > 3) {
    lines = splitTitleLines(title, charsPerLine(minPt));
    titlePt = minPt;
  }
  return { titlePt, titleLines: lines };
}

function calcCoverSpacing(params) {
  const { titleLineCount = 1, titlePt = 36, hasSubtitle = false, hasEnglishLabel = false,
          metaLineCount = 0, fixedHeight = 800, pageHeight = 16838, marginTop = 0, marginBottom = 0 } = params;
  const SAFETY = 1200;
  const usableHeight = pageHeight - marginTop - marginBottom - SAFETY;
  const titleHeight = titleLineCount * (titlePt * 23 + 200);
  const subtitleHeight = hasSubtitle ? (12 * 23 + 600) : 0;
  const englishLabelHeight = hasEnglishLabel ? (9 * 23 + 600) : 0;
  const metaHeight = metaLineCount * (10 * 23 + 100);
  const implicitParaHeight = 3 * 300;
  const contentHeight = titleHeight + subtitleHeight + englishLabelHeight + metaHeight + fixedHeight + implicitParaHeight;
  const safeRemaining = Math.max(usableHeight - contentHeight, 400);
  const FOOTER_MIN = 800;
  const rawTop = Math.floor(safeRemaining * 0.45);
  const rawBottom = Math.floor(safeRemaining * 0.45);
  const bottomSpacing = Math.max(rawBottom, FOOTER_MIN);
  const topSpacing = Math.max(rawTop - Math.max(0, FOOTER_MIN - rawBottom), 400);
  const midSpacing = Math.max(safeRemaining - topSpacing - bottomSpacing, 0);
  return { topSpacing, midSpacing, bottomSpacing };
}

// --------------------------------------------------------------------------
// Recette R1 : couverture pleine page fond FG-1, texte à gauche
// --------------------------------------------------------------------------
function buildCoverR1(config) {
  const padL = 1200, padR = 800;
  const availableWidth = 11906 - padL - padR - 300;
  const { titlePt, titleLines } = calcTitleLayout(config.title, availableWidth, 40, 24);
  const titleSize = titlePt * 2;
  const spacing = calcCoverSpacing({
    titleLineCount: titleLines.length, titlePt,
    hasSubtitle: !!config.subtitle, hasEnglishLabel: !!config.englishLabel,
    metaLineCount: (config.metaLines || []).length, fixedHeight: 400,
  });
  const accentLeft = { style: BorderStyle.SINGLE, size: 8, color: P.accent, space: 12 };
  const children = [];
  children.push(new Paragraph({ spacing: { before: spacing.topSpacing } }));
  if (config.englishLabel) {
    children.push(new Paragraph({
      indent: { left: padL, right: padR }, spacing: { after: 500 },
      border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: P.accent, space: 8 } },
      children: [new TextRun({ text: config.englishLabel.split("").join("  "), size: 18, color: P.accent, font: { ascii: "Calibri" }, characterSpacing: 40 })],
    }));
  }
  for (let i = 0; i < titleLines.length; i++) {
    children.push(new Paragraph({
      indent: { left: padL },
      spacing: { after: i < titleLines.length - 1 ? 100 : 300, line: Math.ceil(titlePt * 23), lineRule: "atLeast" },
      children: [new TextRun({ text: titleLines[i], size: titleSize, bold: true, color: P.titleColor, font: { ascii: "Arial" } })],
    }));
  }
  if (config.subtitle) {
    children.push(new Paragraph({
      indent: { left: padL }, spacing: { after: 800 },
      children: [new TextRun({ text: config.subtitle, size: 24, color: P.subtitleColor, font: { ascii: "Arial" } })],
    }));
  }
  for (const line of (config.metaLines || [])) {
    children.push(new Paragraph({
      indent: { left: padL + 200 }, spacing: { after: 80 },
      border: { left: accentLeft },
      children: [new TextRun({ text: line, size: 24, color: P.metaColor, font: { ascii: "Arial" } })],
    }));
  }
  children.push(new Paragraph({ spacing: { before: spacing.bottomSpacing } }));
  children.push(new Paragraph({
    indent: { left: padL, right: padR },
    border: { top: { style: BorderStyle.SINGLE, size: 2, color: P.accent, space: 8 } },
    spacing: { before: 200 },
    children: [
      new TextRun({ text: config.footerLeft || "", size: 16, color: P.footerColor, font: { ascii: "Arial" } }),
      new TextRun({ text: "                                        " }),
      new TextRun({ text: config.footerRight || "", size: 16, color: P.footerColor, font: { ascii: "Arial" } }),
    ],
  }));
  return [new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    layout: TableLayoutType.FIXED,
    borders: allNoBorders,
    rows: [new TableRow({
      height: { value: 16838, rule: "exact" },
      children: [new TableCell({ shading: { type: ShadingType.CLEAR, fill: P.bg }, borders: noBorders, children })],
    })],
  })];
}

// --------------------------------------------------------------------------
// Composants du corps (scène rapport : SimSun/TNR → équivalent latin TNR)
// --------------------------------------------------------------------------
const FONT = { ascii: "Times New Roman", eastAsia: "Times New Roman" };
const HFONT = { ascii: "Arial", eastAsia: "Arial" };

const BODY_SIZE = COMPACT ? 20 : 24;        // 10 pt en compact, 12 pt sinon
const BODY_LINE = COMPACT ? 240 : 312;     // 1,1 vs 1,3 interligne
const BODY_AFTER = COMPACT ? 56 : 120;
const FIG_W = COMPACT ? 360 : 560;

function heading(text, level) {
  const map = { 2: HeadingLevel.HEADING_1, 3: HeadingLevel.HEADING_2, 4: HeadingLevel.HEADING_3 };
  const sizes = COMPACT ? { 2: 26, 3: 22, 4: 20 } : { 2: 32, 3: 28, 4: 24 };
  const lv = map[level] || HeadingLevel.HEADING_3;
  return new Paragraph({
    heading: lv,
    spacing: { before: COMPACT ? (level === 2 ? 220 : 140) : (level === 2 ? 360 : 240), after: COMPACT ? 90 : 140, line: 312 },
    keepNext: true,
    children: [new TextRun({ text, bold: true, size: sizes[level] || 24, color: P.primary, font: HFONT })],
  });
}

function body(text, opts = {}) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { line: BODY_LINE, after: BODY_AFTER },
    ...(opts.keepNext ? { keepNext: true } : {}),
    children: [new TextRun({ text, size: BODY_SIZE, color: "000000", font: FONT })],
  });
}

function quoteBlock(text) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { line: BODY_LINE, before: COMPACT ? 80 : 120, after: COMPACT ? 100 : 160 },
    indent: { left: 340, right: 340 },
    border: { left: { style: BorderStyle.SINGLE, size: 12, color: P.table.accentLine, space: 10 } },
    shading: { type: ShadingType.CLEAR, fill: P.table.surface },
    children: [new TextRun({ text, size: 22, color: "1A2B33", font: FONT, italics: false })],
  });
}

function listItem(text) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { line: BODY_LINE, after: COMPACT ? 40 : 60 },
    bullet: { level: 0 },
    children: [new TextRun({ text, size: BODY_SIZE, color: "000000", font: FONT })],
  });
}

function olistItem(text, ref) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { line: BODY_LINE, after: COMPACT ? 40 : 60 },
    numbering: { reference: ref, level: 0 },
    children: [new TextRun({ text, size: BODY_SIZE, color: "000000", font: FONT })],
  });
}

function codeBlock(text) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { line: 276, before: 100, after: 160 },
    indent: { left: 280, right: 280 },
    shading: { type: ShadingType.CLEAR, fill: "F4F6F5" },
    children: text.split("\n").map((ln, i) => new TextRun({
      text: ln, size: 18, color: "23414F", font: { ascii: "Consolas", eastAsia: "Consolas" },
      break: i > 0 ? 1 : 0,
    })),
  });
}

// Table Horizontal-Only (style business, couleurs FG-1 assombries)
function buildTable(header, rows, tableIndex) {
  const colCount = header.length;
  const headerCells = header.map((h, ci) => new TableCell({
    width: { size: 100 / colCount, type: WidthType.PERCENTAGE },
    shading: { type: ShadingType.CLEAR, fill: P.table.headerBg },
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      alignment: AlignmentType.LEFT, spacing: { line: 276 },
      children: [new TextRun({ text: h || " ", bold: true, size: 19, color: P.table.headerText, font: HFONT })],
    })],
  }));
  const dataRows = rows.map((r, ri) => new TableRow({
    cantSplit: true,
    children: Array.from({ length: colCount }, (_, ci) => new TableCell({
      width: { size: 100 / colCount, type: WidthType.PERCENTAGE },
      shading: ri % 2 === 1 ? { type: ShadingType.CLEAR, fill: P.table.surface } : undefined,
      margins: { top: 50, bottom: 50, left: 100, right: 100 },
      children: [new Paragraph({
        alignment: AlignmentType.LEFT, spacing: { line: 264 },
        children: [new TextRun({ text: (r[ci] !== undefined ? r[ci] : "") || " ", size: 18, color: "000000", font: FONT })],
      })],
    })),
  }));
  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    borders: {
      top: { style: BorderStyle.SINGLE, size: 4, color: P.table.accentLine },
      bottom: { style: BorderStyle.SINGLE, size: 4, color: P.table.accentLine },
      left: NB, right: NB,
      insideHorizontal: { style: BorderStyle.SINGLE, size: 1, color: P.table.innerLine },
      insideVertical: NB,
    },
    rows: [new TableRow({ tableHeader: true, cantSplit: true, children: headerCells }), ...dataRows],
  });
}

function figureBlock(num, file) {
  const imgPath = path.join(ROOT, "figures", FIG_SUBDIR || ".", file);
  const buf = fs.readFileSync(imgPath);
  const dims = sizeOf.imageSize ? sizeOf.imageSize(buf) : sizeOf(buf);
  const displayWidth = FIG_W;
  const displayHeight = Math.round(displayWidth * (dims.height / dims.width));
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 160, after: 60 },
      keepNext: true,
      children: [new ImageRun({ data: buf, transformation: { width: displayWidth, height: displayHeight }, type: "png" })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 200, line: 264 },
      children: [new TextRun({ text: `Figure ${num} — ${FIG_TITLES[num] || file}`, size: 19, color: "506070", italics: true, font: FONT })],
    }),
  ];
}

// --------------------------------------------------------------------------
// Corps du document depuis les blocs JSON
// --------------------------------------------------------------------------
const bodyChildren = [];
let olistCounter = 0;
const numberingConfigs = [];
let tableCount = 0;

for (const b of blocks) {
  if (b.type === "heading") {
    bodyChildren.push(heading(b.text, b.level));
  } else if (b.type === "paragraph") {
    bodyChildren.push(body(b.text));
  } else if (b.type === "quote") {
    bodyChildren.push(quoteBlock(b.text));
  } else if (b.type === "list") {
    for (const item of b.items) bodyChildren.push(listItem(item));
  } else if (b.type === "olist") {
    olistCounter += 1;
    const ref = `olist-${olistCounter}`;
    numberingConfigs.push({
      reference: ref,
      levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
                 style: { paragraph: { indent: { left: 640, hanging: 360 } } } }],
    });
    for (const item of b.items) bodyChildren.push(olistItem(item, ref));
  } else if (b.type === "codeblock") {
    bodyChildren.push(codeBlock(b.text));
  } else if (b.type === "table") {
    tableCount += 1;
    bodyChildren.push(buildTable(b.header, b.rows, tableCount));
    bodyChildren.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
  } else if (b.type === "figure") {
    bodyChildren.push(...figureBlock(b.num, b.file));
  }
}

// --------------------------------------------------------------------------
// Liminaires : page titre secondaire + listes figures/tableaux + TOC
// --------------------------------------------------------------------------
const frontChildren = [];
frontChildren.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 480, after: 360, line: Math.ceil(18 * 23), lineRule: "atLeast" },
  children: [new TextRun({ text: "Sommaire", bold: true, size: 32, color: P.primary, font: HFONT })],
}));
frontChildren.push(new TableOfContents("Table des matières", { hyperlink: true, headingStyleRange: COMPACT ? "1-2" : "1-3" }));
frontChildren.push(new Paragraph({
  spacing: { before: 200 },
  children: [new TextRun({
    text: "Remarque : cette table des matières est générée par champs. Après modification du document, clic droit sur la table → « Mettre à jour les champs » pour actualiser la pagination.",
    italics: true, size: 18, color: "888888", font: FONT,
  })],
}));
// Pas de PageBreak ici : la section suivante est SectionType.NEXT_PAGE —
// un PageBreak supplémentaire créerait une page blanche (règle blank-pages).

// --------------------------------------------------------------------------
// Document : 3 sections (couverture / liminaires romains / corps arabes)
// --------------------------------------------------------------------------
const pgSize = { width: 11906, height: 16838 };
const pgMargin = COMPACT
  ? { top: 1008, bottom: 1008, left: 1300, right: 1080 }
  : { top: 1440, bottom: 1440, left: 1701, right: 1417 };

function pageFooter() {
  return new Footer({
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "808080", font: FONT })],
    })],
  });
}
function pageHeader() {
  return new Header({
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      border: { bottom: { style: BorderStyle.SINGLE, size: 2, color: "C5D8D0", space: 4 } },
      children: [new TextRun({ text: data.header || "Smart Startup Aquatech — Partie I : classification de la qualité de l'eau", size: 16, color: "808080", font: FONT })],
    })],
  });
}

const doc = new Document({
  creator: "Groupe 5 — AquaSentinel",
  title: "Rapport de projet appliqué — Smart Startup Aquatech, Partie I",
  description: "Classification de la qualité de l'eau en aquaculture — 21 questions du cahier des charges",
  styles: {
    default: {
      document: {
        run: { font: FONT, size: 24, color: "000000" },
        paragraph: { spacing: { line: 312 } },
      },
      heading1: { run: { font: HFONT, size: 32, bold: true, color: P.primary }, paragraph: { spacing: { before: 360, after: 140, line: 312 } } },
      heading2: { run: { font: HFONT, size: 28, bold: true, color: P.primary }, paragraph: { spacing: { before: 240, after: 120, line: 312 } } },
      heading3: { run: { font: HFONT, size: 24, bold: true, color: P.primary }, paragraph: { spacing: { before: 200, after: 100, line: 312 } } },
    },
  },
  numbering: { config: numberingConfigs },
  sections: [
    { // Section 1 : couverture — marges 0, pas de pied de page
      properties: { page: { size: pgSize, margin: { top: 0, bottom: 0, left: 0, right: 0 } } },
      children: buildCoverR1({
        title: data.cover?.title || "Rapport de projet appliqué — Smart Startup Aquatech",
        subtitle: data.cover?.subtitle || "Partie I — Classification de la qualité de l'eau en aquaculture",
        englishLabel: data.cover?.englishLabel || "AQUASENTINEL — SMART STARTUP AQUATECH",
        metaLines: data.cover?.metaLines || [
          "Module : Digital Skills & IA — cycle d'ingénieur IAGE",
          "Filière : Aquaculture et Gestion des Exploitations",
          "Groupe 5 — startup fictive « AquaSentinel »",
          "Année universitaire 2026–2027",
          "Jeu de données : CLASSIFICATION_Groupe5_AquacultureWaterQuality.xlsx",
        ],
        footerLeft: data.cover?.footerLeft || "Groupe 5 — AquaSentinel",
        footerRight: data.cover?.footerRight || "2026–2027",
      }),
    },
    { // Section 2 : liminaires — romains
      properties: {
        type: SectionType.NEXT_PAGE,
        page: { size: pgSize, margin: pgMargin, pageNumbers: { start: 1, formatType: NumberFormat.UPPER_ROMAN } },
      },
      headers: { default: pageHeader() },
      footers: { default: pageFooter() },
      children: frontChildren,
    },
    { // Section 3 : corps — arabes, repart à 1
      properties: {
        type: SectionType.NEXT_PAGE,
        page: { size: pgSize, margin: pgMargin, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } },
      },
      headers: { default: pageHeader() },
      footers: { default: pageFooter() },
      children: bodyChildren,
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  // Le rapport livré EST l'édition 30 pages (cahier : 25-30 pages) ; le mode
  // non-compact (rendu intégral de la source MD) reste disponible sous un nom distinct.
  const defaultName = REPORT === "classification"
    ? (COMPACT ? "rapport_classification.docx" : "rapport_classification_complet.docx")
    : `rapport_${REPORT}.docx`;
  const outName = process.env.OUT_NAME || defaultName;
  fs.writeFileSync(path.join(ROOT, outName), buf);
  console.log(`DOCX écrit : ${outName} (${Math.round(buf.length / 1024)} Ko) — ${tableCount} tableaux`);
});
