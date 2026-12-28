// Test isolé : ImageRun produit-il bien word/media dans le zip ?
const { Document, Packer, Paragraph, ImageRun } = require("docx");
const fs = require("fs");

const buf = fs.readFileSync(
  "/home/z/my-project/download/SMART_STARTUP_AQUATECH/figures/classification/03_distribution_classes.png"
);
const doc = new Document({
  sections: [{
    children: [
      new Paragraph({
        children: [new ImageRun({
          data: buf,
          type: "png",
          transformation: { width: 500, height: 343 },
        })],
      }),
    ],
  }],
});
Packer.toBuffer(doc).then((b) => {
  fs.writeFileSync("/tmp/t.docx", b);
  console.log("écrit :", b.length, "octets");
});
