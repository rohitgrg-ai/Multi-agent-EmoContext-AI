"""Build eval/response_rating_sheet.xlsx from eval/response_rating_sheet.csv, for easier manual rating.

    python eval/make_rating_workbook.py

Same 30 items, same order, same columns as the CSV; nothing is added or removed from the content. The workbook only
adds layout: wrapped text, wide columns, a frozen header row, and 1/2/3 drop-downs in the four rating columns.
Standard library only (an .xlsx file is a zip of XML parts). Does not read the answer key.
"""
import csv, zipfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).parent
SRC, OUT = HERE / "response_rating_sheet.csv", HERE / "response_rating_sheet.xlsx"
WIDTHS = [6, 40, 11, 11, 40, 55, 45, 11, 11, 13, 13, 35]
RATING_COLS = "HIJK"
GUIDE = [
    "How to rate (full rubric with examples: eval/RATING_INSTRUCTIONS.md and eval/RATING_RUBRIC.md)",
    "Scale for every criterion: 1 = poor, 2 = acceptable, 3 = good. Pick from the drop-down in columns H-K.",
    "Empathy: is the suggested reply warm and appropriate to the writer's situation and tone?",
    "Relevance: does the suggested reply respond to what the post is actually about, from the right perspective?",
    "Consistency: do the explanation and the context_reading tell the same story (sarcastic vs literal, same meaning)?",
    "Faithfulness: is everything in the explanation supported by the post, and does it report system_emotion / "
    "system_sentiment accurately? (Judge the reporting, not whether the system's label is right.)",
    "Use the comment column for anything notable, and always for a score of 1.",
    "Rate each row on its own. Please do not open eval/results/rating_key.json or the report's Critic section until "
    "all 30 rows are done.",
]


def cell(ref, value, style):
    if isinstance(value, int):
        return f'<c r="{ref}" s="{style}"><v>{value}</v></c>'
    return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(value)}</t></is></c>'


def sheet_xml(rows, header):
    cols = "".join(f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>' for i, w in enumerate(WIDTHS, 1))
    letters = [chr(65 + i) for i in range(len(header))]
    body = ['<row r="1">' + "".join(cell(f"{l}1", h, 1) for l, h in zip(letters, header)) + "</row>"]
    for n, row in enumerate(rows, 2):
        cells = []
        for l, h in zip(letters, header):
            value = int(row[h]) if h == "item" else row[h]
            cells.append(cell(f"{l}{n}", value, 3 if l in RATING_COLS else 2))
        body.append(f'<row r="{n}">' + "".join(cells) + "</row>")
    last = len(rows) + 1
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" '
            'state="frozen"/></sheetView></sheetViews>'
            f'<cols>{cols}</cols><sheetData>{"".join(body)}</sheetData>'
            '<dataValidations count="1"><dataValidation type="list" allowBlank="1" showErrorMessage="1" '
            f'errorTitle="Rating" error="Enter 1, 2 or 3." sqref="H2:K{last}"><formula1>"1,2,3"</formula1>'
            '</dataValidation></dataValidations>'
            '<pageMargins left="0.4" right="0.4" top="0.5" bottom="0.5" header="0.3" footer="0.3"/></worksheet>')


def guide_xml():
    rows = "".join(f'<row r="{i}">{cell(f"A{i}", text, 1 if i == 1 else 2)}</row>' for i, text in enumerate(GUIDE, 1))
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<cols><col min="1" max="1" width="120" customWidth="1"/></cols>'
            f'<sheetData>{rows}</sheetData></worksheet>')


STYLES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
          '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
          '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
          '<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
          '<fill><patternFill patternType="solid"><fgColor rgb="FFFFF4CC"/></patternFill></fill></fills>'
          '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
          '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
          '<cellXfs count="4">'
          '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
          '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1" applyAlignment="1">'
          '<alignment wrapText="1" vertical="top"/></xf>'
          '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">'
          '<alignment wrapText="1" vertical="top"/></xf>'
          '<xf numFmtId="0" fontId="0" fillId="2" borderId="0" xfId="0" applyFill="1" applyAlignment="1">'
          '<alignment horizontal="center" vertical="top"/></xf>'
          '</cellXfs></styleSheet>')


def main():
    with open(SRC, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle); header = reader.fieldnames; rows = list(reader)
    assert len(header) == len(WIDTHS) and header[7:11] == ["empathy_1to3", "relevance_1to3", "consistency_1to3",
                                                            "faithfulness_1to3"], header
    ct = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/>'
          '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
          '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
          '<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
          '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
          '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>')
    workbook = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                '<sheet name="Ratings" sheetId="1" r:id="rId1"/><sheet name="How to rate" sheetId="2" r:id="rId2"/>'
                '</sheets></workbook>')
    wb_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
               '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
               '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
               '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
               '</Relationships>')
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in (("[Content_Types].xml", ct), ("_rels/.rels", rels), ("xl/workbook.xml", workbook),
                           ("xl/_rels/workbook.xml.rels", wb_rels), ("xl/styles.xml", STYLES),
                           ("xl/worksheets/sheet1.xml", sheet_xml(rows, header)), ("xl/worksheets/sheet2.xml", guide_xml())):
            z.writestr(name, text)
    print(f"wrote {OUT.name} ({len(rows)} items)")


if __name__ == "__main__":
    main()
