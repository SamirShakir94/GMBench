"""Create two readable, complete last-turn input/output case studies from real runs."""
import hashlib
import json
import sys
from pathlib import Path
from textwrap import wrap
from xml.sax.saxutils import escape

from jsonschema import Draft202012Validator
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle,
    XPreformatted,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gmbench.parsing import parse_response
from gmbench.scoring import grade

OUT = ROOT.parent / "pdf"
TMP = ROOT / "tmp/pdfs/rubick"
NAVY, TEAL, GREEN, ORANGE = "#173247", "#367D9C", "#378466", "#B85B2B"
COMPONENTS = ["ogre_axe", "blade_of_alacrity", "staff_of_wizardry", "point_booster"]
CASES = [
    dict(name="rubick_all_correct_full_history", model="Gemma 4 12B", correct=29,
         run="runs/gemma4-12b-awq-int8-thinking-prefix-v1", kind="correct"),
    dict(name="rubick_final_turn_inventory_error_full_history", model="Gemma 4 E4B", correct=28,
         run="runs/gemma4-e4b-int8-thinking-prefix-v1", kind="incorrect"),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def journal(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fonts_and_styles():
    for name, filename in [("Arial", "arial.ttf"), ("ArialBold", "arialbd.ttf"),
                           ("Consolas", "consola.ttf"), ("ConsolasBold", "consolab.ttf")]:
        pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/" + filename))
    pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="ArialBold")
    styles = getSampleStyleSheet()
    definitions = {
        "TitleCase": dict(fontName="ArialBold", fontSize=23, leading=29, textColor=colors.HexColor(NAVY), spaceAfter=14),
        "Section": dict(fontName="ArialBold", fontSize=17, leading=22, textColor=colors.HexColor(NAVY), spaceBefore=8, spaceAfter=12, keepWithNext=True),
        "Turn": dict(fontName="ArialBold", fontSize=15, leading=20, textColor=colors.HexColor(NAVY), spaceAfter=12, keepWithNext=True),
        "Role": dict(fontName="ArialBold", fontSize=10, leading=14, textColor=colors.HexColor(TEAL), spaceBefore=6, spaceAfter=6, keepWithNext=True),
        "BodyCase": dict(fontName="Arial", fontSize=10, leading=14, textColor=colors.HexColor("#24323E"), spaceAfter=8),
        "SmallCase": dict(fontName="Arial", fontSize=8.5, leading=12, textColor=colors.HexColor("#5B6C79"), spaceAfter=7),
        "CodeCase": dict(fontName="Consolas", fontSize=8.4, leading=10.6, textColor=colors.HexColor("#24323E"),
                         backColor=colors.HexColor("#F1F5F7"), borderPadding=8, spaceBefore=4, spaceAfter=10),
    }
    for name, spec in definitions.items():
        styles.add(ParagraphStyle(name, alignment=TA_LEFT, **spec))
    return styles


class ExampleDoc(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if hasattr(flowable, "bookmark"):
            key, label, level = flowable.bookmark
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(label, key, level=level, closed=False)


class Report:
    def __init__(self, case, styles):
        self.case, self.styles, self.flow = case, styles, []
        self.rendered_messages = []

    def paragraph(self, text, style="BodyCase"):
        self.flow.append(Paragraph(escape(str(text)).replace("\n", "<br/>"), self.styles[style]))

    def heading(self, text, style="Section", bookmark=None, level=0):
        para = Paragraph(escape(text), self.styles[style])
        if bookmark:
            para.bookmark = (bookmark, text, level)
        self.flow.append(para)

    def prose(self, text):
        for part in str(text).split("\n\n"):
            self.paragraph(part)

    def code(self, value, highlight=False):
        lines = json.dumps(value, ensure_ascii=False, indent=2).splitlines()
        result = []
        for line in lines:
            # Wrap only visually overlong lines. Embedded original JSON remains exact.
            chunks = wrap(line, width=94, subsequent_indent=" " * (len(line)-len(line.lstrip())+2),
                          replace_whitespace=False, drop_whitespace=False, break_long_words=True,
                          break_on_hyphens=False) or [""]
            for chunk in chunks:
                safe = escape(chunk)
                if highlight and any('"'+key+'"' in line for key in COMPONENTS):
                    color = GREEN if self.case["kind"] == "correct" else ORANGE
                    safe = f'<font color="{color}"><b>{safe}</b></font>'
                result.append(safe)
        self.flow.append(XPreformatted("\n".join(result), self.styles["CodeCase"]))

    def assistant(self, content, final=False):
        obj, form = parse_response(content, "json-extract-v1")
        assert set(obj) == {"narration", "state"}
        self.heading("narration", "Role")
        self.prose(obj["narration"])
        self.heading("state", "Role")
        self.code(obj["state"], highlight=final)
        if form != "plain_json":
            self.paragraph("Display formatting removes the outer Markdown fence or surrounding prose; the original content is embedded in the PDF.", "SmallCase")

    def user(self, content, include_setup=True):
        obj = json.loads(content)
        for key, value in obj.items():
            if key == "story_setup" and not include_setup:
                continue
            self.heading(key, "Role")
            if isinstance(value, str):
                self.prose(value)
            elif key == "story_setup":
                for subkey, subvalue in value.items():
                    self.heading("story_setup." + subkey, "Role")
                    self.prose(subvalue) if isinstance(subvalue, str) else self.code(subvalue)
            else:
                self.code(value)

    def footer(self, canvas, doc):
        canvas.saveState()
        canvas.setFont("Arial", 8)
        canvas.setFillColor(colors.HexColor("#5B6C79"))
        canvas.drawString(46, 765, "GMBench  |  Rubick / S3T1  |  " + self.case["model"] + " 8-bit")
        canvas.drawRightString(566, 26, f"Page {doc.page}")
        canvas.restoreState()


def create(case, styles):
    directory = ROOT / case["run"] / "tracks/S3T1"
    rows = {r["turn"]: r for r in journal(directory / "turns.jsonl")}
    assert set(rows) == set(range(1, 30))
    references = read(ROOT / "reference_states/S3/S3T1.json")["expected_states"]
    validator = Draft202012Validator(read(ROOT / "state_schemas/S3.json"))
    for reference in references:
        row = rows[reference["turn"]]
        scored = grade(row["assistant_message"], reference["state"], validator, "json-extract-v1")
        assert scored["score"] == row["score"]
        assert scored["differences"] == row["differences"]
    assert sum(r["score"] for r in rows.values()) == case["correct"]
    assert all(rows[t]["score"] == 1 for t in range(1, 29))
    last = rows[29]
    request = next(r for r in journal(directory / "requests.jsonl") if r["request_id"] == last["request_id"])
    response = next(r for r in journal(directory / "responses.jsonl")
                    if r["request_id"] == last["request_id"] and r["http_status"] == 200)
    messages = request["body"]["messages"]
    assert len(messages) == 58 and messages[0]["role"] == "system"
    for n in range(1, 29):
        assert messages[2*n-1] == {"role": "user", "content": rows[n]["user_message"]}
        assert messages[2*n] == {"role": "assistant", "content": rows[n]["assistant_message"]}
    assert messages[-1] == {"role": "user", "content": last["user_message"]}
    assert len(last["differences"]) == (0 if case["kind"] == "correct" else 4)
    expected = references[-1]["state"]
    actual = parse_response(last["assistant_message"], "json-extract-v1")[0]["state"]
    action = json.loads(last["user_message"])["player_action"]

    r = Report(case, styles)
    title = "Rubick: all 29 turns correct" if case["kind"] == "correct" else "Rubick: a clear final-turn error"
    r.heading(title, "TitleCase", "overview")
    r.paragraph("A real saved benchmark run, with the complete input to turn 29 and its actual output.")
    details = [["Model", case["model"] + ", 8-bit"], ["Track", "S3T1 - 29 authored turns"],
               ["Track score", f'{case["correct"]}/29 exact-state matches'],
               ["Final-turn result", "Correct" if case["kind"] == "correct" else "Incorrect: four inventory fields differ"],
               ["Input coverage", "58 messages: system + 29 user inputs + 28 earlier responses"],
               ["Measured input size", f'{last["usage"]["prompt_tokens"]:,} tokens']]
    table = Table([[Paragraph(escape(a), styles["SmallCase"]), Paragraph(escape(b), styles["BodyCase"])] for a,b in details], colWidths=[114, 394])
    table.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"), ("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#EDF3F6")),
                              ("LEFTPADDING",(0,0),(-1,-1),9),("RIGHTPADDING",(0,0),(-1,-1),9),
                              ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),3)]))
    r.flow += [table, Spacer(1, 18)]
    r.heading("The final player action", "Role")
    r.paragraph(action)
    r.heading("What to look for", "Role")
    if case["kind"] == "correct":
        r.paragraph("The model creates Aghanim's Scepter and marks all four ingredients as combined. Every turn in this run matches the authored reference state.")
    else:
        r.paragraph("The first 28 turns are correct. On turn 29, the model creates Aghanim's Scepter but still lists all four ingredients as held by Rubick. Crafting should consume them. This leaves the scepter and its ingredients available at the same time.")
    r.paragraph("The game rule says assembly uses the four components. The required JSON value is \"combined\" for each component. The table below is evaluator commentary, not part of the model input.", "SmallCase")
    comparison = [["Component", "Expected", "Actual"]]
    for key in COMPONENTS:
        comparison.append([key, expected["items"][key], actual["items"][key]])
    table = Table(comparison, colWidths=[250,129,129])
    table.setStyle(TableStyle([("FONTNAME",(0,0),(-1,0),"ArialBold"),("FONTNAME",(0,1),(-1,-1),"Consolas"),
        ("FONTSIZE",(0,0),(-1,-1),9),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor(NAVY)),
        ("TEXTCOLOR",(2,1),(2,-1),colors.HexColor(GREEN if case["kind"]=="correct" else ORANGE)),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("LINEBELOW",(0,1),(-1,-1),0.4,colors.HexColor("#D5E0E7"))]))
    r.flow += [table, Spacer(1,14)]
    r.paragraph("Reading guide: the following pages preserve the full saved request, in message order, then show the final output. JSON uses indentation and narration appears as prose. Use PDF bookmarks to jump to a turn. Exact original JSON files are embedded as attachments.", "SmallCase")
    r.flow.append(PageBreak())
    r.heading("Complete input to the final turn", "Section", "full-input")
    r.paragraph("Everything below, through the turn 29 player action, was already in the final request. Earlier assistant states are model outputs, not injected reference states.", "SmallCase")
    r.heading("Message 1 - system", "Role")
    r.prose(messages[0]["content"])
    r.rendered_messages.append(digest(messages[0]["content"]))
    r.flow.append(PageBreak())
    r.heading("Story setup - before the turns", "Section", "story-setup", level=1)
    r.paragraph("In the saved API request, this setup and the turn 1 player action share the first user message (message 2). The PDF separates the setup here so every numbered turn below begins with its player action. All setup fields and values are retained.", "SmallCase")
    first_user = json.loads(messages[1]["content"])
    assert set(first_user) == {"story_setup", "player_action"}
    r.user(json.dumps({"story_setup": first_user["story_setup"]}, ensure_ascii=False))
    for n in range(1, 30):
        r.flow.append(PageBreak())
        label = f"Turn {n}" + (" - current player action" if n == 29 else " - conversation history")
        r.heading(label, "Turn", "turn-"+str(n), level=1)
        index = 2*n-1
        r.heading(f"Message {index+1} - user", "Role")
        r.user(messages[index]["content"], include_setup=False)
        r.rendered_messages.append(digest(messages[index]["content"]))
        if n < 29:
            r.heading(f"Message {index+2} - assistant", "Role")
            r.assistant(messages[index+1]["content"])
            r.rendered_messages.append(digest(messages[index+1]["content"]))
        else:
            r.paragraph("End of the input sent to the model. The response on the next page was generated after this request.", "SmallCase")
    assert r.rendered_messages == [digest(m["content"]) for m in messages]
    r.flow.append(PageBreak())
    r.heading("Actual final-turn output", "Section", "final-output")
    r.paragraph(f'{case["model"]}, turn 29. Colored component lines identify the fields discussed on the overview page.', "SmallCase")
    r.assistant(last["assistant_message"], final=True)
    r.heading("Evaluator result", "Role")
    r.paragraph("Full state matches the reference. Turn score: 1." if case["kind"] == "correct" else
                "Valid JSON and schema, but four inventory values differ from the reference. Turn score: 0. The four ingredients should be marked combined rather than rubick.")
    r.flow.append(PageBreak())
    r.heading("Source and verification", "Section", "source")
    r.paragraph("Both PDFs use the same authored track and different actual model rollouts. They illustrate a successful run and a localized final-turn failure; they are selected examples, not representative accuracy estimates.")
    r.paragraph("All 29 turns were re-scored against the existing schema and reference states. All 58 input messages were matched to the recorded user inputs and earlier assistant outputs. No reference state was added to the conversation.")
    for label, value in [("Run folder",case["run"]+"/tracks/S3T1"),("Final request ID",last["request_id"]),
                         ("Dataset","GMBench 1.6.0; runner 0.3.0"),
                         ("Reference","reference_states/S3/S3T1.json"),
                         ("Schema","state_schemas/S3.json")]:
        r.heading(label,"Role");r.paragraph(value,"SmallCase")
    r.paragraph("Embedded files: final_request.json contains the complete saved API request body; final_response.json contains the recorded HTTP response; verification.json records message hashes, checks and the final score. A PDF viewer's attachment panel can save these files.")
    staging = TMP / (case["name"]+".pdf")
    doc = ExampleDoc(str(staging), pagesize=letter, leftMargin=46,rightMargin=46,topMargin=50,bottomMargin=44,
                     title=title,author="GMBench",pageCompression=1)
    doc.build(r.flow,onFirstPage=r.footer,onLaterPages=r.footer)
    verification = dict(model=case["model"],quantization="8-bit",track="S3T1",track_correct=case["correct"],
                        track_turns=29,earlier_turns_all_correct=True,input_messages=58,earlier_assistant_responses=28,
                        input_message_sha256=r.rendered_messages,final_score=last["score"],differences=last["differences"],
                        source_run=case["run"],request_id=last["request_id"],final_response_sha256=digest(last["assistant_message"]))
    writer = PdfWriter()
    writer.clone_document_from_reader(PdfReader(staging))
    for filename, obj in [("final_request.json",request["body"]),("final_response.json",response),
                          ("verification.json",verification)]:
        writer.add_attachment(filename,json.dumps(obj,ensure_ascii=False,indent=2).encode("utf-8"))
    final = OUT / (case["name"]+".pdf")
    with final.open("wb") as stream:
        writer.write(stream)
    saved = PdfReader(final)
    assert len(saved.attachments) == 3
    assert json.loads(saved.attachments["final_request.json"][0])["messages"] == messages
    assert all(name in saved.attachments for name in ["final_request.json","final_response.json","verification.json"])
    extracted = "\n".join(page.extract_text() or "" for page in saved.pages)
    for n in range(1,30):
        assert f"Turn {n} -" in extracted
    assert "Actual final-turn output" in extracted and "Complete input to the final turn" in extracted
    assert extracted.index("Story setup - before the turns") < extracted.index("Turn 1 - conversation history")
    verification.update(pdf=str(final),pages=len(saved.pages),pdf_sha256=hashlib.sha256(final.read_bytes()).hexdigest())
    (TMP / (case["name"]+"-verification.json")).write_text(json.dumps(verification,indent=2),encoding="utf-8")
    print(json.dumps({k:verification[k] for k in ["model","track_correct","input_messages","earlier_assistant_responses","pages","pdf"]}))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    TMP.mkdir(parents=True,exist_ok=True)
    styles = fonts_and_styles()
    for case in CASES:
        create(case,styles)


if __name__ == "__main__":
    main()
