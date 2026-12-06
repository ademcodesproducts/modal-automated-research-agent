"""Build presentation.pptx — 5 slides, Modal-dark theme. Upload to Google Slides as-is."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

BG = RGBColor(0x0A, 0x0A, 0x0A)
CARD = RGBColor(0x14, 0x14, 0x14)
LINE = RGBColor(0x26, 0x26, 0x26)
TXT = RGBColor(0xED, 0xED, 0xED)
MUT = RGBColor(0x9A, 0x9A, 0x9A)
DIM = RGBColor(0x63, 0x63, 0x63)
GREEN = RGBColor(0x7F, 0xEE, 0x64)
FONT = "Inter"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide():
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    return s


def box(s, x, y, w, h):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.text_frame.word_wrap = True
    return tb.text_frame


def para(tf, text, size=14, color=TXT, bold=False, first=False, space_after=6, bullet=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_after = Pt(space_after)
    run = p.add_run()
    run.text = ("• " + text) if bullet else text
    f = run.font
    f.size = Pt(size)
    f.color.rgb = color
    f.bold = bold
    f.name = FONT
    return p


def eyebrow(s, text, y=0.55):
    tf = box(s, 0.7, y, 12, 0.4)
    para(tf, text.upper(), size=12, color=DIM, bold=True, first=True)


def accent(s, y=1.0):
    bar = s.shapes.add_shape(1, Inches(0.7), Inches(y), Inches(0.55), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = GREEN
    bar.line.fill.background()


def card(s, x, y, w, h, title, body, tsize=15, bsize=12.5):
    r = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid()
    r.fill.fore_color.rgb = CARD
    r.line.color.rgb = LINE
    r.line.width = Pt(0.75)
    tf = r.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.22)
    tf.margin_top = Inches(0.14)
    para(tf, title, size=tsize, color=GREEN, bold=True, first=True)
    para(tf, body, size=bsize, color=MUT, space_after=0)


# ---------------------------------------------------------------- 1 · title
s = slide()
tf = box(s, 0.7, 2.3, 11.9, 1.2)
para(tf, "Automated Contamination Lab", size=54, bold=True, first=True)
tf = box(s, 0.7, 3.5, 11.5, 1.6)
para(tf, "An agent that runs benchmark-contamination experiments end-to-end on Modal.",
     size=20, color=MUT, first=True)
para(tf, "Give it a claim — get back a reproducible experiment with statistics, not vibes.",
     size=20, color=MUT)
tf = box(s, 0.7, 6.4, 11.9, 0.5)
para(tf, "MomenTUM Hackathon · Modal track", size=14, color=DIM, first=True)

# ---------------------------------------------------------------- 2 · why
s = slide()
eyebrow(s, "The research question")
tf = box(s, 0.7, 1.0, 12, 1.0)
para(tf, "Are a model's benchmark gains real ability — or contamination?", size=32,
     bold=True, first=True)
accent(s, 2.0)
tf = box(s, 0.7, 2.3, 12, 1.6)
para(tf, "Reasoning-RL models train on puzzle generators (Countdown, SynLogic). Their scores on those"
     " benchmarks may just be familiarity. Answering this honestly means generating fresh items,"
     " deduplicating them against the model's actual training set, evaluating a panel of models,"
     " and bootstrapping the difference — days of babysitting by hand.", size=16, color=MUT, first=True)
card(s, 0.7, 4.3, 3.9, 2.2, "The manual way",
     "Generate items, check overlap with the training set by hand, script eval calls, eyeball "
     "accuracy tables. Slow, error-prone, and nobody can reproduce it.")
card(s, 4.75, 4.3, 3.9, 2.2, "The claim → report loop",
     "POST a research claim to one endpoint. An agent plans the experiment, infrastructure "
     "executes it, and a cited report comes back — with a full provenance trail.")
card(s, 8.8, 4.3, 3.9, 2.2, "Why it matters",
     "Contamination findings are only credible if the eval items are provably fresh and every "
     "number traces to raw model responses. This bakes that in from the start.")

# ---------------------------------------------------------------- 3 · pipeline
s = slide()
eyebrow(s, "How it works")
tf = box(s, 0.7, 1.0, 12, 0.7)
para(tf, "Six stages — LLMs decide, deterministic code measures", size=32, bold=True, first=True)
accent(s, 1.85)
steps = [
    ("1 · Plan", "LLM (Model API)", "DeepSeek writes the experiment spec — task, sizes, generators, "
     "budget — clamped to safe limits. It can even write a brand-new puzzle generator."),
    ("2 · Generate", "Deterministic", "Seeded draws from each generator + SynLogic cloned inside a "
     "Sandbox. Anything matching the real training set is dropped."),
    ("3 · Evaluate", "Measured quantity", "items × models × prompt-variants fan out in parallel — "
     "one container per model, all calls through Model APIs."),
    ("4 · Verify", "Deterministic", "Every answer parsed and checked by harness verifiers inside a "
     "throwaway Sandbox."),
    ("5 · Analyze", "Deterministic", "Paired bootstrap: accuracy per item set, generator gap, "
     "difference-in-differences, ranking flips."),
    ("6 · Report", "LLM (Model API)", "One agent writes the report from the statistics only; a "
     "second one audits the methods."),
]
W, H = 3.9, 2.35
for i, (t, kind, d) in enumerate(steps):
    x = 0.7 + (i % 3) * (W + 0.15)
    y = 2.2 + (i // 3) * (H + 0.15)
    r = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(W), Inches(H))
    r.fill.solid(); r.fill.fore_color.rgb = CARD
    r.line.color.rgb = LINE; r.line.width = Pt(0.75)
    tf = r.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.18); tf.margin_top = Inches(0.12)
    para(tf, t, size=15, color=TXT, bold=True, first=True)
    para(tf, kind, size=11, color=GREEN, bold=True)
    para(tf, d, size=11.5, color=MUT, space_after=0)
tf = box(s, 0.7, 7.0, 12, 0.4)
para(tf, "The LLM cannot move the numbers: every inferential step is seeded and reproducible.",
     size=13, color=DIM, first=True)

# ---------------------------------------------------------------- 4 · modal
s = slide()
eyebrow(s, "Why Modal")
tf = box(s, 0.7, 1.0, 12, 0.7)
para(tf, "Every stage is a Modal primitive — the platform is the pipeline", size=30, bold=True, first=True)
accent(s, 1.85)
feats = [
    ("Model APIs", "Three shared endpoints (DeepSeek, GLM, Inkling) as eval subjects — and the same "
     "API drives the planner, report writer, and methods critic. Pay-per-token, zero hosting."),
    ("Sandboxes", "Three distinct uses: clone the SynLogic repo at a pinned commit, execute "
     "agent-written generator code, and score every response — all in throwaway isolation."),
    ("GPUs + vLLM", "Models absent from the endpoint library (the RL checkpoint that trained on "
     "Countdown; SynLogic-7B) are self-hosted as vLLM web servers on T4/L4 — the 'exposed' side of the DiD."),
    ("Scale-out + serving", "evaluate_model_jobs.starmap fans out hundreds of calls across "
     "containers; a FastAPI/ASGI app serves the UI and REST; all artifacts land on a Volume."),
]
W, H = 6.0, 2.4
for i, (t, d) in enumerate(feats):
    x = 0.7 + (i % 2) * (W + 0.15)
    y = 2.2 + (i // 2) * (H + 0.15)
    r = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(W), Inches(H))
    r.fill.solid(); r.fill.fore_color.rgb = CARD
    r.line.color.rgb = LINE; r.line.width = Pt(0.75)
    tf = r.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.2); tf.margin_top = Inches(0.14)
    para(tf, t, size=16, color=GREEN, bold=True, first=True)
    para(tf, d, size=13, color=MUT, space_after=0)

# ---------------------------------------------------------------- 5 · results
s = slide()
eyebrow(s, "What a run produces")
tf = box(s, 0.7, 1.0, 12, 0.7)
para(tf, "Findings, not vibes — and every number traceable", size=32, bold=True, first=True)
accent(s, 1.85)
tf = box(s, 0.7, 2.1, 5.9, 4.6)
para(tf, "Observed in real runs", size=16, color=GREEN, bold=True, first=True)
para(tf, "Model rankings flip between the static benchmark set (G1) and held-out gold items — "
     "the signature of contamination.", size=14, color=MUT, bullet=True)
para(tf, "Accuracy degrades with puzzle size beyond the training range; truncation rates expose "
     "where models silently fail.", size=14, color=MUT, bullet=True)
para(tf, "Agent-written generators execute in Sandboxes and join the eval as a new 'away' "
     "distribution — exit code and candidate count recorded.", size=14, color=MUT, bullet=True)
para(tf, "With the exposed model deployed: a real difference-in-differences estimate of the "
     "home-advantage effect.", size=14, color=MUT, bullet=True)
tf = box(s, 6.8, 2.1, 5.9, 4.6)
para(tf, "Provenance, by construction", size=16, color=GREEN, bold=True, first=True)
para(tf, "Every item carries its seed, generator, and git commit.", size=14, color=MUT, bullet=True)
para(tf, "Training-set exclusion counts are reported — the dedup is auditable.", size=14, color=MUT, bullet=True)
para(tf, "All raw responses logged; stats.json, report, audit, and plots persist on a Volume.",
     size=14, color=MUT, bullet=True)
para(tf, "A methods-critic LLM pass audits pairing, contamination checks, and power — and flags "
     "its own limitations.", size=14, color=MUT, bullet=True)
tf = box(s, 0.7, 6.9, 12, 0.4)
para(tf, "github.com/ademcodesproducts/modal-automated-research-agent", size=13, color=DIM, first=True)

prs.save("presentation.pptx")
print("wrote presentation.pptx")
