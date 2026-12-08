# Journal venue for the behaviour paper (checked 2026-12-08 on the official pages, read in a browser)

Decision (2026-12-08): target Technology in Society first (advisor The Anh Han's first choice); IJCAI 2027 dropped.
Fallbacks in order: Advances in Complex Systems special issue (advisor is guest editor), then Chaos, Solitons & Fractals.
Only one venue at a time (Elsevier submission declaration: "not under consideration for publication elsewhere").

## 1. Technology in Society (Elsevier, ISSN 0160-791X)

Pages: https://www.sciencedirect.com/journal/technology-in-society/about/aims-and-scope and
https://www.sciencedirect.com/journal/technology-in-society/publish/guide-for-authors

- Metrics on the journal page: CiteScore 25.4, Impact Factor 12.9.
- Scope: technological change and its social, economic, business and governance effects; welcomes quantitative,
  mixed-methods and theoretical approaches to technology forecasting, government policy and ethics. Fit risk: the
  editors screen first, so the paper must lead with the societal and governance question (AI race, safety
  regulation, what LLM agents in a race imply for policy), not with LLM benchmarking.
- Review: double anonymized. Submit a separate title page (authors, affiliations, corresponding e-mail,
  acknowledgments, competing interests) and an anonymized manuscript. Editors screen; then at least two reviewers.
- Files: LaTeX source (.tex) plus a PDF; Elsevier LaTeX template encouraged (elsarticle). Figures also as separate files.
- Abstract at most 250 words. Keywords 1 to 7, avoid multi-word keywords joined by "and" or "of".
- Highlights encouraged: separate file with "highlights" in the name, 3 to 5 bullets, each at most 85 characters.
- No page or word limit stated in the guide.
- Sections numbered 1, 1.1, 1.1.1; appendices A, B with Eq. (A.1), Table A.1.
- CRediT author contributions required. Vitae: at most 100 words per author.
- References: APA 7 style, any consistent format accepted at submission; DOIs where available; every reference must
  be real.
- Research data: Option C. Deposit data in a repository and give the link at submission, or state why not.
- Generative AI: allowed with human oversight, "never ... as a substitute for human critical thinking". Declaration
  section before the references, title "Declaration of generative AI and AI-assisted technologies in the manuscript
  preparation process", text "During the preparation of this work the author(s) used [TOOL] to [REASON]. After using
  this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the
  content of the published article." AI tools cannot be authors.
- Preprints allowed (arXiv or SSRN at submission); not counted as prior publication.
- Funding statement required; if none: "This research did not receive any specific grant from funding agencies in
  the public, commercial, or not-for-profit sectors."
- Competing interests: declarations tool, uploaded as .docx.
- Open access optional (hybrid); APC not read on the page.

## 2. Advances in Complex Systems special issue (World Scientific)

Page: https://www.worldscientific.com/page/acs/callforpapers02

- Title: Special Issue on Evolutionary Dynamics and Artificial Intelligence in Complex Adaptive Systems.
- Guest editors: The Anh Han (Teesside), Alessandro Di Stefano (Teesside), Doanh Nguyen-Ngoc (VinUniversity),
  Matjaz Perc (Maribor).
- Deadline: manuscripts due 30 June 2027, reviewed as they arrive.
- Scope requirement: work on LLMs or governance "should explicitly address an evolutionary or collective-adaptation
  question". Listed topics include evolutionary dynamics of LLM-based agents, evolutionary game theory and social
  dilemmas, governance of human-AI populations.
- Submit via https://www.editorialmanager.com/acs/Default.aspx, section "Special issue on evolutionary dynamics and
  artificial intelligence in complex adaptive systems".
- Hybrid journal; optional open access APC USD 2,500 plus tax.
- Note: the advisor is a guest editor and a likely co-author; the journal handles such conflicts, but declare it.

## 3. Chaos, Solitons & Fractals (Elsevier)

Page: https://www.sciencedirect.com/journal/chaos-solitons-and-fractals/about/aims-and-scope

- Metrics on the journal page: CiteScore 9.5, Impact Factor 5.7.
- Scope includes complex networks, self-organization and emergent phenomena, socio-economic systems, theory of AI
  and machine learning. Papers must be of interdisciplinary interest and accessible to non-specialists; out-of-scope
  submissions are desk rejected. An EGT section would make the fit explicit.
- Same Elsevier AI and data policies as above.

## What changes from the IJCAI version

1. Add a theory section (advisor's request): finite-population evolutionary game analysis of the AI race model,
   with the LLM-measured strategies entered as invaders or residents, as in the AAMAS version and the advisor's
   earlier work. Existing code: scripts/reproduce_egt_model.py, analyze_egt_beta_sensitivity.py,
   analyze_egt_admitted_routes.py, build_egt_frontier_invasion.py, build_egt_frontier_insights.py.
2. Reframe for a society and policy readership: what it means for AI governance that deployed LLM agents race the
   way they do; policy implications section.
3. Elsevier format: elsarticle, anonymized manuscript plus title page, highlights, keywords, CRediT, data
   availability link, AI declaration, APA references.
4. No IJCAI page limit: supplement material can move back into the body or appendices.
