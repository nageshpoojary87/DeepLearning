# Feedback — DA 225o Deep Learning Quiz Site

Reviewed: index.html + all 10 lecture HTML files (L01–L10)

---

## P1 — Critical (Breaks Rendering)

### 1. Encoding corruption in L02, L03, L04
All emoji and several special symbols are garbled in L02 (PredvsGen), L03 (SDD), and L04 (Tokenization). Root cause: an early `PowerShell Set-Content` call read these files as Windows-1252 and wrote back double-encoded UTF-8. Partial fixes were applied for em-dash, middle-dot, and arrows — but emoji (📝, ✅, ❌, tbox title icons) and other multi-byte symbols remain broken.

**Visible symptoms:**
- `📝` renders as `ðŸ"` in nav and quiz badges
- `✅` renders as `âœ…` in answer explanations  
- `❌` renders as `â❌` in misconception labels
- Tbox title emoji (📖, 🎯, ❓, 📐, 💡, etc.) all garbled

**Fix:** Restore clean original content from git for these 3 files, then re-apply the legitimate changes (lecture renumbering and name removal) with proper UTF-8 encoding.

---

### 2. Encoding corruption in index.html card descriptions
Three characters remain double-encoded in the card descriptions visible directly on the landing page:

| Card | Corrupt text | Should be |
|------|-------------|-----------|
| L05 Training | `learning â‰  optimization` | `learning ≠ optimization` |
| L08 RLHF | `â‚¹1 crore/100K pairs` | `₹1 crore/100K pairs` |
| L10 MCP | `NÃ—M problem` | `N×M problem` |

**Fix:** Apply targeted byte-level substitution for rupee (₹), not-equal (≠), and multiplication (×) signs.

---

### 3. Dangling separator in index.html hero subtitle
After the professor's name was removed, a leading ` · ` was left behind, making the subtitle start with a separator character rather than text.

**Current:** `· Interactive lecture quizzes with tutorials, worked examples, and instant feedback.`  
**Should be:** `Interactive lecture quizzes with tutorials, worked examples, and instant feedback.`

---

## P2 — Navigation (User Experience)

### 4. No "Back to Index" link in 4 lecture files
Students who open a lecture directly (e.g. shared link or bookmark) have no way to navigate back to the main course index without using the browser back button.

| File | Back link? |
|------|-----------|
| L01_WhatIsAI | ❌ Missing |
| L02_PredvsGen | ❌ Missing |
| L03_SDD | ✅ Present |
| L04–L08 | ✅ Present |
| L09_AgenticPatterns | ❌ Missing |
| L10_MCP_A2A | ❌ Missing |

**Fix:** Add a `← Home` nav item as the first item in all lecture nav bars, consistently linking to `index.html`.

---

### 5. Nav labels inconsistency between L01/L02 and L04–L10
L01 and L02 use verbose nav labels ("Three-Question Test", "SDD & Workflow") while all rewritten files use compact 2–3 word labels ("BPE Concepts", "Agent Loop"). The inconsistency makes L01/L02 navbars visually heavier.

---

## P3 — Content Quality

### 6. Question count inconsistency — L01, L02, L03 still at 30 questions
L04–L10 were rewritten to 36 questions (6 per quiz). L01, L02, L03 still have 30 questions (5 per quiz). The index.html correctly shows the difference (30 Qs vs 36 Qs), but the quiz subtitle inside these files still says "5 questions" while all other files say "6 questions". This creates an inconsistent experience.

**Recommendation:** Either upgrade L01–L03 to 6 questions per quiz (preferred for uniformity), or make the index cards clearly distinguish "30 Qs (legacy)" vs "36 Qs (full)".

---

### 7. Footer inconsistency across files
Some files have `Dept. of Computational and Data Sciences · IISc Bengaluru`, others have just `IISc Bengaluru`. This inconsistency suggests the footer was updated selectively.

**Fix:** Standardize all footers to: `DA 225o · Deep Learning · Summer 2026 · IISc Bengaluru`.

---

### 8. index.html hero stat "60 Quiz Sections" is misleading
"60 Quiz Sections" is technically accurate (10 files × 6 quiz sections = 60) but could be expressed more clearly. Users expect to see "topic count" or "section count" rather than a quiz metric. A clearer label would be `60 Sections` or `6 Topics per Lecture`.

---

## P4 — Minor Polish

### 9. CSS comments in index.html have box-drawing character corruption
The CSS comment decorators `── HERO ──` appear as `â"€â"€ HERO â"€â"€` in the source. This doesn't affect rendering but makes the source unreadable.

**Fix:** Replace with plain ASCII comment decorators: `/* -- HERO -- */`.

---

### 10. No `<meta name="description">` tags
If any lecture file is shared as a link (WhatsApp, email, social), the browser or preview renderer has no description text to show — it falls back to grabbing random text from the page body.

**Fix:** Add `<meta name="description" content="...">` to each file with a 1-sentence summary of that lecture's content.

---

### 11. Score display initialises at "0 / N" before any question is answered
The progress bar and score label show `0 / 6` before the user starts. This is fine functionally but slightly jarring visually — the score counter being visible before interaction creates a "you haven't started yet" feel.

**Recommendation (optional):** Show `– / 6` or just the section label until the first question is answered.

---

### 12. No "scroll to top" or inter-lecture navigation at the bottom of lecture files
After completing all 6 quizzes in a lecture, the user is at the page footer with no obvious next step. A "Back to Index" button or "Next Lecture →" link in the footer would improve flow significantly.

---

## Summary Table

| # | Issue | Files Affected | Priority |
|---|-------|---------------|----------|
| 1 | Emoji and symbol encoding corruption | L02, L03, L04 | P1 Critical |
| 2 | ₹, ≠, × corrupted in card descriptions | index.html | P1 Critical |
| 3 | Dangling `·` in hero subtitle | index.html | P1 Critical |
| 4 | Missing Back to Index nav link | L01, L02, L09, L10 | P2 Navigation |
| 5 | Nav label verbosity inconsistency | L01, L02 | P2 Navigation |
| 6 | 30 vs 36 question count inconsistency | L01, L02, L03 | P3 Content |
| 7 | Footer text inconsistency | All | P3 Content |
| 8 | "60 Quiz Sections" stat label | index.html | P3 Content |
| 9 | CSS comment corruption | index.html | P4 Polish |
| 10 | Missing meta description tags | All | P4 Polish |
| 11 | Score shows 0/N before first answer | L04–L10 | P4 Polish |
| 12 | No footer navigation after last quiz | All | P4 Polish |
