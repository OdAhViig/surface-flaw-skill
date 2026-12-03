---
name: surface-flaw-skill
description: >-
  Inspect multi-view product photos (item-pXX folders) for linear scratches and
  local surface defects, and produce a quantified per-group report. Use when the
  task asks to find scratches, dents, chips, or other surface flaws, or to
  evaluate a folder of product images. Deterministic CV proposes candidates,
  including script auto-proposals for faint lines; the host agent judges crops
  and may flag a missed defect with a rough box; scripts measure, merge, and
  finalize.
compatibility: "Agent Skills open standard; Python 3.12+ (tested on 3.12.10); requires an image-reading host agent"
metadata:
  version: "0.7.0"
  stage: "v0.7.0 dense-scratch retune (98.5 pct + stricter geometry); point recall 34.25% -> 41.44%"
allowed-tools: Bash Read Write
---

# Surface Flaw Skill

Detect two families of surface defects in white-background product photos:

- **Linear marks**: scratches, scuffs, cracks.
- **Local defects**: dents, chips, missing material, contamination.

The Skill does not decide semantics by itself. A deterministic CV stage proposes
candidate regions, the host agent looks at the crops and rejects reflections,
edges, seams, and texture, and the scripts measure the accepted candidates. It
never calls a network service.

The host agent is not only an adjudicator. If a defect is visible in an original
view but no candidate box covers it, the agent writes a rough box for it;
`propose.py` measures that ROI and appends a candidate marked
`source: agent_proposal`. The agent supplies only the rough location; the
quantitative measurement stays script-side.

Script-first is conditional: a step stays in scripts only when its measured
accuracy, stability, and runtime are good enough. When they are not, the host
agent performs the step or confirms the script's proposal. This rule applies to
every stage, not only cross-view reasoning.

## Requirements

- Python 3.12+ (tested on 3.12.10); install `numpy`, `opencv-python-headless`,
  `scikit-image`, `scipy`, `pillow` from `requirements.txt`.
- Commands below use `python3`. On Windows that name usually does not exist: use
  `py -3` or the venv interpreter `.venv\Scripts\python.exe`. On macOS/Linux with
  a venv, substitute `.venv/bin/python` (or activate the venv first).
- Install by copying or symlinking this folder (the one containing `SKILL.md`
  and `scripts/`) where the host discovers skills, e.g.
  `<project>/.claude/skills/surface-flaw-skill/`. The commands below assume the
  working directory contains both `images/` and a `surface-flaw-skill/` folder;
  adjust the script path if the folder lives somewhere else.
- The host agent must be able to read images. Step 0 proves it; if the probe
  fails, stop and report that the host cannot run this Skill.
- Input layout: `images/item-pXX/view-YY.png`, one folder per item. Any image
  extension supported by OpenCV is accepted.
- JSON files written by the host agent (`answer.json`, `judgments.json`,
  `agent_proposals.json`, `pose_labels.json`, `cluster_decisions.json`) are read
  as UTF-8 and accept an optional BOM, so Windows tools that emit a BOM work
  unchanged. Files written by the scripts are BOM-free.

## Workflow

Run commands from the directory that contains `images/` and this Skill folder.

### 0. Image-reading probe

```bash
python3 surface-flaw-skill/scripts/probe.py generate --out runs/probe
```

Read `runs/probe/probe.png`. Identify the color and shape of each tile from left
to right. Write `runs/probe/answer.json`:

```json
{"sequence": ["red-square", "blue-circle"]}
```

Use the exact `<color>-<shape>` format; allowed values are listed in
`runs/probe/probe.json`. Then run:

```bash
python3 surface-flaw-skill/scripts/probe.py check --out runs/probe
```

Exit code 0 means the host can read images. Any non-zero exit means the host
cannot run this Skill; stop and report the failure. Do not continue without a
passing probe.

### 1. Run the CV stages

```bash
python3 surface-flaw-skill/scripts/pipeline.py --input images --out runs
```

Optional: `--groups item-p17,item-p27` to limit the run. Script auto-proposals
(step 1b) run by default; pass `--no-auto` to skip them. The pipeline writes:

- `runs/inventory.json` — groups, views, resolution, quality flags.
- `runs/segment/` — object masks, overlays, per-view QA.
- `runs/candidates/` — `candidates.json`, `questions.json`, per-view sheets,
  `auto_report.json`, and candidate crops.

The stages are deterministic and offline. If a mask fails, the view is marked
`fail` and the candidate stage either skips it or marks it; it is never treated
as "no defect". If `--no-auto` is used, say so in the report: the `-aN`
recall channel was not run.

Candidate and mask details:

- Line candidates run both polarities: `line_blackhat_dark` (dark line on a
  lighter surface) and `line_tophat_bright` (bright line on a darker surface).
  Each polarity thresholds on its own response distribution, so a strong dark
  edge cannot hide a weak bright scratch. Cross-polarity duplicate boxes are
  removed by the same IoU/containment dedup.
- The object mask keeps the largest connected component and merges nearby,
  non-background components above `mask_components.merge_area_ratio` (default
  1% of the largest). `merged_components` and `merged_area_ratio` are reported
  per view. This keeps multi-part objects from being reduced to one part; it is
  not a claim that every part belongs to the object.
- Faint bright scratches can still fall below the line threshold (see Limits).

### 1b. Script auto-proposals (default)

The default threshold misses some low-contrast lines. Step 1 runs this stage
automatically for every view with object `D >= 200 px`; it scans the object
surface with a local z-score of the same line response and adds measured `-aN`
candidates. It does not call a model and keeps every `-cN` candidate and
judgment unchanged. To re-run it on an existing candidate output, or to apply it
after `--no-auto`:

```bash
python3 surface-flaw-skill/scripts/auto_propose.py \
  --input images --segment runs/segment \
  --candidates runs/candidates/candidates.json --out runs/candidates
```

The script takes up to 10 local-maximum seed ROIs per view, measures each seed
with the ROI Hough used by `propose.py`, and rejects seeds whose line is too
short, too long, or already covered. Defaults: a distance-transform boundary
band guards the object rim; measured lines must be 10%–90% of the object
diameter `D`; views with `D < 200 px` are skipped (`--min-d`) because pins and
part edges dominate. Views with `D < 350 px` use a smaller window and lower
threshold (`--small-z-window 51`, `--small-sigma 4`, `--small-z-threshold 1.5`);
larger views use `101 / 8 / 2.0`. Edited view sheets are regenerated, and
`auto_report.json` records seeds, measurements, and additions per view.
Re-running is idempotent (overlap dedup at 0.50).

There is no per-sample "does this item need the extra stage" decision: every
view with `D >= 200 px` is scanned, and the host agent filters the additions.
On the 30-group regression, this recovered both known faint defects: all five
`p11` views and `p04` view-03. It also adds part edges, molded text, pins, and
highlights as false positives, especially on clean molded parts; judge `-aN`
candidates exactly like `-cN` candidates. Because the stage is on by default,
the default candidate set is larger than in v0.5; this is expected, not a
regression. See Limits for the measured cost.

### 2. Judge candidates

Read `runs/candidates/questions.json`. It lists every candidate with:

- `candidate_id`, `group_id`, `view`, `label`
- `image`, `sheet`, `crop`
- `bbox`, `source`, `type_hint`, `polarity`, `score`, `measure`

Read each view sheet: the top is the full object with the mask overlay, and the
numbered tiles are candidate crops. Judge each candidate from the crop, using the
context only to orient yourself. `type_hint` is a CV hint, not the answer;
`source` says which stage produced the candidate (`line_blackhat_dark`,
`line_tophat_bright`, `blob_*`, `agent_proposal`, `auto_proposal`), not whether
it is a defect.

Write `runs/candidates/judgments.json`:

```json
{
  "judgments": [
    {
      "candidate_id": "item-p17-view-01-c1",
      "is_defect": true,
      "type": "scratch",
      "confidence": 0.8,
      "reason": "",
      "evidence": "diagonal scratch on the plate surface"
    },
    {
      "candidate_id": "item-p17-view-01-c2",
      "is_defect": false,
      "type": "none",
      "confidence": 0.8,
      "reason": "reflection",
      "evidence": "bright vertical highlight"
    }
  ]
}
```

Rules:

- Answer every candidate in `questions.json`; do not add or omit ids.
- `is_defect` must be `true` or `false`.
- `type` when `is_defect` is true: `scratch`, `scuff`, `crack`, `chip`,
  `missing_material`, `dent`, `contamination`, or `other`.
- `type` when false: `none`.
- `reason` when false: `reflection`, `edge`, `seam`, `texture`, `blur`, or
  `other`.
- `confidence` is 0–1. If the crop is ambiguous, lower it; do not guess high.
- Judge the object, not the background. Reflections, machined seams, mold lines,
  and the object outline are not defects.

### 2b. Propose a missed defect (optional)

Read the original view images (`images/item-pXX/view-YY.png`), not only the
candidate crops. If a defect is clearly visible and no candidate box covers it,
write `runs/candidates/agent_proposals.json`:

```json
{
  "proposals": [
    {
      "group_id": "item-p11",
      "view": "view-01",
      "bbox": [1007, 795, 76, 149],
      "type_hint": "line",
      "evidence": "diagonal scratch on the top surface"
    }
  ]
}
```

`bbox` is `[x, y, w, h]` in **original-image pixels**, not display or resized
coordinates. `type_hint` is `line` for scratches, scuffs, and cracks, and `blob`
for dents, chips, and missing material. Then merge and measure:

```bash
python3 surface-flaw-skill/scripts/propose.py \
  --input images --segment runs/segment \
  --candidates runs/candidates/candidates.json \
  --proposals runs/candidates/agent_proposals.json \
  --out runs/candidates
```

The script appends `-pN` candidates, rebuilds `questions.json` and the affected
sheets, and leaves existing `-cN` ids and judgments untouched. A measured line
uses `measure_status: roi_hough`. A `type_hint: blob` proposal is measured by
Otsu brightness-difference segmentation inside its ROI: the image is split into
dark and bright classes, and the connected component containing the box center
(or the nearest, then largest valid one) is kept. The object mask is the
preferred gate, but the ROI is always available as a fallback: components
containing the box center rank first, then mask-gated over ROI-gated ones. This
matters for a missing-material void, which the background-difference mask
excludes and which may only be measurable against the ROI. Components smaller
than 0.5% or larger than 50% of the ROI, and components with too little
contrast, are rejected. A blob measurement uses
`measure_status: roi_blob` and reports `area_px`, `equivalent_diameter_px`,
`width_px`, and the measured `bbox`; `mask_gate` records whether the object mask
or the ROI alone constrained the search. If no valid component is found (for a
line or a blob), the candidate is `box_only`, has no measured area, and becomes
`unjudgeable` under the tier rules. Re-running the command is idempotent: a
proposal already covered by a candidate is skipped.

Judge every new `-pN` candidate exactly like a `-cN` candidate. A proposal is a
localization hint, not a defect decision.

### 3. Finalize

```bash
python3 surface-flaw-skill/scripts/finalize.py \
  --input images \
  --candidates runs/candidates/candidates.json \
  --judgments runs/candidates/judgments.json \
  --segment runs/segment/segment.json \
  --out runs/final
```

The command fails if a candidate has no judgment. Use `--allow-missing` only
when you intentionally want unanswered candidates marked `pending`.

Outputs:

- `runs/final/final.json` — all groups plus `run_meta`.
- `runs/final/<group>/report.json` — group contract.
- `runs/final/<group>/annotated/*.jpg` — boxes for defects and rejected
  candidates.

### 4. Cross-view aggregation (optional)

If the same defect appears in several views, supply pose labels and let the
script propose clusters. The host agent must give every view a visible face and
an in-plane reference angle; the script never guesses them.

Write `runs/pose_labels.json`:

```json
{
  "item-pXX": {
    "views": {
      "view-01": {"visible_faces": ["front"], "relative_angle_deg": 0},
      "view-02": {"visible_faces": ["front"], "relative_angle_deg": 270}
    }
  }
}
```

A group with five views needs five entries in its `views` object; the example
shows only two for brevity.

`relative_angle_deg` is the clockwise in-plane rotation of the object from the
chosen reference view, `0/360` convention. The reference view itself is
`0`; there is no separate reference-view field. Only `visible_faces` and
`relative_angle_deg` are read; extra fields are ignored (they may be kept for
traceability). Every view in every group must be labelled; a missing label or
empty `visible_faces` makes `finalize.py` exit 2.

First pass, with `--pose` but without decisions:

```bash
python3 surface-flaw-skill/scripts/finalize.py \
  --input images --candidates runs/candidates/candidates.json \
  --judgments runs/candidates/judgments.json \
  --segment runs/segment/segment.json --out runs/final \
  --pose runs/pose_labels.json
```

This writes `runs/final/proposals.json` and one montage per pending cluster under
`runs/final/pending_clusters/`, then exits 2 if any pending cluster needs a
decision. Clusters are split into:

- `high_confidence_clusters` — mutual-nearest pairs with a clear cost margin;
  aggregated automatically.
- `pending_clusters` — plausible clusters that the agent must confirm.
- `singles` — candidates with no cross-view partner.

Read each pending montage and write `runs/final/cluster_decisions.json`:

```json
{
  "decisions": [
    {"cluster_id": "item-p17-p01", "action": "merge",
     "reason": "same long scratch in three views"},
    {"cluster_id": "item-p27-p05", "action": "split",
     "groups": [["item-p27-view-01-c5", "item-p27-view-03-c1",
                 "item-p27-view-05-c5"],
                ["item-p27-view-04-c1"]],
     "reason": "short double line vs separate long line"}
  ]
}
```

Actions:

- `merge` — the members are one physical defect; count once.
- `split` — not one defect. `groups` must partition the members; omit it to make
  every member independent. A subgroup may contain two candidates from one view
  when one long line was cut into segments; the explicit grouping overrides the
  one-candidate-per-view rule.
- `keep` — do not merge; keep each member as a singleton and mark it
  `pending_confirmation`.
- `reject` — the whole cluster is not a defect; members move to `rejected`.

Every pending cluster needs exactly one decision; missing, unknown, or malformed
decisions make `finalize.py` exit 2. `--cluster-decisions` without `--pose` is
also an error. Then rerun the same command with
`--cluster-decisions runs/final/cluster_decisions.json`.

Aggregation rules:

- Rejected candidates (`is_defect: false`) never enter cross-view matching: they
  cannot create a pending cluster, and a group whose candidates are all false
  produces no proposals. Unanswered candidates exist only with `--allow-missing`;
  they may still be matched so they stay visible, but they are reported as
  `pending`, never as evidence.
- One cluster yields one defect record; `present_in = k/n` counts distinct
  evidence views, never summing areas.
- The representative member is the highest tier, then the largest `size_ratio`.
- Non-merged members stay separate; nothing is merged silently.
- A view whose mask is missing or unreadable is excluded from cross-view
  matching and reported in `summary.unjudgeable_views`; its candidates are kept
  as `unjudgeable` records (or `pending` if unanswered), never dropped or
  reported as clean.
- A cross-view defect keeps `cluster_id`; singles carry `cluster_id: null` so
  the field is always present in cross-view mode.

## Output contract

Each group report contains:

- `object`: mask status and a representative equivalent diameter `D`.
- `defects[]`: one record per accepted candidate (per cluster in cross-view
  mode), with `id`, `type`, `tier`, `tier_reason`, `bbox` in original-image
  coordinates, `measure`, `confidence`, `evidence_views`, `present_in`,
  `severity`, `candidate_id`. Cross-view mode adds `candidate_ids` and
  `cluster_id`; `keep` decisions add `pending_confirmation: true`.
- `rejected[]`: candidates judged non-defects, with reason and confidence.
- `pending[]`: unanswered candidates, only with `--allow-missing`.
- `candidates.json` provenance: base candidates use `source: line_*` or
  `blob_*`; agent proposals use `source: agent_proposal`, `provenance: agent`,
  and `measure_status: roi_hough | roi_blob | box_only`, with ids ending in
  `-pN`; script auto-proposals use `source: auto_proposal`,
  `provenance: script`, `measure_status: roi_hough`, and ids ending in `-aN`.
- `summary`: counts of `confirmed`, `below_threshold`, `unjudgeable`,
  `pending_confirmation`, rejected, and pending; `unjudgeable_views` with
  reasons.
- `derived_score`: a reference-only score; it is not an evaluator score and does
  not replace a rubric.
- `views[]`: per-view mask quality.

Measurement basis:

- Line-like types: `size_ratio = skeleton_length / D`; width = area / length.
- Blob-like types: `size_ratio = equivalent_diameter / D`.
- `D = sqrt(4 × visible object area / π)`.
- `tier` rules (v0, uncalibrated): below 25 px or no `D` → `unjudgeable`;
  `size_ratio < 0.05` → `below_threshold`; confidence < 0.50 →
  `below_threshold`; otherwise `confirmed`.

No physical units are emitted: without calibration, only pixels and ratios are
reported. `unjudgeable` is not "no defect".

## Failure handling

- Probe non-zero: stop; the host cannot read images.
- Missing `judgments.json` or missing ids: `finalize.py` exits 2 and lists them.
- Empty mask or mask QA `fail`: affected view is `unjudgeable`; do not report it
  as clean. In cross-view mode the view is excluded from matching, the run
  continues, and its candidates are emitted as `unjudgeable` records.
- A candidate crop that is too small or blurred: judge with low confidence; the
  scripts still report the measurement basis.

## Limits (v0)

- Full end-to-end runs (judge + finalize) have been executed on all 30 groups
  (135 views; 636 candidates at the time, 0 pending / 0 unjudgeable). The shipped
  v0.7.0 defaults produce 662 candidates on the same set; those are not judged
  yet. The four development
  groups (`item-p17`, `item-p27`, `item-p02`, `item-p12`) and six hold-out groups
  (`p04`, `p08`, `p10`, `p11`, `p13`, `p16`) remain the smoke set.
- Line thresholds were retuned for dense scratches in v0.7.0
  (`threshold_percentile` 98.5, `min_area` 80, `max_minor_length` 12,
  `min_eccentricity` 0.85, aggressive fragment dedup at IoU 0.20). On the 30
  groups this covers 19 more truth points and loses 6 (net 62 -> 75 of 181, point
  recall 34.25% -> 41.44%) for +29 candidates (633 -> 662) and +4 clean views with
  candidates. The gained candidates were spot-checked as real faint scratches.
  Caveat: the 636 stage-9 judgments cannot be reused (candidate ids renumber), so
  the tier-level regression is pending; a fresh run needs the host to judge 662
  candidates.
- Boundary-band admission (`line.apply_full_mask`) is **off**: on 3 plate groups it
  appeared to add 23 truth points, but 16 came from components whose bbox was
  0.34-1.08 D^2 (a "line" spanning the whole plate), and with sane size caps the
  honest gain was +5 points for +111 candidates. A stricter band-own threshold
  (99.5/99.8/99.0/98.5) gained zero points. The flag stays for reproducibility.
- Mask hysteresis (`lab_distance.hysteresis`, **off**) is not enabled: it fixes the
  small white parts (`p10` mask grows from the red cap to the whole body, D 135 ->
  260) but makes every mask larger (median D +7.2%, 42 views > 15%), which widens
  the 8% D boundary band: 791 candidates, 71/181 points, 39.23% recall vs
  662 / 75 / 41.44% without it. A "more correct" mask is not automatically better
  for the detector; the small-part misses sit on white/blue junctions.
- Candidate geometry limits can be made object-relative (`scale.enabled`, **off by
  default** as of v0.6.3): `line.min_area`, `line.min_major_length`,
  `line.max_minor_length`, and `blob.min_area` shrink with object scale and are
  capped at the absolute value. It ships off because the 30-group regression found
  no benefit: enabling it added 179 candidates (633 -> 812) and 16 clean views
  with candidates while covering exactly the same 62/181 truth points. Small
  parts fail at segmentation (`p10`'s mask covers only the blue cap), not at the
  area limit, so keep it off until small-part masks are fixed.
- ROI line measurement suppresses a thin band at the silhouette
  (`line_measure.boundary_suppress`, 1% of D clamped to 4-12 px) so a part rim
  cannot out-rank a nearby faint scratch; the mask falls back to the full ROI
  when almost no interior is left (thin parts, small objects). On a synthetic
  rim case the measured segment moved from the outline (216 px, 6 px outside the
  rim) to the scratch (88 px, inside it). Set the flag to `false` to restore the
  old ranking.
- The known faint bright scratch on `item-p11` was originally missed by the base
  line threshold: its tophat response hovers near the percentile cut and breaks
  into sub-threshold fragments. A global low-threshold
  fragment-linking channel was implemented and rejected: pairwise linking
  recovered at most 1/5 views, while tile-adaptive/Hough variants added 40–63
  candidates per view on `p17`/`p27`. Two narrower paths are shipped: an
  agent-proposed ROI plus script-side Hough (step 2b), and the script
  auto-proposal (step 1b), now on by default. Both recovered 5/5 `p11` views;
  the auto path measured 82.8–161.0 px (size ratios 0.103–0.211) and also
  recovered `p04` view-03. The auto path is not free: on 30 groups it added 128
  candidates (+25.2% over 508), mostly molded text, part edges, and highlights
  on clean parts, so the default run needs those additions judged too. `p16`
  and other objects with `D < 200 px` are skipped because their auto candidates
  were pins; on those views a clean report still means "no candidate found",
  not proof of no defect. On `p10` view-02 the object mask covers only the blue
  cap, not the white body where the defect sits, so the blob proposal is
  segmented against the ROI alone (`mask_gate: roi`). Its 110×110 ROI measures
  5014 px (equivalent diameter 79.9 px, `size_ratio_blob` 0.60), enough to be
  confirmed at confidence 0.65; see the over-measurement caveat below.
- Neither proposal path is a detector. Step 2b depends on the host agent
  noticing the defect in the original view; step 1b finds line-like seeds with
  no semantics and therefore emits part edges, pins, and molded text as well as
  scratches. Both only localize; the crop must be judged. A proposal already
  covered by a candidate is skipped; a `box_only` proposal has no measured area
  and is `unjudgeable`. The rough box is trusted for localization, so a box on
  the wrong feature can yield a real but irrelevant line. Blob measurement has
  the mirror weakness: it merges same-color material that touches the flaw, so
  the reported area is an upper bound. On `p10` the dark component includes the
  blue base next to the jagged white-material gap, not only the void. The object
  mask does not fix this here because it is under-segmented (blue cap only), and
  a mask that excludes the void itself cannot be used to clip it. Hough returns
  the longest supported segment, not the full collinear line, so a fragmented
  scratch can be under-measured (`p11` view-02: 82.8 px) while a neighboring
  segment can be over-measured (`p04`: 155.6 px auto vs 87.9 px agent proposal).
- Mask merging improves multi-part objects (e.g. `p16` `D` +0.8% to +6.0% on
  three views) but does not necessarily unlock more candidates on very small
  parts; the boundary band still erodes pins and thin appendages.
- Cross-view matching works only with complete pose labels. Script clustering is
  a proposal, not a decision: dense scratches can be over- or under-merged, and
  the agent confirms every pending cluster.
- Candidates that split one long scratch within a single view stay separate even
  after cross-view matching; two clusters can still describe segments of the
  same physical line unless the agent splits/merges explicitly.
- Thresholds, matching parameters, and the reference-score weights are starting
  values, not calibrated.
- `min_defect_px` currently uses the response-threshold area, not the area at the
  final crop input scale.

## Files

```text
surface-flaw-skill/
├── SKILL.md
└── scripts/
    ├── pipeline.py      # inventory -> segment -> candidates -> auto proposals
    ├── inventory.py     # manifest and quality flags
    ├── segment.py       # object mask and mask QA
    ├── candidates.py    # line/blob candidates, crops, sheets, questions
    ├── auto_propose.py  # script-side local-z seeds + ROI measurement, merge -aN
    ├── propose.py       # measure agent ROIs (line Hough, blob Otsu), merge -pN
    ├── probe.py         # host image-reading handshake
    └── finalize.py      # judgments -> tiers, cross-view proposals, reports,
                         # annotations, reference score
```
