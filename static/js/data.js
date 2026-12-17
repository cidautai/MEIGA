// =====================================================================
//  All page content that is tabular / repetitive lives here.
//  Edit this file instead of the HTML. Numbers come from the MEIGA paper
//  (arxiv_MEIGA.pdf) and the dataset card (MEIGA_dataset_card.md).
// =====================================================================
const GT = "GT"; // task labelled by this model, so it is not evaluated on it
const ind = v => ({ v, mark: "*" }); // indicative value, excluded from best / second best

window.PAGE_DATA = {

  // ---- Questions per task (donut chart) ------------------------------
  // Train + test, one labelling round (dataset card). Colour groups by level.
  tasks: [
    { label: "Counting",           count: 2519, level: "Perception" },
    { label: "Existence",          count: 4335, level: "Perception" },
    { label: "Attribute",          count: 2929, level: "Perception" },
    { label: "Spatial",            count: 2444, level: "Perception" },
    { label: "Motion direction",   count: 2812, level: "Temporal" },
    { label: "Event order",        count: 2519, level: "Temporal" },
    { label: "Temporal grounding", count: 4332, level: "Temporal" },
    { label: "Ego action",         count: 4134, level: "Driving reasoning" },
    { label: "Hazards",            count: 1844, level: "Driving reasoning" },
    { label: "Traffic signs",      count: 3179, level: "Driving reasoning" },
  ],

  // Clip distribution (%), supplementary Fig. 11.
  distributions: [
    { name: "Daytime",    items: [["Day", 76.2], ["Night", 13.5], ["Dawn + dusk", 10.3]] },
    { name: "Difficulty", items: [["Easy", 20.4], ["Medium", 58.9], ["Hard", 20.7]] },
    { name: "Ego speed",  items: [["Slow", 10.7], ["Medium", 27.2], ["Fast", 26.4], ["Highway", 35.7]] },
  ],

  // ---- Degradation gallery ------------------------------------------
  // Clips and captions live in gallery-data.js (generated); this only sets the tabs.
  galleryTabs: [
    { key: "type",    label: "Degradation" },
    { key: "daytime", label: "Time of day" },
    { key: "speed",   label: "Ego speed" },
  ],

  // ---- Main results table (Table 3) -----------------------------------
  // Mean gpt-oss-20b judge score (1–5) on the 923 test clips.
  results: {
    higherIsBetter: true,
    decimals: 2,
    fixedColumns: ["Model", "Params"],
    groups: ["Counting", "Existence", "Attribute", "Spatial", "Motion dir.", "Event order",
             "Temporal gr.", "Ego action", "Hazards", "Traffic signs", "All"]
             .map(name => ({ name, columns: ["Clean", "Deg."] })),
    // Which sub-columns each view shows; the first view is the default.
    views: [
      { label: "Degraded", columns: ["Deg."] },
      { label: "Clean", columns: ["Clean"] },
      { label: "Both", columns: ["Clean", "Deg."], combined: true }, // one "clean / deg" cell per task, as in the paper
    ],
    sections: [
      { name: "Large VLMs (zero-shot)", rows: [
        { fixed: ["Gemma 4", "31B"],    scores: [4.30,4.25, 4.66,4.60, 4.49,4.34, 4.77,4.66, 3.92,3.98, 4.54,4.03, 3.21,3.13, 4.66,4.66, 4.03,4.11, 3.86,3.53, 4.23,4.12] },
        { fixed: ["Mistral", "128B"],   scores: [4.03,4.09, 4.60,4.45, 4.31,3.98, 4.60,4.39, 3.88,3.92, 3.60,3.51, 2.77,2.81, 4.19,4.31, GT,GT, 3.32,2.86, ind(3.90),ind(3.80)] },
        { fixed: ["DeepSeek", "284B"],  scores: [4.12,4.09, GT,GT, 4.49,4.26, 4.77,4.70, 3.91,3.78, 3.89,3.93, 3.30,3.23, 4.54,4.55, 3.97,3.91, 3.78,3.36, ind(4.06),ind(3.95)] },
        { fixed: ["Step", "198B"],      scores: [4.34,4.28, 4.66,4.60, GT,GT, 4.75,4.70, 4.15,4.04, 4.18,4.11, 2.63,2.61, 4.65,4.68, 3.63,3.59, 4.04,3.71, ind(4.10),ind(4.02)] },
        { fixed: ["Llama 4", "109B"],   scores: [3.89,3.78, 4.35,4.26, 4.00,4.15, 4.46,4.31, 3.86,3.62, 3.11,3.17, 2.51,2.55, 4.04,4.08, 3.82,3.57, 2.98,2.67, 3.68,3.60] },
        { fixed: ["Kimi K3", "3T"],     scores: [GT,GT, 4.65,4.54, 4.54,4.38, GT,GT, GT,GT, GT,GT, 3.76,3.72, GT,GT, 3.44,3.06, GT,GT, ind(4.17),ind(4.04)] },
        { fixed: ["Nemotron", "30B"],   scores: [3.98,3.93, 4.57,4.54, 4.48,4.31, 4.68,4.60, 3.41,3.55, 3.46,3.58, 2.25,2.16, 4.05,3.86, 3.85,3.84, 3.37,2.98, 3.77,3.69] },
        { highlight: true, fixed: ["Qwen3.5", "122B"],   scores: [4.43,4.45, 4.69,4.66, 4.57,4.44, 4.83,4.75, 4.20,4.24, 4.67,4.49, 3.37,3.00, 4.70,4.66, 4.09,3.54, 4.19,3.91, 4.35,4.20] },
        { fixed: ["Cosmos 3", "65B"],   scores: [4.31,4.25, 4.63,4.61, 4.52,4.29, 4.78,4.65, 4.09,4.00, 4.17,4.10, GT,GT, 4.57,4.57, 3.62,3.72, 3.82,3.48, ind(4.32),ind(4.22)] },
      ] },
      { name: "Small VLMs (zero-shot)", rows: [
        { fixed: ["Qwen-Drive", "4B"],  scores: [4.25,4.24, 4.59,4.56, 4.48,4.42, 4.70,4.60, 4.03,3.87, 3.81,3.73, 4.08,3.89, 4.54,4.55, 3.70,3.43, 2.66,2.54, 4.12,4.02] },
        { fixed: ["Ministral 3", "3B"], scores: [3.43,3.36, 4.06,3.95, 2.88,2.74, 3.91,3.67, 2.92,2.88, 3.12,3.08, 2.73,2.57, 4.08,4.09, 3.78,3.63, 1.79,1.63, 3.28,3.17] },
        { fixed: ["LFM3-VL", "2B"],     scores: [4.18,4.14, 4.06,3.99, 4.32,4.26, 4.64,4.63, 3.94,3.85, 3.47,3.47, 3.41,3.23, 3.79,3.62, 2.45,2.52, 2.16,2.06, 3.67,3.58] },
        { fixed: ["Gemma 4", "E2B"],    scores: [3.30,3.19, 4.26,4.19, 3.05,2.95, 3.97,3.79, 2.89,2.87, 2.89,2.72, 2.14,1.99, 4.35,4.27, 2.49,2.29, 2.04,1.87, 3.19,3.08] },
        { fixed: ["Qwen3.5", "2B"],     scores: [4.03,3.85, 4.49,4.53, 4.28,4.19, 4.62,4.48, 3.58,3.51, 3.82,3.76, 3.57,3.30, 4.40,4.40, 3.92,3.85, 2.38,2.25, 3.92,3.82] },
        { fixed: ["Cosmos-R2", "2B"],   scores: [4.18,4.14, 4.42,4.43, 4.39,4.25, 4.48,4.49, 3.59,3.64, 3.69,3.55, 3.71,3.46, 3.89,4.07, 2.71,2.51, 2.23,2.14, 3.77,3.72] },
        { highlight: true, fixed: ["InternVL3", "2B"],   scores: [4.14,4.13, 4.54,4.52, 4.39,4.27, 4.38,4.30, 3.26,3.24, 3.24,3.17, 3.01,3.00, 4.16,4.23, 3.83,3.81, 2.32,2.14, 3.73,3.69] },
      ] },
      { name: "Small VLMs finetuned on MEIGA (ours)", ours: true, rows: [
        { fixed: ["Qwen-Drive + Ours", "4B"],  scores: [4.46,4.45, 4.70,4.67, 4.52,4.41, 4.78,4.75, 4.42,4.33, 4.46,4.45, 4.20,4.14, 4.75,4.72, 4.43,4.47, 3.20,2.92, 4.39,4.33] },
        { fixed: ["Ministral 3 + Ours", "3B"], scores: [4.30,4.28, 4.55,4.57, 4.35,4.24, 4.64,4.62, 4.25,4.09, 4.36,4.21, 4.14,4.05, 4.71,4.65, 4.39,4.34, 2.71,2.60, 4.24,4.17] },
        { fixed: ["LFM3-VL + Ours", "2B"],     scores: [4.40,4.38, 4.59,4.59, 4.44,4.36, 4.76,4.66, 4.27,4.15, 4.43,4.37, 4.11,3.99, 4.66,4.67, 4.40,4.38, 2.84,2.68, 4.29,4.22] },
        { fixed: ["Gemma 4 + Ours", "E2B"],    scores: [4.24,4.30, 4.64,4.65, 4.48,4.31, 4.72,4.68, 4.08,4.07, 4.36,4.30, 4.17,4.01, 4.66,4.61, 4.37,4.33, 3.20,3.00, 4.30,4.23] },
        { fixed: ["Qwen3.5 + Ours", "2B"],     scores: [4.44,4.42, 4.66,4.70, 4.55,4.42, 4.79,4.76, 4.35,4.34, 4.49,4.42, 4.16,4.03, 4.73,4.67, 4.36,4.32, 3.10,2.91, 4.36,4.30] },
        { fixed: ["Cosmos-R2 + Ours", "2B"],   scores: [4.38,4.40, 4.66,4.69, 4.54,4.43, 4.77,4.68, 4.37,4.27, 4.47,4.36, 4.17,4.01, 4.79,4.75, 4.46,4.37, 3.13,2.95, 4.37,4.29] },
        { highlight: true, fixed: ["InternVL3 + Ours", "2B"],   scores: [4.37,4.35, 4.61,4.63, 4.48,4.37, 4.79,4.71, 4.27,4.18, 4.36,4.32, 4.13,4.01, 4.72,4.67, 4.41,4.41, 3.22,2.98, 4.34,4.26] },
      ] },
    ],
  },

  // ---- Per-task gap to large VLMs (degraded clips, values from Table 3) ----
  // Each task is compared with a large VLM that does not annotate it.
  gapChart: {
    tasks:  ["Temporal gr.", "Hazards", "Attribute", "Existence", "Event order", "Motion dir.", "Traffic signs", "Ego action", "Spatial", "Counting"],
    refModel: ["Kimi K3", "Kimi K3", "Kimi K3", "Kimi K3", "Cosmos 3", "Cosmos 3", "Cosmos 3", "Cosmos 3", "Cosmos 3", "Cosmos 3"],
    series: [
      { label: "Best large VLM (Kimi K3 / Cosmos 3)", color: "#08262c", data: [3.72, 3.06, 4.38, 4.54, 4.10, 4.00, 3.48, 4.57, 4.65, 4.25] },
      { label: "InternVL3-2B zero-shot",              color: "#b9c9cd", data: [3.00, 3.81, 4.27, 4.52, 3.17, 3.24, 2.14, 4.23, 4.30, 4.13] },
      { label: "InternVL3-2B + Ours",                 color: "#1aa89c", data: [4.01, 4.41, 4.37, 4.63, 4.32, 4.18, 2.98, 4.67, 4.71, 4.35] },
    ],
  },

  // ---- Qualitative examples (real degraded test clips) ----
  // Each example lists its questions; every model answers them all. Set `hidden: true` to skip one.
  // ex1 / ex4 come from Fig. 4 and Fig. 9 of the paper. The night options use the judge-scored test predictions
  // (small_30f/internvl3-2b, small_30f/internvl3-2b-ft, work_dirs/zeroshot_kimik3; correct = judge ≥ 4),
  // restricted to the tasks Kimi K3 does not label; long answers are shortened.
  examples: [
    {
      media: "static/videos/examples/ex1.mp4",
      degradation: "Real · Over-exposure (EV +1.6) · hard",
      qa: [
        { q: "Is the white van ahead approaching or moving away from the recording vehicle?", gt: "Moving away from the recording vehicle." },
        { q: "What does the rectangular sign on the right indicate?", gt: "A service road / service area exit to the right." },
        { q: "Is there any potential hazard in this scene?", gt: "No." },
      ],
      predictions: [
        { model: "InternVL3-2B (zero-shot)", answers: [["Approaching.", false], ["A speed limit of 50 km/h.", false], ["Yes.", false]] },
        { model: "Kimi K3 (large VLM)",      answers: [["Moving away.", true], ["An upcoming right-side exit.", true], ["Yes, low-sun glare.", false]] },
        { model: "InternVL3-2B + Ours",      answers: [["Moving away.", true], ["An exit in 1000 m to a service area.", true], ["No.", true]] },
      ],
    },
    {
      media: "static/videos/examples/ex4.mp4",
      degradation: "Real · Under-exposure (EV −1.3) · hard",
      qa: [
        { q: "Does any trash bin appear in the scene?", gt: "Yes." },
        { q: "What happens first: the vehicle passing the silver car on the left or the vehicle crossing the zebra crossing?", gt: "The vehicle crosses the zebra crossing first." },
        { q: "Is there any potential hazard in this scene?", gt: "No." },
      ],
      predictions: [
        { model: "InternVL3-2B (zero-shot)", answers: [["Yes, on the left.", true], ["Passing the silver car.", false], ["Yes, a pedestrian crossing.", false]] },
        { model: "Kimi K3 (large VLM)",      answers: [["Yes.", true], ["Crossing the zebra crossing.", true], ["Yes, a narrow street.", false]] },
        { model: "InternVL3-2B + Ours",      answers: [["Yes.", true], ["Crossing the zebra crossing.", true], ["No.", true]] },
      ],
    },
    {
      media: "static/videos/examples/night3.mp4",        // 20260618_052434_3
      degradation: "Real · Night · Over-exposure (EV +2.0) · hard",
      qa: [
        { q: "When do the triangular warning signs become visible on the right?", gt: "Around 4.10 s." },
        { q: "Is there any potential hazard in this scene?", gt: "No." },
        { q: "Does any green light appear in the distance ahead?", gt: "Yes." },
      ],
      predictions: [
        { model: "InternVL3-2B (zero-shot)", answers: [["At 2.10 s.", false], ["No.", true], ["Yes.", true]] },
        { model: "Kimi K3 (large VLM)",      answers: [["≈ 3.37 – 4.10 s.", true], ["Yes: poor visibility, streetlamp glare and warning signs ahead.", false], ["Yes, faint, far ahead.", true]] },
        { model: "InternVL3-2B + Ours",      answers: [["Around 4.00 s.", true], ["No.", true], ["Yes.", true]] },
      ],
    },
  ],
};

