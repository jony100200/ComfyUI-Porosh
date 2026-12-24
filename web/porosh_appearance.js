import { app } from "../../scripts/app.js";

// Generated from node_catalog.json; verify catalog parity before release.
const families = {
  "prepare": [
    "#30485d",
    "#202d39"
  ],
  "library": [
    "#41577c",
    "#28374f"
  ],
  "character": [
    "#754658",
    "#422b35"
  ],
  "repair": [
    "#2c5060",
    "#203640"
  ],
  "motion": [
    "#315b64",
    "#203c43"
  ],
  "grade": [
    "#655135",
    "#383024"
  ],
  "alpha": [
    "#365e4c",
    "#233e32"
  ],
  "upscale": [
    "#28594f",
    "#203c36"
  ],
  "photo": [
    "#614b69",
    "#382c40"
  ],
  "review": [
    "#514365",
    "#30283d"
  ],
  "resource": [
    "#46505a",
    "#30373e"
  ],
  "encoder": [
    "#3c526b",
    "#293749"
  ],
  "compat": [
    "#45464a",
    "#303134"
  ]
};
const groups = [
  {
    "family": "prepare",
    "icon": "file-text",
    "label": "00 Prepare",
    "help": "Write prompts and understand source media.",
    "nodes": [
      [
        "KSPromptPrepare",
        "Prompt Prepare"
      ],
      [
        "KSPromptUnderstanding",
        "Prompt & Understanding"
      ],
      [
        "PoroshLocalLLM",
        "Local LLM Connection"
      ],
      [
        "PoroshWriteText",
        "Write Text / Short Film"
      ],
      [
        "PoroshScenePrompt",
        "Scene Prompt"
      ],
      [
        "PoroshSaveText",
        "Save Text"
      ],
      [
        "PoroshDirectorShot",
        "Director Shot"
      ]
    ]
  },
  {
    "family": "library",
    "icon": "file-text",
    "label": "01 Reference Library",
    "help": "Reuse character, environment, voice and motion references.",
    "nodes": [
      [
        "KSReferenceFolder",
        "Reference Folder"
      ],
      [
        "PoroshReferencePackage",
        "Reference Package"
      ],
      [
        "PoroshReferenceImage",
        "Package Image"
      ],
      [
        "PoroshReferenceVoice",
        "Package Voice"
      ],
      [
        "PoroshReferenceMotion",
        "Package Motion"
      ],
      [
        "PoroshReferencePrompt",
        "Package Prompt"
      ]
    ]
  },
  {
    "family": "character",
    "icon": "eye",
    "label": "02 Character",
    "help": "Inspect and refine identity, anatomy and portrait detail.",
    "nodes": [
      [
        "KSPoseCrop",
        "Pose Region Crop (OpenVINO MoveNet)"
      ],
      [
        "KSHandLandmarks",
        "Hand Landmark Inspection (OpenVINO)"
      ],
      [
        "KSCharacterReferenceCompare",
        "Character Reference Comparison (OpenVINO)"
      ],
      [
        "PoroshPortraitFinish",
        "Portrait Finish (CPU)"
      ],
      [
        "PoroshCharacterSheet",
        "Character Sheet (Rust)"
      ]
    ]
  },
  {
    "family": "repair",
    "icon": "crop",
    "label": "03 Selective Repair",
    "help": "Repair only the part that needs work.",
    "nodes": [
      [
        "KSRegionCrop",
        "Region Crop (OpenVINO / Manual)"
      ],
      [
        "KSSelectiveStitch",
        "Selective Stitch (Lazy Refinement)"
      ],
      [
        "KSAdaptiveRegion",
        "Adaptive Region (Size Fade)"
      ],
      [
        "PoroshRegionQuality",
        "Region Quality Plan"
      ]
    ]
  },
  {
    "family": "motion",
    "icon": "crop",
    "label": "04 Video and Motion",
    "help": "Track moving regions, preserve timing and reduce flicker.",
    "nodes": [
      [
        "KSVideoManualRegion",
        "Video Manual Region"
      ],
      [
        "PoroshTrackRegion",
        "Track Region (CPU)"
      ],
      [
        "KSVideoCharacterCrop",
        "Video Character Crop"
      ],
      [
        "KSVideoCharacterStitch",
        "Video Character Stitch"
      ],
      [
        "KSTemporalRepairBlend",
        "Temporal Repair Blend (CPU)"
      ]
    ]
  },
  {
    "family": "grade",
    "icon": "adjustments",
    "label": "05 Colour and Finishing",
    "help": "Improve images, materials and shot colour without unnecessary generation.",
    "nodes": [
      [
        "KSDeterministicEnhance",
        "Deterministic Enhance (CPU)"
      ],
      [
        "PoroshPhotoAdjust",
        "Photo Adjust (CPU)"
      ],
      [
        "PoroshToneMatch",
        "Tone Match (CPU)"
      ],
      [
        "PoroshPhotoRecipe",
        "Photo Recipe (CPU)"
      ],
      [
        "PoroshAutoPhotoPlan",
        "Adaptive Photo Plan (CPU)"
      ],
      [
        "PoroshNaturalVideoFinish",
        "Natural Video Finish (CPU)"
      ]
    ]
  },
  {
    "family": "alpha",
    "icon": "eye",
    "label": "06 Alpha and Matting",
    "help": "Separate subjects and polish transparent edges.",
    "nodes": [
      [
        "PoroshPhotoCutout",
        "Photo Cutout (CPU)"
      ],
      [
        "PoroshAlphaRefine",
        "Alpha Refine & Inspect"
      ],
      [
        "PoroshAlphaExtract",
        "Alpha Extract (experimental)"
      ],
      [
        "PoroshVideoMatte",
        "Video Matte (PRX)"
      ]
    ]
  },
  {
    "family": "upscale",
    "icon": "sparkles",
    "label": "07 Super Resolution",
    "help": "Choose fast, regional or full enhancement.",
    "nodes": [
      [
        "KSSuperResolutionPlan",
        "Super Resolution Plan"
      ],
      [
        "KSImageSuperResolution",
        "Image Super Resolution"
      ],
      [
        "KSSuperResolutionTiles",
        "Super Resolution Tiles (Experimental)"
      ],
      [
        "KSMultiRegionSRPlan",
        "Multi-Region SR Plan"
      ],
      [
        "KSMultiRegionSRMerge",
        "Multi-Region SR Merge"
      ]
    ]
  },
  {
    "family": "photo",
    "icon": "adjustments",
    "label": "08 Photo Workspace",
    "help": "Send an image to the editor and return it to the graph.",
    "nodes": [
      [
        "PoroshPhotoSend",
        "Send to Photo Studio"
      ],
      [
        "PoroshPhotoReceive",
        "Receive from Photo Studio"
      ]
    ]
  },
  {
    "family": "review",
    "icon": "check",
    "label": "09 Review",
    "help": "Screen candidate repairs and motion before approval.",
    "nodes": [
      [
        "KSCandidateGate",
        "Candidate Quality Gate"
      ],
      [
        "KSReviewedRepairGate",
        "Reviewed Repair Gate (Lazy)"
      ],
      [
        "KSMotionInspector",
        "Motion Inspector (CPU, no model)"
      ],
      [
        "PoroshVideoRepairReview",
        "Video Repair Review"
      ]
    ]
  },
  {
    "family": "resource",
    "icon": "cpu",
    "label": "10 Resources and Batch",
    "help": "Plan buffers and replay approved recipes.",
    "nodes": [
      [
        "KSResolutionPlan",
        "Resolution & Duration"
      ],
      [
        "PoroshPhotoBatch",
        "Photo Batch (CPU)"
      ]
    ]
  },
  {
    "family": "encoder",
    "icon": "cpu",
    "label": "11 Encoders",
    "help": "Optional model-specific conditioning routes.",
    "nodes": [
      [
        "PoroshLoadAlignedEncoder",
        "Load Aligned Encoder"
      ]
    ]
  },
  {
    "family": "remix",
    "icon": "film",
    "label": "12 Video Remix",
    "help": "Select source scenes and optionally accelerate or enhance H3 video.",
    "nodes": [
      [
        "PoroshSceneSplitter",
        "Scene Splitter"
      ],
      [
        "PoroshClipSelect",
        "Select Clip"
      ],
      [
        "PoroshLoadSelectedClip",
        "Load Selected Clip"
      ],
      [
        "PoroshReferenceOptimizer",
        "Reference Optimizer (Experimental)"
      ],
      [
        "PoroshLatentEnhance",
        "Latent Enhance (Experimental)"
      ],
      [
        "PoroshH3EditMask",
        "H3 Edit Mask"
      ],
      [
        "PoroshPlanarReplace",
        "Exact Planar Replacement"
      ]
    ]
  },
  {
    "family": "compat",
    "icon": "tools",
    "label": "90 Compatibility",
    "help": "Keep old saved workflows usable.",
    "nodes": [
      [
        "KSRegionStitch",
        "Region Stitch (CPU)"
      ]
    ]
  },
  {
    "family": "rupokar",
    "icon": "server",
    "label": "Rupokar",
    "help": "Generate through the independent local Rupokar engine.",
    "nodes": [
      [
        "PoroshRupokarVideoGenerate",
        "Rupokar Video + Audio"
      ],
      [
        "PoroshRupokarLastFrame",
        "Rupokar Last Frame"
      ],
      [
        "PoroshRupokarImageGenerate",
        "Rupokar Image Generate"
      ]
    ]
  }
];
const themes = new Map(groups.flatMap(g => g.nodes.map(([id]) => [id, families[g.family]])));
const STYLE_ID = "porosh-appearance-style";
let registered = false;

function element(tag, cls, content) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (content !== undefined) el.textContent = content;
    return el;
}
function icon(name) {
    const el = element("span", "porosh-icon porosh-icon-" + name);
    el.setAttribute("aria-hidden", "true");
    return el;
}
function ensureStyle() {
    if (document.getElementById(STYLE_ID)) return;
    const link = element("link");
    link.id = STYLE_ID;
    link.rel = "stylesheet";
    link.href = new URL("./porosh_appearance.css", import.meta.url).href;
    document.head.append(link);
}
function renderGuide(host) {
    const panel = element("section", "porosh-guide");
    panel.setAttribute("aria-label", "Porosh tools");
    const heading = element("h2", "porosh-heading");
    heading.append(icon("adjustments"), element("span", "", "Porosh · পরশ"));
    panel.append(heading, element("p", "porosh-intro", "Refine more. Compute less."));
    panel.append(element("p", "porosh-hint", "Find these tools in the native ComfyUI node search under Porosh."));
    for (const g of groups) {
        const group = element("details", "porosh-group porosh-family-" + g.family);
        const summary = element("summary", "porosh-summary");
        summary.append(icon(g.icon), element("span", "", g.label), element("span", "porosh-count", String(g.nodes.length)));
        group.append(summary, element("p", "porosh-help", g.help));
        const list = element("ul", "porosh-node-list");
        for (const [,label] of g.nodes) list.append(element("li", "", "Porosh " + label));
        group.append(list);
        panel.append(group);
    }
    const guide = element("a", "porosh-guide-link");
    guide.href = "https://github.com/jony100200/ComfyUI-Porosh/tree/main/node_notes";
    guide.target = "_blank";
    guide.rel = "noopener noreferrer";
    guide.append(icon("external-link"), element("span", "", "Node documentation"));
    panel.append(guide);
    host.replaceChildren(panel);
    return () => panel.remove();
}

app.registerExtension({
    name: "Porosh.Nodes.Appearance",
    setup() {
        if (registered || typeof app.extensionManager?.registerSidebarTab !== "function") return;
        ensureStyle();
        app.extensionManager.registerSidebarTab({
            id: "porosh-tools",
            icon: "porosh-sidebar-icon",
            title: "Porosh",
            tooltip: "Porosh tool guide",
            type: "custom",
            render: renderGuide,
        });
        registered = true;
    },
    nodeCreated(node) {
        const theme = themes.get(node.comfyClass);
        if (!theme) return;
        if (!node.color) node.color = theme[0];
        if (!node.bgcolor) node.bgcolor = theme[1];
    },
});
