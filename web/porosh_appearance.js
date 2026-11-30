import { app } from "../../scripts/app.js";
const families = {
    prepare: ["#30485d", "#202d39"],
    resource: ["#655135", "#383024"],
    region: ["#2c5060", "#203640"],
    enhance: ["#28594f", "#203c36"],
    review: ["#514365", "#30283d"],
    specialist: ["#46505a", "#30373e"],
};
const groups = {
    prepare: ["KSPromptUnderstanding","KSPromptPrepare","KSReferenceFolder"],
    resource: ["KSResolutionPlan"],
    region: ["KSRegionCrop","KSSelectiveStitch","KSVideoCharacterCrop","KSVideoCharacterStitch"],
    enhance: ["KSDeterministicEnhance","KSAdaptiveRegion","KSTemporalRepairBlend"],
    review: ["KSMotionInspector","KSReviewedRepairGate"],
    specialist: ["KSRegionStitch","KSCandidateGate","KSVideoManualRegion","KSPoseCrop","KSCharacterReferenceCompare","KSHandLandmarks"],
};
const themes = new Map(Object.entries(groups).flatMap(([family,ids]) => ids.map(id => [id,families[family]])));
app.registerExtension({
    name: "Porosh.Nodes.Appearance",
    nodeCreated(node) {
        const theme = themes.get(node.comfyClass);
        if (!theme) return;
        if (!node.color) node.color = theme[0];
        if (!node.bgcolor) node.bgcolor = theme[1];
    },
});
