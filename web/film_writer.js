import { app } from "../../scripts/app.js";
app.registerExtension({
  name: "Porosh.TextWriterPreview",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "PoroshSaveText") return;
    const old = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function(message) {
      old?.apply(this, arguments);
      const text = (message?.text ?? []).join("\n");
      const path = (message?.saved_path ?? []).join("\n");
      let widget = this.widgets?.find(w => w.name === "saved_preview");
      if (!widget) {
        const area = document.createElement("textarea");
        area.readOnly = true;
        area.style.cssText = "width:100%;height:100%;min-height:180px;resize:none;color:var(--input-text);background:var(--comfy-input-bg);";
        widget = this.addDOMWidget("saved_preview", "porosh_text_preview", area, {serialize:false});
        widget.serializeValue = () => undefined;
      }
      widget.element.value = path + "\n\n" + text;
      this.setDirtyCanvas(true, true);
    };
  }
});
