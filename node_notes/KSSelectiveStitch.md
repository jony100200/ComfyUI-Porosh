# Porosh Selective Stitch (Lazy Refinement)

**Apply an image repair only when needed.**

## How to use
Connect the original crop context and optional lazy refined branch. Start with review only; inspect the decision, then select force repair when approved. Experimental threshold uses size/sharpness heuristics.

## What you get
Use image, blend_mask and decision. Keep context connected to the original crop.

## Requirements and limits
No built-in generative repair. Other output branches can still cause the candidate to execute.

Node ID: `KSSelectiveStitch`. [Algorithm references](../NODE_ACKNOWLEDGMENTS.md).
