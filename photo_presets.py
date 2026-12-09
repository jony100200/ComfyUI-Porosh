"""Versioned Porosh-native adaptations of the legacy finishing recipes. Not pixel-identical."""
import json

PRESETS=json.loads(r'''{
  "portrait_polish_v1": [
    {
      "op": "filter",
      "preset": "blur",
      "amount": 1,
      "radius": 0.25
    },
    {
      "op": "filter",
      "preset": "sharpen",
      "amount": 0.44999999999999996,
      "radius": 1
    },
    {
      "op": "adjust",
      "contrast": 1.08
    },
    {
      "op": "adjust",
      "saturation": 1.05
    },
    {
      "op": "filter",
      "preset": "edge_boost",
      "amount": 0.35,
      "radius": 1
    }
  ],
  "texture_cleanup_v1": [
    {
      "op": "filter",
      "preset": "blur",
      "amount": 1,
      "radius": 0.35
    },
    {
      "op": "adjust",
      "contrast": 1.12
    },
    {
      "op": "filter",
      "preset": "high_pass_soft",
      "amount": 0.28,
      "radius": 1.5
    },
    {
      "op": "filter",
      "preset": "sharpen",
      "amount": 0.30000000000000004,
      "radius": 1
    }
  ],
  "texture_color_variation_v1": [
    {
      "op": "filter",
      "preset": "temperature",
      "amount": 1,
      "shift": 0.02007843137254902
    },
    {
      "op": "filter",
      "preset": "tint",
      "amount": 1,
      "shift": 0.01003921568627451
    },
    {
      "op": "adjust",
      "saturation": 1.03
    },
    {
      "op": "adjust",
      "brightness": 1.01
    },
    {
      "op": "filter",
      "preset": "channel_mixer",
      "amount": 1,
      "matrix": [
        [
          1,
          0.015,
          0
        ],
        [
          0,
          1,
          0.01
        ],
        [
          0.01,
          0,
          1
        ]
      ]
    }
  ],
  "bg_cutout_finish_v1": [
    {
      "op": "adjust",
      "contrast": 1.04
    },
    {
      "op": "adjust",
      "saturation": 1.02
    },
    {
      "op": "filter",
      "preset": "sharpen",
      "amount": 0.1499999999999999,
      "radius": 1
    }
  ],
  "sprite_readability_v1": [
    {
      "op": "adjust",
      "contrast": 1.12
    },
    {
      "op": "adjust",
      "saturation": 1.08
    },
    {
      "op": "filter",
      "preset": "posterize",
      "amount": 1,
      "levels": 24
    },
    {
      "op": "filter",
      "preset": "sharpen",
      "amount": 0.25,
      "radius": 1
    }
  ],
  "pbr_prep_v1": [
    {
      "op": "filter",
      "preset": "grayscale",
      "amount": 1
    },
    {
      "op": "adjust",
      "contrast": 1.1
    },
    {
      "op": "filter",
      "preset": "high_pass_soft",
      "amount": 0.16,
      "radius": 1.25
    }
  ],
  "gmic_kuwahara_paint_v1": [
    {
      "op": "filter",
      "preset": "kuwahara",
      "amount": 1,
      "radius": 5
    },
    {
      "op": "adjust",
      "contrast": 1.15
    },
    {
      "op": "adjust",
      "saturation": 1.12
    },
    {
      "op": "filter",
      "preset": "sharpen",
      "amount": 0.19999999999999996,
      "radius": 1
    },
    {
      "op": "filter",
      "preset": "edge_boost",
      "amount": 0.3,
      "radius": 1
    }
  ],
  "gmic_sharp_abstract_v1": [
    {
      "op": "filter",
      "preset": "bilateral",
      "amount": 1,
      "radius": 7,
      "sigma_color": 0.19607843137254902
    },
    {
      "op": "filter",
      "preset": "high_pass_soft",
      "amount": 0.35,
      "radius": 1.75
    },
    {
      "op": "filter",
      "preset": "edge_boost",
      "amount": 0.4,
      "radius": 1
    },
    {
      "op": "adjust",
      "contrast": 1.12
    }
  ],
  "gmic_vector_painting_v1": [
    {
      "op": "filter",
      "preset": "bilateral",
      "amount": 1,
      "radius": 6,
      "sigma_color": 0.1568627450980392
    },
    {
      "op": "filter",
      "preset": "posterize",
      "amount": 1,
      "levels": 12
    },
    {
      "op": "adjust",
      "saturation": 1.12
    },
    {
      "op": "filter",
      "preset": "edge_boost",
      "amount": 0.3,
      "radius": 1
    },
    {
      "op": "adjust",
      "contrast": 1.08
    }
  ],
  "gmic_smooth_bilateral_v1": [
    {
      "op": "filter",
      "preset": "bilateral",
      "amount": 1,
      "radius": 12,
      "sigma_color": 0.27450980392156865
    },
    {
      "op": "adjust",
      "contrast": 1.15
    },
    {
      "op": "adjust",
      "saturation": 1.05
    }
  ],
  "gmic_anisotropic_paint_v1": [
    {
      "op": "filter",
      "preset": "anisotropic_smooth",
      "amount": 1,
      "iterations": 7,
      "sigma_color": 0.5
    },
    {
      "op": "adjust",
      "contrast": 1.18
    },
    {
      "op": "adjust",
      "saturation": 1.15
    },
    {
      "op": "filter",
      "preset": "sharpen",
      "amount": 0.25,
      "radius": 1
    }
  ],
  "repair_seam_cleanup_v1": [
    {
      "op": "filter",
      "preset": "anisotropic_smooth",
      "amount": 1,
      "iterations": 2,
      "sigma_color": 0.22
    },
    {
      "op": "filter",
      "preset": "high_pass_soft",
      "amount": 0.12,
      "radius": 1.1
    },
    {
      "op": "adjust",
      "contrast": 1.03
    },
    {
      "op": "filter",
      "preset": "sharpen",
      "amount": 0.08000000000000007,
      "radius": 1
    }
  ],
  "repair_patch_cleanup_v1": [
    {
      "op": "filter",
      "preset": "bilateral",
      "amount": 1,
      "radius": 4,
      "sigma_color": 0.07058823529411765
    },
    {
      "op": "filter",
      "preset": "blur",
      "amount": 1,
      "radius": 0.25
    },
    {
      "op": "filter",
      "preset": "high_pass_soft",
      "amount": 0.14,
      "radius": 1
    },
    {
      "op": "adjust",
      "saturation": 1.01
    }
  ],
  "art_sprite_stylize_v1": [
    {
      "op": "filter",
      "preset": "kuwahara",
      "amount": 1,
      "radius": 2
    },
    {
      "op": "filter",
      "preset": "posterize",
      "amount": 1,
      "levels": 16
    },
    {
      "op": "adjust",
      "contrast": 1.08
    },
    {
      "op": "filter",
      "preset": "sharpen",
      "amount": 0.17999999999999994,
      "radius": 1
    }
  ],
  "art_sprite_poster_v1": [
    {
      "op": "filter",
      "preset": "anisotropic_smooth",
      "amount": 1,
      "iterations": 3,
      "sigma_color": 0.28
    },
    {
      "op": "filter",
      "preset": "posterize",
      "amount": 1,
      "levels": 12
    },
    {
      "op": "adjust",
      "saturation": 1.08
    },
    {
      "op": "filter",
      "preset": "edge_boost",
      "amount": 0.16,
      "radius": 1
    }
  ],
  "gmic_dreamy_glow_v1": [
    {
      "op": "filter",
      "preset": "bloom",
      "amount": 0.35,
      "radius": 4,
      "threshold": 0.6
    },
    {
      "op": "adjust",
      "saturation": 1.05
    },
    {
      "op": "adjust",
      "contrast": 1.02
    }
  ],
  "gmic_dramatic_vignette_v1": [
    {
      "op": "adjust",
      "contrast": 1.1
    },
    {
      "op": "filter",
      "preset": "vignette",
      "amount": 0.5
    }
  ],
  "graphite_pro_portrait_v1": [
    {
      "op": "filter",
      "preset": "vibrance",
      "amount": 0.4
    },
    {
      "op": "filter",
      "preset": "levels",
      "amount": 1,
      "black": 0.0196078431372549,
      "white": 0.9803921568627451,
      "gamma": 1
    },
    {
      "op": "adjust",
      "contrast": 1.05
    }
  ]
}''')

def expand(ops,cap):
    out=[]
    for op in ops:
        if op.get("op")=="preset":
            name=op.get("name")
            if not isinstance(name,str) or name not in PRESETS:raise ValueError("Unknown finishing preset")
            out.extend(dict(v) for v in PRESETS[name])
        else:out.append(op)
        if len(out)>cap:raise ValueError("Expanded recipe exceeds operation budget")
    return out
