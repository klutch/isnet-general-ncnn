# isnet-general-use, converted for ncnn

IS-Net trained on DIS5K, from <https://github.com/xuebinqin/DIS> (Apache-2.0 — see
`LICENSE`). Weights are the `isnet-general-use.onnx` the rembg project publishes at
<https://github.com/danielgatis/rembg/releases/tag/v0.0.0>, converted:

```python
# 1. Bake the model's 0.5 mean subtraction into the graph, so the wrapper's own
#    1/255 preprocessing serves it unchanged. Input blob is named "input_image".
# 2. Prune every ONNX output but the first (the fused head, "output_image") — the
#    export carries twelve, and pnnx renumbers them by topology, so an unpruned
#    conversion puts a low-resolution head first and IWSegNet refuses the shape.
```

```
python -m onnxsim isnet-general-pruned.onnx isnet-general-1024.onnx --overwrite-input-shape "input_image:1,3,1024,1024"
pnnx isnet-general-1024.onnx inputshape=[1,3,1024,1024]
```

pnnx stores the weights as fp16, ~88 MB. Input blob `in0` (RGB, 1/255, mean baked in,
1024x1024), output blob `out0` (one probability plane).

Chosen over SkyTNT's anime-seg after a measured sweep: anime-seg answers nothing on
multi-sprite sheets, where this one clears every sprite on a 36-sprite sheet.

Nothing in this folder is committed — the addon downloads it, exactly as it does DeepBump.
