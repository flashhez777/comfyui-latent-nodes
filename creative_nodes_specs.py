from __future__ import annotations

import copy

if __package__:
    from .creative_nodes_common import SCHEMAS, _latent_tensor, _image_nchw
    from .creative_nodes_image import _exec_image, _exec_generator
    from .creative_nodes_mask import _exec_mask
    from .creative_nodes_latent import _exec_latent, _exec_conditioning
    from .creative_nodes_misc import _exec_batch, _exec_text, _exec_math
else:  # pragma: no cover
    from creative_nodes_common import SCHEMAS, _latent_tensor, _image_nchw
    from creative_nodes_image import _exec_image, _exec_generator
    from creative_nodes_mask import _exec_mask
    from creative_nodes_latent import _exec_latent, _exec_conditioning
    from creative_nodes_misc import _exec_batch, _exec_text, _exec_math


def _dispatch(operation: str, schema: str, **kwargs):
    if operation in {"from_luma", "from_channel"}:
        return _exec_mask(operation, **kwargs)
    if schema.startswith("IMAGE"):
        if schema.startswith("IMAGE_GENERATOR"):
            return _exec_generator(operation, **kwargs)
        if operation.startswith("batch_"):
            return _exec_batch(operation[6:], **kwargs)
        return _exec_image(operation, **kwargs)
    if schema.startswith("MASK"):
        return _exec_mask(operation, **kwargs)
    if schema.startswith("LATENT"):
        return _exec_latent(operation, **kwargs)
    if schema.startswith("CONDITIONING"):
        return _exec_conditioning(operation, **kwargs)
    if schema.startswith("TEXT"):
        return _exec_text(operation, **kwargs)
    if schema.startswith("MATH"):
        return _exec_math(operation, **kwargs)
    raise KeyError(f"Unknown node schema: {schema}")


# Each row is: (node id, display title, category, schema, operation).
NODE_SPECS: list[tuple[str, str, str, str, str]] = []


def _add(category: str, schema: str, rows: list[tuple[str, str, str]]) -> None:
    for node_id, title, operation in rows:
        NODE_SPECS.append((node_id, title, category, schema, operation))


_add("Flash/Creative/Image/Color", "IMAGE_VALUE", [
    ("FlashImageExposure", "Flash Image Exposure", "exposure"),
    ("FlashImageBrightness", "Flash Image Brightness", "brightness"),
    ("FlashImageContrast", "Flash Image Contrast", "contrast"),
    ("FlashImageSaturation", "Flash Image Saturation", "saturation"),
    ("FlashImageTemperature", "Flash Image Temperature", "temperature"),
    ("FlashImageTint", "Flash Image Tint", "tint"),
    ("FlashImageHueShift", "Flash Image Hue Shift", "hue_shift"),
    ("FlashImageWhiteBalance", "Flash Image White Balance", "white_balance"),
])
_add("Flash/Creative/Image/Color", "IMAGE_GAMMA", [
    ("FlashImageGamma", "Flash Image Gamma", "gamma"),
])
_add("Flash/Creative/Image/Color", "IMAGE", [
    ("FlashImageNormalize", "Flash Image Normalize", "normalize"),
    ("FlashImageInvert", "Flash Image Invert", "invert"),
    ("FlashImageGrayscale", "Flash Image Grayscale", "grayscale"),
    ("FlashImageSepia", "Flash Image Sepia", "sepia"),
    ("FlashImageClamp", "Flash Image Clamp", "clamp"),
])
_add("Flash/Creative/Image/Color", "IMAGE_LEVEL", [
    ("FlashImageSolarize", "Flash Image Solarize", "solarize"),
])
_add("Flash/Creative/Image/Color", "IMAGE_LEVEL_MASK", [
    ("FlashImageThreshold", "Flash Image Threshold Mask", "threshold"),
])
_add("Flash/Creative/Image/Color", "IMAGE_LEVELS", [
    ("FlashImagePosterize", "Flash Image Posterize", "posterize"),
    ("FlashImageQuantize", "Flash Image Color Quantize", "quantize"),
])
_add("Flash/Creative/Image/Effects", "IMAGE_AMOUNT", [
    ("FlashImageBlur", "Flash Image Box Blur", "blur"),
    ("FlashImageGaussianBlur", "Flash Image Gaussian Blur", "gaussian_blur"),
    ("FlashImageSharpen", "Flash Image Sharpen", "sharpen"),
    ("FlashImageUnsharpMask", "Flash Image Unsharp Mask", "unsharp"),
    ("FlashImageEmboss", "Flash Image Emboss", "emboss"),
    ("FlashImageVignette", "Flash Image Vignette", "vignette"),
    ("FlashImageBorder", "Flash Image Edge Border", "border"),
])
_add("Flash/Creative/Image/Effects", "IMAGE", [
    ("FlashImageEdgeDetect", "Flash Image Edge Detect", "edge_detect"),
    ("FlashImageFlipHorizontal", "Flash Image Flip Horizontal", "flip_horizontal"),
    ("FlashImageFlipVertical", "Flash Image Flip Vertical", "flip_vertical"),
])
_add("Flash/Creative/Image/Effects", "IMAGE_SEED", [
    ("FlashImageFilmGrain", "Flash Image Film Grain", "film_grain"),
    ("FlashImageSaltPepper", "Flash Image Salt & Pepper", "salt_pepper"),
])
_add("Flash/Creative/Image/Effects", "IMAGE_PIXELATE", [
    ("FlashImagePixelate", "Flash Image Pixelate", "pixelate"),
])
_add("Flash/Creative/Image/Geometry", "IMAGE_ROTATE", [
    ("FlashImageRotate90", "Flash Image Rotate 90°", "rotate90"),
])
_add("Flash/Creative/Image/Geometry", "IMAGE_RESIZE", [
    ("FlashImageResize", "Flash Image Resize", "resize"),
    ("FlashImageCenterCrop", "Flash Image Center Crop", "crop_center"),
])
_add("Flash/Creative/Image/Channels", "IMAGE_CHANNEL", [
    ("FlashImageExtractChannel", "Flash Image Extract RGB Channel", "channel"),
])
_add("Flash/Creative/Image/Channels", "IMAGE_SPLIT", [
    ("FlashImageRGBSplit", "Flash Image RGB Split", "rgb_split"),
])
_add("Flash/Creative/Image/Channels", "IMAGE_MERGE", [
    ("FlashImageRGBMerge", "Flash Image RGB Merge", "rgb_merge"),
])
_add("Flash/Creative/Image/Channels", "IMAGE_TO_MASK", [
    ("FlashImageLuminanceMask", "Flash Image Luminance to Mask", "luminance_mask"),
])
_add("Flash/Creative/Image/Blend", "IMAGE_PAIR", [
    ("FlashImageBlend", "Flash Image Blend", "blend"),
    ("FlashImageScreenBlend", "Flash Image Screen Blend", "screen"),
    ("FlashImageMultiplyBlend", "Flash Image Multiply Blend", "multiply"),
    ("FlashImageAddBlend", "Flash Image Add Blend", "add"),
    ("FlashImageMaximumBlend", "Flash Image Maximum Blend", "maximum"),
    ("FlashImageMinimumBlend", "Flash Image Minimum Blend", "minimum"),
    ("FlashImageDifference", "Flash Image Difference", "difference"),
])
_add("Flash/Creative/Image/Blend", "IMAGE_MASK_BLEND", [
    ("FlashImageMaskedBlend", "Flash Image Masked Blend", "mask_blend"),
])
_add("Flash/Creative/Image/Diagnostics", "IMAGE_STATS", [
    ("FlashImageStatistics", "Flash Image Statistics", "stats"),
])

_add("Flash/Creative/Mask/Basic", "MASK", [
    ("FlashMaskInvert", "Flash Mask Invert", "invert"),
    ("FlashMaskNormalize", "Flash Mask Normalize", "normalize"),
])
_add("Flash/Creative/Mask/Basic", "MASK_LEVEL", [
    ("FlashMaskThreshold", "Flash Mask Threshold", "threshold"),
])
_add("Flash/Creative/Mask/Basic", "MASK_AMOUNT", [
    ("FlashMaskFeather", "Flash Mask Feather", "feather"),
    ("FlashMaskBlur", "Flash Mask Box Blur", "blur"),
    ("FlashMaskGaussianBlur", "Flash Mask Gaussian Blur", "gaussian_blur"),
    ("FlashMaskPosterize", "Flash Mask Posterize", "posterize"),
    ("FlashMaskRemap", "Flash Mask Remap Levels", "remap"),
    ("FlashMaskStrength", "Flash Mask Strength", "strength"),
])
_add("Flash/Creative/Mask/Morphology", "MASK_RADIUS", [
    ("FlashMaskGrow", "Flash Mask Grow", "grow"),
    ("FlashMaskShrink", "Flash Mask Shrink", "shrink"),
    ("FlashMaskDilate", "Flash Mask Dilate", "dilate"),
    ("FlashMaskErode", "Flash Mask Erode", "erode"),
    ("FlashMaskMorphOpen", "Flash Mask Morphological Open", "morph_open"),
    ("FlashMaskMorphClose", "Flash Mask Morphological Close", "morph_close"),
])
_add("Flash/Creative/Mask/Blend", "MASK_PAIR", [
    ("FlashMaskAdd", "Flash Mask Add", "add"),
    ("FlashMaskSubtract", "Flash Mask Subtract", "subtract"),
    ("FlashMaskMultiply", "Flash Mask Multiply", "multiply"),
    ("FlashMaskMaximum", "Flash Mask Maximum", "maximum"),
    ("FlashMaskMinimum", "Flash Mask Minimum", "minimum"),
    ("FlashMaskDifference", "Flash Mask Difference", "difference"),
    ("FlashMaskUnion", "Flash Mask Union", "union"),
    ("FlashMaskIntersection", "Flash Mask Intersection", "intersection"),
    ("FlashMaskXor", "Flash Mask XOR", "xor"),
    ("FlashMaskBlend", "Flash Mask Blend", "blend"),
])
_add("Flash/Creative/Mask/Geometry", "MASK_RESIZE", [
    ("FlashMaskResize", "Flash Mask Resize", "resize"),
])
_add("Flash/Creative/Mask/Generators", "MASK_GENERATOR", [
    ("FlashMaskGradientHorizontal", "Flash Mask Horizontal Gradient", "gradient_horizontal"),
    ("FlashMaskGradientVertical", "Flash Mask Vertical Gradient", "gradient_vertical"),
    ("FlashMaskRadial", "Flash Mask Radial Gradient", "radial"),
    ("FlashMaskCheckerboard", "Flash Mask Checkerboard", "checkerboard"),
    ("FlashMaskStripes", "Flash Mask Stripes", "stripes"),
    ("FlashMaskCircle", "Flash Mask Circle", "circle"),
    ("FlashMaskBorder", "Flash Mask Border", "border"),
    ("FlashMaskVignette", "Flash Mask Vignette", "vignette"),
])
_add("Flash/Creative/Mask/Conversion", "IMAGE_TO_MASK", [
    ("FlashMaskFromLuminance", "Flash Mask From Image Luminance", "from_luma"),
])
_add("Flash/Creative/Mask/Conversion", "IMAGE_CHANNEL", [
    ("FlashMaskFromRGBChannel", "Flash Mask From RGB Channel", "from_channel"),
])

_add("Flash/Creative/Latent/Basic", "LATENT_VALUE", [
    ("FlashLatentOffset", "Flash Latent Offset", "offset"),
    ("FlashLatentScaleAdvanced", "Flash Latent Amplitude", "scale"),
])
_add("Flash/Creative/Latent/Basic", "LATENT", [
    ("FlashLatentInvert", "Flash Latent Invert", "invert"),
    ("FlashLatentAbsolute", "Flash Latent Absolute", "absolute"),
    ("FlashLatentSquare", "Flash Latent Square", "square"),
    ("FlashLatentSqrt", "Flash Latent Square Root", "sqrt"),
    ("FlashLatentNormalizeRMS", "Flash Latent Normalize RMS", "normalize_rms"),
    ("FlashLatentNormalizeRange", "Flash Latent Normalize Range", "normalize_range"),
])
_add("Flash/Creative/Latent/Basic", "LATENT_RANGE", [
    ("FlashLatentClamp", "Flash Latent Clamp", "clamp"),
])
_add("Flash/Creative/Latent/Blend", "LATENT_PAIR", [
    ("FlashLatentAdd", "Flash Latent Add", "add"),
    ("FlashLatentSubtract", "Flash Latent Subtract", "subtract"),
    ("FlashLatentMultiply", "Flash Latent Multiply", "multiply"),
    ("FlashLatentAverage", "Flash Latent Average", "average"),
    ("FlashLatentDifference", "Flash Latent Difference", "difference"),
    ("FlashLatentMaximum", "Flash Latent Maximum", "maximum"),
    ("FlashLatentMinimum", "Flash Latent Minimum", "minimum"),
    ("FlashLatentScreen", "Flash Latent Screen Blend", "screen"),
    ("FlashLatentOverlay", "Flash Latent Overlay Blend", "overlay"),
])
_add("Flash/Creative/Latent/Noise", "LATENT_NOISE", [
    ("FlashLatentGaussianNoise", "Flash Latent Gaussian Noise", "gaussian_noise"),
    ("FlashLatentUniformNoise", "Flash Latent Uniform Noise", "uniform_noise"),
    ("FlashLatentSpeckleNoise", "Flash Latent Speckle Noise", "speckle_noise"),
    ("FlashLatentSaltPepperNoise", "Flash Latent Salt & Pepper Noise", "salt_pepper_noise"),
    ("FlashLatentDropout", "Flash Latent Dropout", "dropout"),
])
_add("Flash/Creative/Latent/Channels", "LATENT_CHANNEL", [
    ("FlashLatentChannelScale", "Flash Latent Channel Scale", "channel_scale"),
    ("FlashLatentChannelOffset", "Flash Latent Channel Offset", "channel_offset"),
])
_add("Flash/Creative/Latent/Geometry", "LATENT", [
    ("FlashLatentFlipHorizontal", "Flash Latent Flip Horizontal", "flip_horizontal"),
    ("FlashLatentFlipVertical", "Flash Latent Flip Vertical", "flip_vertical"),
])
_add("Flash/Creative/Latent/Geometry", "LATENT_ROTATE", [
    ("FlashLatentRotate90", "Flash Latent Rotate 90°", "rotate90"),
])
_add("Flash/Creative/Latent/Diagnostics", "LATENT_STATS", [
    ("FlashLatentDiagnostics", "Flash Latent Diagnostics", "stats"),
])

_add("Flash/Creative/Conditioning", "CONDITIONING_VALUE", [
    ("FlashConditioningStrength", "Flash Conditioning Strength", "strength"),
])
_add("Flash/Creative/Conditioning", "CONDITIONING", [
    ("FlashConditioningZero", "Flash Conditioning Zero", "zero"),
    ("FlashConditioningNormalize", "Flash Conditioning Normalize", "normalize"),
    ("FlashConditioningDuplicate", "Flash Conditioning Duplicate", "duplicate"),
    ("FlashConditioningClearMetadata", "Flash Conditioning Clear Metadata", "clear_metadata"),
    ("FlashConditioningFirst", "Flash Conditioning First Entry", "first"),
    ("FlashConditioningLast", "Flash Conditioning Last Entry", "last"),
])
_add("Flash/Creative/Conditioning", "CONDITIONING_PAIR", [
    ("FlashConditioningCombine", "Flash Conditioning Combine", "combine"),
    ("FlashConditioningConcatenate", "Flash Conditioning Concatenate", "concatenate"),
    ("FlashConditioningAdd", "Flash Conditioning Add Lists", "add"),
])
_add("Flash/Creative/Conditioning", "CONDITIONING_MASK", [
    ("FlashConditioningSetMask", "Flash Conditioning Set Mask", "set_mask"),
])
_add("Flash/Creative/Conditioning", "CONDITIONING_INFO", [
    ("FlashConditioningInfo", "Flash Conditioning Info", "info"),
])

_add("Flash/Creative/Batch", "IMAGE", [
    ("FlashImageBatchReverse", "Flash Image Batch Reverse", "batch_reverse"),
    ("FlashImageBatchFirst", "Flash Image Batch First", "batch_first"),
    ("FlashImageBatchLast", "Flash Image Batch Last", "batch_last"),
    ("FlashImageBatchNormalizeFrames", "Flash Image Batch Normalize Frames", "batch_normalize_frames"),
])
_add("Flash/Creative/Batch", "IMAGE_SEED_ONLY", [
    ("FlashImageBatchShuffle", "Flash Image Batch Shuffle", "batch_shuffle"),
])
_add("Flash/Creative/Batch", "IMAGE_INDEX", [
    ("FlashImageBatchSelect", "Flash Image Batch Select", "batch_select"),
    ("FlashImageBatchStride", "Flash Image Batch Stride", "batch_stride"),
])
_add("Flash/Creative/Batch", "IMAGE_REPEAT", [
    ("FlashImageBatchRepeat", "Flash Image Batch Repeat", "batch_repeat"),
])
_add("Flash/Creative/Batch", "IMAGE_PAIR", [
    ("FlashImageBatchConcat", "Flash Image Batch Concatenate", "batch_concat"),
    ("FlashImageBatchInterleave", "Flash Image Batch Interleave", "batch_interleave"),
    ("FlashImageBatchDifference", "Flash Image Batch Difference", "batch_difference"),
    ("FlashImageBatchCrossfade", "Flash Image Batch Crossfade", "batch_crossfade"),
])
_add("Flash/Creative/Batch", "IMAGE_BATCH_SPLIT", [
    ("FlashImageBatchSplit", "Flash Image Batch Split", "batch_split"),
])
_add("Flash/Creative/Batch", "IMAGE_BATCH_STATS", [
    ("FlashImageBatchStatistics", "Flash Image Batch Statistics", "batch_stats"),
])
_add("Flash/Creative/Batch", "IMAGE", [
    ("FlashImageBatchEven", "Flash Image Batch Even Frames", "batch_even"),
    ("FlashImageBatchOdd", "Flash Image Batch Odd Frames", "batch_odd"),
])

_add("Flash/Creative/Text", "TEXT_PAIR", [
    ("FlashTextAppend", "Flash Text Append", "append"),
    ("FlashTextPrepend", "Flash Text Prepend", "prepend"),
    ("FlashTextJoin", "Flash Text Join", "join"),
])
_add("Flash/Creative/Text", "TEXT_REPLACE", [
    ("FlashTextReplace", "Flash Text Replace", "replace"),
])
_add("Flash/Creative/Text", "TEXT", [
    ("FlashTextLowercase", "Flash Text Lowercase", "lower"),
    ("FlashTextUppercase", "Flash Text Uppercase", "upper"),
    ("FlashTextTrim", "Flash Text Trim", "trim"),
    ("FlashTextReverse", "Flash Text Reverse", "reverse"),
    ("FlashTextRemoveEmptyLines", "Flash Text Remove Empty Lines", "remove_empty_lines"),
    ("FlashTextUniqueLines", "Flash Text Unique Lines", "unique_lines"),
    ("FlashTextDedupeWords", "Flash Text Deduplicate Words", "dedupe_words"),
    ("FlashTextSortWords", "Flash Text Sort Words", "sort_words"),
    ("FlashTextSlug", "Flash Text Slug", "slug"),
])
_add("Flash/Creative/Text", "TEXT_COUNT", [
    ("FlashTextWordCount", "Flash Text Word Count", "word_count"),
    ("FlashTextCharacterCount", "Flash Text Character Count", "char_count"),
    ("FlashTextLineCount", "Flash Text Line Count", "line_count"),
])
_add("Flash/Creative/Text", "TEXT_CONTAINS", [
    ("FlashTextContains", "Flash Text Contains", "contains"),
])
_add("Flash/Creative/Text", "TEXT_TOKEN", [
    ("FlashTextPrefix", "Flash Text Prefix", "prefix"),
    ("FlashTextSuffix", "Flash Text Suffix", "suffix"),
])
_add("Flash/Creative/Text", "TEXT_WRAP", [
    ("FlashTextWrap", "Flash Text Wrap", "wrap"),
])
_add("Flash/Creative/Text", "TEXT_TEMPLATE", [
    ("FlashTextTemplate", "Flash Text Template", "template"),
])

_add("Flash/Creative/Math", "MATH_TWO", [
    ("FlashMathAdd", "Flash Math Add", "add"),
    ("FlashMathSubtract", "Flash Math Subtract", "subtract"),
    ("FlashMathMultiply", "Flash Math Multiply", "multiply"),
    ("FlashMathDivide", "Flash Math Divide", "divide"),
    ("FlashMathPower", "Flash Math Power", "power"),
    ("FlashMathModulo", "Flash Math Modulo", "modulo"),
    ("FlashMathMinimum", "Flash Math Minimum", "minimum"),
    ("FlashMathMaximum", "Flash Math Maximum", "maximum"),
])
_add("Flash/Creative/Math", "MATH_ONE", [
    ("FlashMathAbsolute", "Flash Math Absolute", "absolute"),
    ("FlashMathSquareRoot", "Flash Math Square Root", "sqrt"),
    ("FlashMathSquare", "Flash Math Square", "square"),
    ("FlashMathLog", "Flash Math Natural Log", "log"),
    ("FlashMathLog10", "Flash Math Log10", "log10"),
    ("FlashMathExponential", "Flash Math Exponential", "exp"),
    ("FlashMathSine", "Flash Math Sine", "sin"),
    ("FlashMathCosine", "Flash Math Cosine", "cos"),
    ("FlashMathFloor", "Flash Math Floor", "floor"),
    ("FlashMathCeiling", "Flash Math Ceiling", "ceil"),
    ("FlashMathRound", "Flash Math Round", "round"),
    ("FlashMathFraction", "Flash Math Fraction", "fraction"),
    ("FlashMathSaturate", "Flash Math Saturate", "saturate"),
    ("FlashMathNegate", "Flash Math Negate", "negate"),
])
_add("Flash/Creative/Math", "MATH_RANGE", [
    ("FlashMathClamp", "Flash Math Clamp", "clamp"),
    ("FlashMathSmoothstep", "Flash Math Smoothstep", "smoothstep"),
])
_add("Flash/Creative/Math", "MATH_MAP", [
    ("FlashMathMapRange", "Flash Math Map Range", "map_range"),
])
_add("Flash/Creative/Math", "MATH_BOOL", [
    ("FlashMathGreaterThan", "Flash Math Greater Than", "compare_gt"),
    ("FlashMathLessThan", "Flash Math Less Than", "compare_lt"),
    ("FlashMathEqual", "Flash Math Equal", "compare_eq"),
])

_add("Flash/Creative/Generators", "IMAGE_GENERATOR", [
    ("FlashGeneratorCheckerboard", "Flash Generator Checkerboard", "checkerboard"),
    ("FlashGeneratorGradientHorizontal", "Flash Generator Horizontal Gradient", "gradient_horizontal"),
    ("FlashGeneratorGradientVertical", "Flash Generator Vertical Gradient", "gradient_vertical"),
    ("FlashGeneratorGradientRadial", "Flash Generator Radial Gradient", "gradient_radial"),
    ("FlashGeneratorStripes", "Flash Generator Stripes", "stripes"),
    ("FlashGeneratorGrid", "Flash Generator Grid", "grid"),
    ("FlashGeneratorDots", "Flash Generator Dots", "dots"),
    ("FlashGeneratorSolid", "Flash Generator Neutral Solid", "solid"),
])
_add("Flash/Creative/Generators", "IMAGE_GENERATOR_SEED", [
    ("FlashGeneratorNoise", "Flash Generator Noise Image", "noise"),
    ("FlashGeneratorClouds", "Flash Generator Cloud Noise", "clouds"),
    ("FlashGeneratorVoronoi", "Flash Generator Voronoi Cells", "voronoi"),
])


def _make_node(spec: tuple[str, str, str, str, str]):
    node_id, title, category, schema, operation = spec
    input_types, return_types, return_names = SCHEMAS[schema]

    def input_types_method(cls):
        return {"required": copy.deepcopy(input_types)}

    def execute(self, **kwargs):
        if operation == "stats" and schema == "LATENT_STATS":
            x = _latent_tensor(kwargs["samples"])
            return (float(x.min().item()), float(x.max().item()), float(x.mean().item()), float(x.std(unbiased=False).item()), float(x.square().mean().sqrt().item()))
        if operation == "stats" and schema == "IMAGE_STATS":
            x, _ = _image_nchw(kwargs["image"])
            values = (float(x.mean().item()), float(x.min().item()), float(x.max().item()), float(x.std(unbiased=False).item()))
            return (*values, f"IMAGE: shape={tuple(kwargs['image'].shape)}, mean={values[0]:.5f}, range=[{values[1]:.5f}, {values[2]:.5f}], std={values[3]:.5f}")
        return _dispatch(operation, schema, **kwargs)

    return type(node_id, (), {
        "__module__": __name__,
        "__doc__": f"{title}. A model-agnostic ComfyUI utility node.",
        "INPUT_TYPES": classmethod(input_types_method),
        "RETURN_TYPES": return_types,
        "RETURN_NAMES": return_names,
        "FUNCTION": "execute",
        "CATEGORY": category,
        "DESCRIPTION": f"{title}. Part of the Flash Creative Nodes collection.",
        "execute": execute,
    })


NODE_CLASS_MAPPINGS = {spec[0]: _make_node(spec) for spec in NODE_SPECS}
NODE_DISPLAY_NAME_MAPPINGS = {spec[0]: spec[1] for spec in NODE_SPECS}

if len(NODE_CLASS_MAPPINGS) != 200 or len(NODE_DISPLAY_NAME_MAPPINGS) != 200:
    raise RuntimeError(f"Flash Creative Nodes must register exactly 200 unique nodes; got {len(NODE_CLASS_MAPPINGS)}.")
