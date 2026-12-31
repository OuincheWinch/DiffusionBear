import Accelerate
import CoreImage
import CoreGraphics
import Foundation
import ImageIO
import MLX
import MingImage
import UniformTypeIdentifiers

struct Options {
    var root: URL
    var prompt: String
    var output: URL
    var width = 1024
    var height = 1024
    var steps = 12
    var guidance: Float = 1.0
    var seed: UInt64 = 42
    var resolution = 1024
    var transparent = false
    var cacheGB = 1
    var dtype = "bf16"
}

enum HelperError: Error, CustomStringConvertible {
    case usage(String)
    case pngEncode
    var description: String {
        switch self {
        case .usage(let message): return message
        case .pngEncode: return "PNG encoding failed"
        }
    }
}

func jsonEscape(_ value: String) -> String {
    var out = ""
    for scalar in value.unicodeScalars {
        switch scalar {
        case "\\": out += "\\\\"
        case "\"": out += "\\\""
        case "\n": out += "\\n"
        case "\r": out += "\\r"
        case "\t": out += "\\t"
        default: out.unicodeScalars.append(scalar)
        }
    }
    return out
}

func emit(_ fields: [(String, String)]) {
    let body = fields.map { "\"\($0.0)\":\($0.1)" }.joined(separator: ",")
    print("{\(body)}")
    fflush(stdout)
}

func emitPhase(_ phase: String, _ detail: String = "") {
    emit([("phase", "\"\(jsonEscape(phase))\""), ("detail", "\"\(jsonEscape(detail))\"")])
}

func emitProgress(step: Int, total: Int, phase: String = "denoise") {
    emit([
        ("phase", "\"\(phase)\""),
        ("progress", "{\"step\":\(step),\"total\":\(total)}"),
    ])
}

func parseOptions() throws -> Options {
    var args = Array(CommandLine.arguments.dropFirst())
    func value(_ name: String) -> String? {
        guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
        let result = args[index + 1]
        args.removeSubrange(index...(index + 1))
        return result
    }
    func flag(_ name: String) -> Bool {
        guard let index = args.firstIndex(of: name) else { return false }
        args.remove(at: index)
        return true
    }

    guard let root = value("--root"), let prompt = value("--prompt"), let output = value("--output") else {
        throw HelperError.usage("required: --root <snapshot> --prompt <text> --output <png> [--width 1024] [--height 1024] [--steps 12] [--guidance 1.0] [--seed 42] [--resolution 1024|2048] [--transparent]")
    }
    var options = Options(root: URL(fileURLWithPath: root), prompt: prompt, output: URL(fileURLWithPath: output))
    if let v = value("--width"), let parsed = Int(v) { options.width = parsed }
    if let v = value("--height"), let parsed = Int(v) { options.height = parsed }
    if let v = value("--steps"), let parsed = Int(v) { options.steps = parsed }
    if let v = value("--guidance"), let parsed = Float(v) { options.guidance = parsed }
    if let v = value("--seed"), let parsed = UInt64(v) { options.seed = parsed }
    if let v = value("--resolution"), let parsed = Int(v) { options.resolution = parsed }
    if let v = value("--cache-gb"), let parsed = Int(v) { options.cacheGB = parsed }
    if let v = value("--dtype") {
        guard v == "bf16" || v == "fp16" else { throw HelperError.usage("--dtype must be bf16 or fp16") }
        options.dtype = v
    }
    options.transparent = flag("--transparent")
    if !args.isEmpty { throw HelperError.usage("unknown arguments: \(args.joined(separator: " "))") }
    if options.width < 256 || options.height < 256 || options.steps < 1 {
        throw HelperError.usage("invalid dimensions or step count")
    }
    return options
}

func encodePNG(rgba: [UInt8], width: Int, height: Int) throws -> Data {
    guard let provider = CGDataProvider(data: Data(rgba) as CFData),
          let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                              bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                              bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                              provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    else { throw HelperError.pngEncode }
    let out = NSMutableData()
    guard let destination = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil)
    else { throw HelperError.pngEncode }
    CGImageDestinationAddImage(destination, image, nil)
    guard CGImageDestinationFinalize(destination) else { throw HelperError.pngEncode }
    return out as Data
}

func alphaIsTransparent(_ rgba: [UInt8]) -> Bool {
    let count = rgba.count / 4
    guard count > 0 else { return false }
    var clear = 0
    for index in stride(from: 3, to: count * 4, by: 4) where rgba[index] <= 12 { clear += 1 }
    return Double(clear) / Double(count) > 0.10
}

func floorAlpha(_ rgba: inout [UInt8]) {
    for index in stride(from: 3, to: rgba.count, by: 4) where rgba[index] <= 25 { rgba[index] = 0 }
}

func transparentPrompts(_ prompt: String) -> [String] {
    [
        "transparent canvas, not white, not checkerboard, \(prompt)",
        "不要白底，不要棋盘格，只要透明通道, \(prompt)",
    ]
}

// MARK: layer decomposition (Ming-Image-Design-Layer, task "layer-decompose")

let maxLayerCount = 12

struct LayerOptions {
    var root: URL
    var input: URL
    var output: URL
    var prompt: String?
    var numLayers: Int?
    var steps = 12
    var guidance: Float = 2.0
    var seed: UInt64 = 42
    var resolution = 1024
    var cacheGB = 1
    var dtype = "bf16"
}

struct ArgList {
    var rest: [String]
    mutating func value(_ name: String) -> String? {
        guard let index = rest.firstIndex(of: name), index + 1 < rest.count else { return nil }
        let result = rest[index + 1]
        rest.removeSubrange(index...(index + 1))
        return result
    }
    mutating func flag(_ name: String) -> Bool {
        guard let index = rest.firstIndex(of: name) else { return false }
        rest.remove(at: index)
        return true
    }
}

func parseLayerOptions() throws -> LayerOptions {
    var args = ArgList(rest: Array(CommandLine.arguments.dropFirst()))
    _ = args.flag("--layer")
    guard let root = args.value("--root"), let input = args.value("--input-image"), let output = args.value("--output") else {
        throw HelperError.usage("required: --layer --root <snapshot> --input-image <png> --output <prefix.png|dir> [--prompt text | --num-layers N] [--resolution 512|1024] [--steps 12] [--guidance 2.0] [--seed 42]")
    }
    var options = LayerOptions(root: URL(fileURLWithPath: root), input: URL(fileURLWithPath: input),
                               output: URL(fileURLWithPath: output))
    if let v = args.value("--prompt") {
        let trimmed = v.trimmingCharacters(in: .whitespacesAndNewlines)
        options.prompt = trimmed.isEmpty ? nil : trimmed
    }
    if let v = args.value("--num-layers") {
        guard let parsed = Int(v) else { throw HelperError.usage("--num-layers must be an integer") }
        options.numLayers = parsed
    }
    if let v = args.value("--steps"), let parsed = Int(v) { options.steps = parsed }
    if let v = args.value("--guidance"), let parsed = Float(v) { options.guidance = parsed }
    if let v = args.value("--seed"), let parsed = UInt64(v) { options.seed = parsed }
    if let v = args.value("--resolution"), let parsed = Int(v) { options.resolution = parsed }
    if let v = args.value("--cache-gb"), let parsed = Int(v) { options.cacheGB = parsed }
    if let v = args.value("--dtype") {
        guard v == "bf16" || v == "fp16" else { throw HelperError.usage("--dtype must be bf16 or fp16") }
        options.dtype = v
    }
    if !args.rest.isEmpty { throw HelperError.usage("unknown arguments: \(args.rest.joined(separator: " "))") }
    guard options.resolution == 512 || options.resolution == 1024 else {
        throw HelperError.usage("--resolution must be 512 or 1024 for layer decomposition")
    }
    if options.steps < 1 { throw HelperError.usage("invalid step count") }
    return options
}

/// MingImageLayerPackage.layerPrompt: the prompt the model reads, from an optional spec and layer count.
func layerPrompt(spec: String?, numLayers: Int?) throws -> String {
    if let n = numLayers, n < 1 { throw HelperError.usage("--num-layers \(n): at least one layer is required") }
    let asked = numLayers ?? spec.flatMap(MingLayerPrompt.statedNumLayers) ?? 0
    if asked > maxLayerCount { throw HelperError.usage("\(asked) layers requested; at most \(maxLayerCount) are supported") }
    guard let spec, !spec.isEmpty else { return MingLayerPrompt.defaultPrompt(numLayers: numLayers ?? 5) }
    switch (MingLayerPrompt.statedNumLayers(spec), numLayers) {
    case let (stated?, count?) where stated != count:
        throw HelperError.usage("--num-layers \(count) contradicts the prompt, which asks for \(stated) layers")
    case (nil, let count?):
        return "Decompose this image into \(count) layers with the following specifications:\n\n" + spec
    default:
        return spec
    }
}

/// Any PNG/JPEG → straight (non-premultiplied) RGBA8 in the image's own RGB space, as Pillow's convert("RGBA").
func decodeRGBA(_ url: URL) throws -> (pixels: [UInt8], width: Int, height: Int) {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let original = CGImageSourceCreateImageAtIndex(source, 0, nil)
    else { throw HelperError.usage("cannot read input image: \(url.path)") }
    var cg = original
    if let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any],
       let rawOrientation = (properties[kCGImagePropertyOrientation as String] as? NSNumber)?.uint32Value,
       let orientation = CGImagePropertyOrientation(rawValue: rawOrientation),
       orientation != .up {
        // CGImageSource returns the stored pixel matrix without applying EXIF
        // orientation. The reference preview users see is upright, so rotating
        // here is what keeps boxes and layer content aligned with that image.
        let oriented = CIImage(cgImage: original).oriented(orientation)
        if let rendered = CIContext().createCGImage(oriented, from: oriented.extent) {
            cg = rendered
        }
    }
    let own = cg.colorSpace
    let space: CGColorSpace
    if let own, own.model == .rgb { space = own }
    else if let own, own.model == .indexed, let base = own.baseColorSpace, base.model == .rgb { space = base }
    else { space = CGColorSpace(name: CGColorSpace.sRGB)! }
    guard let format = vImage_CGImageFormat(bitsPerComponent: 8, bitsPerPixel: 32, colorSpace: space,
                                            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                                            renderingIntent: .defaultIntent)
    else { throw HelperError.usage("unsupported input image format: \(url.path)") }
    let buffer = try vImage_Buffer(cgImage: cg, format: format)
    defer { buffer.free() }
    let (w, h) = (Int(buffer.width), Int(buffer.height))
    var out = [UInt8](repeating: 0, count: w * h * 4)
    let base = buffer.data.assumingMemoryBound(to: UInt8.self)
    out.withUnsafeMutableBytes { dst in
        for y in 0..<h { memcpy(dst.baseAddress! + y * w * 4, base + y * buffer.rowBytes, w * 4) }
    }
    return (out, w, h)
}

/// `<dir>` → `<dir>/composite.png`, `<dir>/layer-01.png`…; `<prefix>.png` → `<prefix>-composite.png`, `<prefix>-layer-01.png`…
func layerOutputPaths(_ output: URL, count: Int) throws -> (composite: URL, layers: [URL]) {
    let names = (1...max(count, 1)).prefix(count).map { String(format: "layer-%02d.png", $0) }
    if output.pathExtension.lowercased() == "png" {
        let base = output.deletingPathExtension()
        let dir = base.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let stem = base.lastPathComponent
        return (dir.appendingPathComponent("\(stem)-composite.png"), names.map { dir.appendingPathComponent("\(stem)-\($0)") })
    }
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    return (output.appendingPathComponent("composite.png"), names.map { output.appendingPathComponent($0) })
}

func jsonStringArray(_ values: [String]) -> String {
    "[" + values.map { "\"\(jsonEscape($0))\"" }.joined(separator: ",") + "]"
}

func formatMemoryPeaks(stage1MB: Double, stage2MB: Double, stage3MB: Double) -> String {
    let peakMB = max(stage1MB, max(stage2MB, stage3MB))
    return String(
        format: "{\"mlx_peak_mb\":%.2f,\"stage1_conditioner_mb\":%.2f,\"stage2_dit_mb\":%.2f,\"stage3_vae_mb\":%.2f}",
        peakMB, stage1MB, stage2MB, stage3MB
    )
}

func denoiseT2I(
    root: URL,
    condition: MingConditioning,
    noise: MLXArray,
    steps: Int,
    guidance: Float,
    computeDtype: DType,
    progress: ((Int, Int) -> Void)? = nil
) throws -> MLXArray {
    let dit = try MingWeights.loadTransformer(root: root, dtype: computeDtype)
    let schedulerConfig = try MingConfigs.load(
        MingSchedulerConfig.self,
        root.appendingPathComponent("scheduler/scheduler_config.json")
    )
    let sched = MingScheduler(config: schedulerConfig, steps: steps)
    let c1 = condition.learnable.map { $0[0].asType(computeDtype) }
    let c2 = condition.directVLM.map { $0[0].asType(computeDtype) }
    let cfg = guidance > 1
    var latents = noise.asType(.float32)
    let n = sched.effectiveSteps
    for i in 0..<n {
        try Task.checkCancellation()
        let x = latents[0].asType(computeDtype).expandedDimensions(axis: 1)
        let tv = sched.ditTime(i)
        let v: MLXArray
        if cfg {
            let t = MLXArray([tv])
            let pos = dit([x], t: t, capFeats: [c1], capFeats2: [c2])[0].asType(.float32)
            let neg = dit([x], t: t, capFeats: [c1.map { $0 * 0 }], capFeats2: [c2.map { $0 * 0 }])[0].asType(.float32)
            v = pos + guidance * (pos - neg)
        } else {
            v = dit([x], t: MLXArray([tv]), capFeats: [c1], capFeats2: [c2])[0].asType(.float32)
        }
        latents = sched.step(i, sample: latents, modelOutput: v[0..., 0].expandedDimensions(axis: 0))
        eval(latents)
        progress?(i + 1, n)
    }
    return latents
}

func denoiseLayers(
    root: URL,
    conditioning: MingConditioning,
    refLatents: MLXArray,
    noise: MLXArray,
    steps: Int,
    guidance: Float,
    computeDtype: DType,
    progress: ((Int, Int) -> Void)? = nil
) throws -> MLXArray {
    let dit = try MingWeights.loadTransformer(root: root, dtype: computeDtype)
    let schedulerConfig = try MingConfigs.load(
        MingSchedulerConfig.self,
        root.appendingPathComponent("scheduler/scheduler_config.json")
    )
    let sched = MingScheduler(config: schedulerConfig, steps: steps)
    let frameCount = noise.dim(0)
    let c1 = conditioning.learnable.map { $0[0].asType(computeDtype) }
    let c2 = conditioning.directVLM.map { $0[0].asType(computeDtype) }
    let r = refLatents.asType(computeDtype)
    var latents = noise.asType(.float32).transposed(1, 0, 2, 3)
    let n = sched.effectiveSteps
    for i in 0..<n {
        try Task.checkCancellation()
        let x = latents.asType(computeDtype)
        let tv = sched.ditTime(i)
        let v: MLXArray
        if guidance > 1 {
            let t = MLXArray([tv])
            let pos = dit([x], t: t, capFeats: [c1], capFeats2: [c2], refX: [r])[0][0..., ..<frameCount].asType(.float32)
            let neg = dit([x], t: t, capFeats: [c1.map { $0 * 0 }], capFeats2: [c2.map { $0 * 0 }], refX: [r])[0][0..., ..<frameCount].asType(.float32)
            v = pos + guidance * (pos - neg)
        } else {
            v = dit([x], t: MLXArray([tv]), capFeats: [c1], capFeats2: [c2], refX: [r])[0][0..., ..<frameCount].asType(.float32)
        }
        latents = sched.step(i, sample: latents, modelOutput: v)
        eval(latents)
        progress?(i + 1, n)
    }
    return latents
}

func decodeSingleLatent(_ latents: MLXArray, vae: MingVAE) -> MLXArray {
    let z = vae.toVAESpace(latents.asType(.float32)).expandedDimensions(axis: 2)
    let img = vae.decodeTiled(z)[0, 0..., 0].asType(.float32)
    let u8 = round(clip(img / 2 + 0.5, min: 0, max: 1) * 255).asType(.uint8).transposed(1, 2, 0)
    eval(u8)
    return u8
}

func decodeLatentRGBA(root: URL, latents: MLXArray) throws -> [UInt8] {
    let vae = try MingWeights.loadVAE(root: root, dtype: .float32)
    return decodeSingleLatent(latents, vae: vae).asArray(UInt8.self)
}

func decodeFrames(_ latents: MLXArray, root: URL) throws -> [MLXArray] {
    let vae = try MingWeights.loadVAE(root: root, dtype: .float32)
    var out: [MLXArray] = []
    out.reserveCapacity(latents.dim(1))
    for f in 0..<latents.dim(1) {
        let frame = decodeSingleLatent(latents[0..., f].expandedDimensions(axis: 0), vae: vae)
        if f >= 1 {
            let rgb = frame[0..., 0..., 0..<3]
            let alpha = frame[0..., 0..., 3..<4]
            let cleanAlpha = MLX.where(alpha .<= UInt8(25), MLXArray(UInt8(0)), alpha)
            let cleaned = concatenated([rgb, cleanAlpha], axis: 2)
            eval(cleaned)
            out.append(cleaned)
        } else {
            out.append(frame)
        }
    }
    return out
}

func encodeReferenceLatents(root: URL, refPixels: MLXArray) throws -> MLXArray {
    let vae = try MingWeights.loadVAE(root: root, dtype: .float32)
    let mode = vae.encodeMode(refPixels.expandedDimensions(axis: 2))
    let z = vae.toLatentSpace(mode.asType(.float32))[0]
    eval(z)
    return z
}

func runLayer() async throws {
    let options = try parseLayerOptions()
    MLX.Memory.cacheLimit = options.cacheGB << 30
    let prompt = try layerPrompt(spec: options.prompt, numLayers: options.numLayers)
    let input = try decodeRGBA(options.input)
    let computeDtype: DType = options.dtype == "fp16" ? .float16 : .bfloat16

    // Stage 1: ViT then conditioner, each scoped inside encodeLayer and released before the DiT loads.
    MLX.Memory.peakMemory = 0
    emitPhase("encoding_prompt", "Stage 1/3: encoding the input image (ViT) and layer prompt (Ming conditioner)...")
    let inputs = try await MingT2IPipeline.encodeLayer(
        rgba: input.pixels, width: input.width, height: input.height, prompt: prompt,
        resolution: options.resolution, root: options.root, dtype: computeDtype)
    if inputs.numLayers < 1 || inputs.numLayers > maxLayerCount {
        throw HelperError.usage("\(inputs.numLayers) layers requested; between 1 and \(maxLayerCount) are supported")
    }
    let stage1MB = Double(MLX.Memory.peakMemory) / 1_048_576
    MLX.Memory.clearCache()

    // Stage 2: Reference VAE encode (scoped/evicted) -> DiT denoise (scoped/evicted before Stage 3 VAE decode).
    MLX.Memory.peakMemory = 0
    emitPhase("loading_transformer", "Stage 2/3: encoding reference latents and loading quantized Ming DiT...")
    let refLatents = try encodeReferenceLatents(root: options.root, refPixels: inputs.refPixels)
    MLX.Memory.clearCache()
    let noise = MingT2IPipeline.layerNoise(frames: inputs.frames, size: inputs.diffusionSize, seed: options.seed)
    emitPhase("denoise", "Stage 2/3: denoising \(inputs.frames) frames at \(inputs.diffusionSize)...")
    let latents = try denoiseLayers(
        root: options.root,
        conditioning: inputs.conditioning,
        refLatents: refLatents,
        noise: noise,
        steps: options.steps,
        guidance: options.guidance,
        computeDtype: computeDtype
    ) { step, total in
        emitProgress(step: step, total: total)
    }
    if any(isNaN(latents)).item(Bool.self) || any(isInf(latents)).item(Bool.self) {
        throw HelperError.usage("non-finite latents with \(options.dtype) DiT compute; use bf16")
    }
    let stage2MB = Double(MLX.Memory.peakMemory) / 1_048_576
    MLX.Memory.clearCache()

    // Stage 3: Standalone FP32 RGBA VAE decode after DiT eviction + alpha floor on decomposed layers.
    MLX.Memory.peakMemory = 0
    emitPhase("decode", "Stage 3/3: decoding \(inputs.frames) RGBA frames...")
    let size = inputs.outputSize
    var frames = MingT2IPipeline.resizeOutputs(try decodeFrames(latents, root: options.root), to: size)
    for index in 1..<frames.count {
        floorAlpha(&frames[index])
    }
    let stage3MB = Double(MLX.Memory.peakMemory) / 1_048_576
    MLX.Memory.clearCache()
    let paths = try layerOutputPaths(options.output, count: frames.count - 1)
    for (index, frame) in frames.enumerated() {
        let url = index == 0 ? paths.composite : paths.layers[index - 1]
        try encodePNG(rgba: frame, width: size.width, height: size.height).write(to: url, options: .atomic)
    }
    emit([
        ("status", "\"success\""),
        ("task", "\"layer-decompose\""),
        ("path", "\"\(jsonEscape(paths.composite.path))\""),
        ("composite", "\"\(jsonEscape(paths.composite.path))\""),
        ("layers", jsonStringArray(paths.layers.map(\.path))),
        ("count", "\(paths.layers.count)"),
        ("width", "\(size.width)"),
        ("height", "\(size.height)"),
        ("diffusion_width", "\(inputs.diffusionSize.width)"),
        ("diffusion_height", "\(inputs.diffusionSize.height)"),
        ("resolution", "\(inputs.resolution)"),
        ("prompt", "\"\(jsonEscape(inputs.prompt))\""),
        ("dtype", "\"\(options.dtype)\""),
        ("steps", "\(options.steps)"),
        ("guidance", "\(options.guidance)"),
        ("memory_peaks", formatMemoryPeaks(stage1MB: stage1MB, stage2MB: stage2MB, stage3MB: stage3MB)),
    ])
}

func run() async throws {
    if CommandLine.arguments.contains("--layer") {
        try await runLayer()
        return
    }
    let options = try parseOptions()
    MLX.Memory.cacheLimit = options.cacheGB << 30

    let resolution = MingTask.textToImage.resolve(options.resolution)
    let sizes = MingSizes.processRatio(oriH: options.height, oriW: options.width, highres: resolution)
    let diffusion = sizes.closest
    // DiffusionBear dimensions are exact output dimensions; `sizes.resize` is only
    // the bucket-preserving intermediate aspect and can exceed the requested preset.
    let output = MingSize(height: options.height, width: options.width)

    MLX.Memory.peakMemory = 0
    emitPhase("encoding_prompt", "Stage 1/3: loading Ming conditioner and encoding prompt...")
    let prompts = options.transparent ? transparentPrompts(options.prompt) : [options.prompt]
    let ids = try await MingT2IPipeline.promptIds(prompts, root: options.root)
    // Pre-quantized snapshots are detected from the sibling .scales/.biases keys;
    // the conditioner is scoped inside encodeAll and released before the DiT loads.
    let computeDtype: DType = options.dtype == "fp16" ? .float16 : .bfloat16
    let conditions = try MingT2IPipeline.encodeAll(promptIds: ids, root: options.root, dtype: computeDtype)
    let stage1MB = Double(MLX.Memory.peakMemory) / 1_048_576
    MLX.Memory.clearCache()

    let noise = MingT2IPipeline.noise(width: diffusion.width, height: diffusion.height, seed: options.seed)
    var pixels: [UInt8] = []
    var stage2MB = 0.0
    var stage3MB = 0.0
    var transparentAttempt = 0
    var finalAlphaTransparent = false

    for (attempt, condition) in conditions.enumerated() {
        MLX.Memory.peakMemory = 0
        emitPhase("loading_transformer", "Stage 2/3: loading quantized Ming DiT...")
        emitPhase("denoise", "Stage 2/3: denoising \(diffusion.width)×\(diffusion.height) latents...")
        let latents = try denoiseT2I(
            root: options.root,
            condition: condition,
            noise: noise,
            steps: options.steps,
            guidance: options.guidance,
            computeDtype: computeDtype
        ) { step, total in
            emitProgress(step: step, total: total)
        }
        if any(isNaN(latents)).item(Bool.self) || any(isInf(latents)).item(Bool.self) {
            throw HelperError.usage("non-finite latents with \(options.dtype) DiT compute; use bf16")
        }
        stage2MB = max(stage2MB, Double(MLX.Memory.peakMemory) / 1_048_576)
        MLX.Memory.clearCache()

        MLX.Memory.peakMemory = 0
        emitPhase("decode", "Stage 3/3: decoding RGBA image...")
        var rendered = try decodeLatentRGBA(root: options.root, latents: latents)
        stage3MB = max(stage3MB, Double(MLX.Memory.peakMemory) / 1_048_576)
        MLX.Memory.clearCache()

        if options.transparent {
            floorAlpha(&rendered)
        }
        if output != diffusion {
            rendered = MingPIL.resizeRGBA(rendered, width: diffusion.width, height: diffusion.height,
                                          outWidth: output.width, outHeight: output.height, filter: .lanczos)
            if options.transparent {
                floorAlpha(&rendered)
            }
        }

        if options.transparent {
            transparentAttempt = attempt + 1
            let isTransparent = alphaIsTransparent(rendered)
            if attempt == 0 {
                pixels = rendered
                finalAlphaTransparent = isTransparent
            }
            if isTransparent {
                pixels = rendered
                finalAlphaTransparent = true
                break
            }
        } else {
            pixels = rendered
            break
        }
    }

    let png = try encodePNG(rgba: pixels, width: output.width, height: output.height)
    try png.write(to: options.output, options: .atomic)
    var fields: [(String, String)] = [
        ("status", "\"success\""),
        ("path", "\"\(jsonEscape(options.output.path))\""),
        ("width", "\(output.width)"),
        ("height", "\(output.height)"),
        ("dtype", "\"\(options.dtype)\""),
        ("steps", "\(options.steps)"),
        ("guidance", "\(options.guidance)"),
        ("alpha_transparent", finalAlphaTransparent ? "true" : "false"),
        ("memory_peaks", formatMemoryPeaks(stage1MB: stage1MB, stage2MB: stage2MB, stage3MB: stage3MB)),
    ]
    if options.transparent {
        fields.append(("transparent_attempt", "\(transparentAttempt)"))
    }
    emit(fields)
}

@main
struct MingHelperMain {
    static func main() async {
        do {
            try await run()
        } catch {
            emit([("status", "\"error\""), ("error", "\"\(jsonEscape(String(describing: error)))\"")])
            exit(1)
        }
    }
}
