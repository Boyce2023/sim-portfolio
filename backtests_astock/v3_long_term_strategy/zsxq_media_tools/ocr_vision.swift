import Foundation
import Vision
import AppKit
import CoreGraphics

func ocrCGImage(_ cg: CGImage) -> [String] {
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.recognitionLanguages = ["zh-Hans", "en-US"]
    req.usesLanguageCorrection = true
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    do {
        try handler.perform([req])
    } catch {
        return []
    }
    guard let obs = req.results else { return [] }
    // Sort top-to-bottom (Vision origin is bottom-left), then left-to-right within same row
    let sorted = obs.sorted { a, b in
        let ay = a.boundingBox.midY, by = b.boundingBox.midY
        if abs(ay - by) > 0.012 { return ay > by }
        return a.boundingBox.minX < b.boundingBox.minX
    }
    return sorted.compactMap { $0.topCandidates(1).first?.string }
}

func ocrImagePath(_ path: String) -> (Int, Int, [String]) {
    guard let nsImg = NSImage(contentsOfFile: path),
          let cg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        return (0, 0, [])
    }
    let w = cg.width, h = cg.height
    if h <= 2400 {
        return (w, h, ocrCGImage(cg))
    }
    // Slice ultra-tall screenshots into <=2000px vertical strips with 120px overlap
    let stripH = 2000, overlap = 120
    var y = 0
    var allLines: [String] = []
    while y < h {
        let curH = min(stripH, h - y)
        let rect = CGRect(x: 0, y: y, width: w, height: curH)
        if let crop = cg.cropping(to: rect) {
            let chunk = ocrCGImage(crop)
            for ln in chunk {
                if allLines.last != ln { allLines.append(ln) }
            }
        }
        if y + curH >= h { break }
        y += (stripH - overlap)
    }
    return (w, h, allLines)
}

while let line = readLine() {
    let path = line.trimmingCharacters(in: .whitespacesAndNewlines)
    if path.isEmpty { continue }
    let (w, h, lines) = ocrImagePath(path)
    let text = lines.joined(separator: "\n")
    let obj: [String: Any] = ["path": path, "w": w, "h": h, "chars": text.count, "text": text]
    if let data = try? JSONSerialization.data(withJSONObject: obj),
       let s = String(data: data, encoding: .utf8) {
        print(s)
        fflush(stdout)
    }
}
