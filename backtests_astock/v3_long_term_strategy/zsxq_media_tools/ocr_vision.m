#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>

static NSArray<NSString *> *ocrCG(CGImageRef cg) {
    VNRecognizeTextRequest *req = [[VNRecognizeTextRequest alloc] init];
    req.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
    req.recognitionLanguages = @[@"zh-Hans", @"en-US"];
    req.usesLanguageCorrection = YES;
    VNImageRequestHandler *h = [[VNImageRequestHandler alloc] initWithCGImage:cg options:@{}];
    NSError *err = nil;
    if (![h performRequests:@[req] error:&err] || !req.results) return @[];
    NSArray *sorted = [req.results sortedArrayUsingComparator:^NSComparisonResult(VNRecognizedTextObservation *a, VNRecognizedTextObservation *b) {
        CGFloat ay = CGRectGetMidY(a.boundingBox), by = CGRectGetMidY(b.boundingBox);
        if (fabs(ay - by) > 0.012) return ay > by ? NSOrderedAscending : NSOrderedDescending;
        return a.boundingBox.origin.x < b.boundingBox.origin.x ? NSOrderedAscending : NSOrderedDescending;
    }];
    NSMutableArray<NSString *> *out = [NSMutableArray array];
    for (VNRecognizedTextObservation *o in sorted) {
        VNRecognizedText *top = [[o topCandidates:1] firstObject];
        if (top.string) [out addObject:top.string];
    }
    return out;
}

int main(int argc, const char * argv[]) {
    @autoreleasepool {
        char buf[4096];
        while (fgets(buf, sizeof(buf), stdin)) {
            @autoreleasepool {
                NSString *path = [[NSString stringWithUTF8String:buf] stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
                if (path.length == 0) continue;
                NSImage *img = [[NSImage alloc] initWithContentsOfFile:path];
                CGImageRef cg = [img CGImageForProposedRect:NULL context:nil hints:nil];
                int w = 0, h = 0;
                NSMutableArray<NSString *> *lines = [NSMutableArray array];
                if (cg) {
                    w = (int)CGImageGetWidth(cg);
                    h = (int)CGImageGetHeight(cg);
                    if (h <= 2400) {
                        [lines addObjectsFromArray:ocrCG(cg)];
                    } else {
                        int stripH = 2000, overlap = 120, y = 0;
                        while (y < h) {
                            int curH = (stripH < h - y) ? stripH : (h - y);
                            CGImageRef crop = CGImageCreateWithImageInRect(cg, CGRectMake(0, y, w, curH));
                            if (crop) {
                                for (NSString *ln in ocrCG(crop)) {
                                    if (![lines.lastObject isEqualToString:ln]) [lines addObject:ln];
                                }
                                CGImageRelease(crop);
                            }
                            if (y + curH >= h) break;
                            y += (stripH - overlap);
                        }
                    }
                }
                NSString *text = [lines componentsJoinedByString:@"\n"];
                NSDictionary *obj = @{@"path": path, @"w": @(w), @"h": @(h), @"chars": @(text.length), @"text": text};
                NSData *jd = [NSJSONSerialization dataWithJSONObject:obj options:0 error:nil];
                if (jd) {
                    fwrite(jd.bytes, 1, jd.length, stdout);
                    fputc('\n', stdout);
                    fflush(stdout);
                }
            }
        }
    }
    return 0;
}
