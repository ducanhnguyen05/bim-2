"""
Diagnostic tool to analyze why OpenCV isn't detecting squares.
This will show you what contours exist and why they're being rejected.
"""

import cv2
import numpy as np
import json
from pathlib import Path


def analyze_contours_detailed(mask_path, img_path, output_dir="out/diagnostics"):
    """
    Analyze all contours in the mask and show why they pass/fail detection criteria.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load mask and original image
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.imread(img_path)
    
    if mask is None or img is None:
        print(f"Error: Could not load {mask_path} or {img_path}")
        return
    
    # Find all contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"\n{'='*70}")
    print(f"CONTOUR ANALYSIS")
    print(f"{'='*70}")
    print(f"Total contours found: {len(contours)}")
    print(f"{'='*70}\n")
    
    # Analyze each contour
    results = []
    
    for idx, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        corners = len(approx)
        
        # Determine pass/fail for different criteria
        checks = {
            'area_min': area >= 20,
            'area_max': area <= 100000,
            'aspect_ratio': 0.5 <= aspect_ratio <= 1.5,
            'corners': 3 <= corners <= 12
        }
        
        all_pass = all(checks.values())
        
        results.append({
            'idx': idx,
            'area': area,
            'bbox': (x, y, w, h),
            'aspect_ratio': aspect_ratio,
            'corners': corners,
            'perimeter': perimeter,
            'checks': checks,
            'passed': all_pass
        })
    
    # Sort by area (largest first)
    results.sort(key=lambda x: x['area'], reverse=True)
    
    # Print top 20 contours
    print("Top 20 contours by area:\n")
    print(f"{'#':<4} {'Area':<10} {'Size':<12} {'Ratio':<7} {'Corners':<8} {'Status':<15} {'Why Failed'}")
    print(f"{'-'*90}")
    
    for i, r in enumerate(results[:20], 1):
        w, h = r['bbox'][2], r['bbox'][3]
        status = "✓ PASS" if r['passed'] else "✗ FAIL"
        
        # Determine failure reason
        if not r['passed']:
            failures = []
            if not r['checks']['area_min']:
                failures.append("too small")
            if not r['checks']['area_max']:
                failures.append("too large")
            if not r['checks']['aspect_ratio']:
                failures.append(f"ratio {r['aspect_ratio']:.2f}")
            if not r['checks']['corners']:
                failures.append(f"{r['corners']} corners")
            fail_reason = ", ".join(failures)
        else:
            fail_reason = ""
        
        print(f"{i:<4} {r['area']:<10.0f} {w}x{h:<8} {r['aspect_ratio']:<7.2f} "
              f"{r['corners']:<8} {status:<15} {fail_reason}")
    
    # Create visualizations
    print(f"\n{'='*70}")
    print("Creating visualization images...")
    print(f"{'='*70}\n")
    
    # 1. All contours with color coding
    vis_all = img.copy()
    for r in results:
        color = (0, 255, 0) if r['passed'] else (0, 0, 255)  # Green=pass, Red=fail
        x, y, w, h = r['bbox']
        cv2.rectangle(vis_all, (x, y), (x+w, y+h), color, 2)
        cv2.putText(vis_all, f"{r['idx']}", (x, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    cv2.imwrite(f"{output_dir}/all_contours_labeled.png", vis_all)
    print(f"[1] All contours (green=pass, red=fail): {output_dir}/all_contours_labeled.png")
    
    # 2. Only passing contours
    vis_pass = img.copy()
    passed_count = 0
    for r in results:
        if r['passed']:
            x, y, w, h = r['bbox']
            cv2.rectangle(vis_pass, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(vis_pass, f"#{passed_count+1}", (x, y-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            passed_count += 1
    cv2.imwrite(f"{output_dir}/passing_contours_only.png", vis_pass)
    print(f"[2] Passing contours only ({passed_count} found): {output_dir}/passing_contours_only.png")
    
    # 3. Size distribution visualization
    vis_size = img.copy()
    for r in results:
        x, y, w, h = r['bbox']
        area = r['area']
        
        # Color code by size
        if area < 100:
            color = (255, 0, 0)    # Blue = tiny
        elif area < 500:
            color = (255, 255, 0)  # Cyan = small
        elif area < 2000:
            color = (0, 255, 255)  # Yellow = medium
        else:
            color = (0, 255, 0)    # Green = large
        
        cv2.rectangle(vis_size, (x, y), (x+w, y+h), color, 2)
    
    # Add legend
    legend_y = 30
    cv2.rectangle(vis_size, (10, legend_y), (30, legend_y+20), (255, 0, 0), -1)
    cv2.putText(vis_size, "< 100px²", (35, legend_y+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    legend_y += 30
    cv2.rectangle(vis_size, (10, legend_y), (30, legend_y+20), (255, 255, 0), -1)
    cv2.putText(vis_size, "100-500px²", (35, legend_y+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    legend_y += 30
    cv2.rectangle(vis_size, (10, legend_y), (30, legend_y+20), (0, 255, 255), -1)
    cv2.putText(vis_size, "500-2000px²", (35, legend_y+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    legend_y += 30
    cv2.rectangle(vis_size, (10, legend_y), (30, legend_y+20), (0, 255, 0), -1)
    cv2.putText(vis_size, "> 2000px²", (35, legend_y+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    cv2.imwrite(f"{output_dir}/size_distribution.png", vis_size)
    print(f"[3] Size distribution: {output_dir}/size_distribution.png")
    
    # 4. Aspect ratio issues
    vis_ratio = img.copy()
    for r in results:
        x, y, w, h = r['bbox']
        ratio = r['aspect_ratio']
        
        # Color code by aspect ratio deviation from 1.0
        if 0.8 <= ratio <= 1.2:
            color = (0, 255, 0)      # Green = very square
        elif 0.5 <= ratio <= 1.5:
            color = (0, 255, 255)    # Yellow = acceptable
        else:
            color = (0, 0, 255)      # Red = too elongated
        
        cv2.rectangle(vis_ratio, (x, y), (x+w, y+h), color, 2)
        cv2.putText(vis_ratio, f"{ratio:.2f}", (x, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    cv2.imwrite(f"{output_dir}/aspect_ratio_analysis.png", vis_ratio)
    print(f"[4] Aspect ratio analysis: {output_dir}/aspect_ratio_analysis.png")
    
    # Statistics summary
    print(f"\n{'='*70}")
    print("STATISTICS SUMMARY")
    print(f"{'='*70}")
    
    total = len(results)
    passed = sum(1 for r in results if r['passed'])
    
    print(f"Total contours: {total}")
    print(f"Passing all criteria: {passed} ({passed/total*100:.1f}%)")
    print(f"\nRejection breakdown:")
    print(f"  Failed area (too small): {sum(1 for r in results if not r['checks']['area_min'])}")
    print(f"  Failed area (too large): {sum(1 for r in results if not r['checks']['area_max'])}")
    print(f"  Failed aspect ratio: {sum(1 for r in results if not r['checks']['aspect_ratio'])}")
    print(f"  Failed corner count: {sum(1 for r in results if not r['checks']['corners'])}")
    
    # Area distribution
    areas = [r['area'] for r in results]
    if areas:
        print(f"\nArea distribution:")
        print(f"  Min: {min(areas):.0f}")
        print(f"  Max: {max(areas):.0f}")
        print(f"  Mean: {np.mean(areas):.0f}")
        print(f"  Median: {np.median(areas):.0f}")
    
    # Aspect ratio distribution
    ratios = [r['aspect_ratio'] for r in results]
    if ratios:
        print(f"\nAspect ratio distribution:")
        print(f"  Min: {min(ratios):.2f}")
        print(f"  Max: {max(ratios):.2f}")
        print(f"  Mean: {np.mean(ratios):.2f}")
        print(f"  Median: {np.median(ratios):.2f}")
    
    print(f"{'='*70}\n")
    
    # Recommendations
    print("RECOMMENDATIONS:")
    print("-" * 70)
    
    if passed == 0:
        # Analyze why nothing passed
        most_common_failure = max(
            [
                ('area_min', sum(1 for r in results if not r['checks']['area_min'])),
                ('area_max', sum(1 for r in results if not r['checks']['area_max'])),
                ('aspect_ratio', sum(1 for r in results if not r['checks']['aspect_ratio'])),
                ('corners', sum(1 for r in results if not r['checks']['corners']))
            ],
            key=lambda x: x[1]
        )
        
        print(f"Main issue: {most_common_failure[0]} ({most_common_failure[1]} failures)")
        
        if most_common_failure[0] == 'aspect_ratio':
            actual_ratios = [r['aspect_ratio'] for r in results[:10]]
            print(f"\nTop contours have ratios: {[f'{r:.2f}' for r in actual_ratios]}")
            print(f"Suggestion: Increase aspect_ratio_tol to at least {max(max(ratios) - 1, 1 - min(ratios)):.2f}")
        
        elif most_common_failure[0] == 'area_min':
            print(f"\nTop contours have areas: {[f'{r:.0f}' for r in sorted(areas, reverse=True)[:10]]}")
            print(f"Suggestion: Decrease min_area to {min(areas) * 0.8:.0f}")
        
        elif most_common_failure[0] == 'corners':
            corner_counts = [r['corners'] for r in results[:20]]
            print(f"\nTop contours have corners: {corner_counts}")
            print(f"Suggestion: Adjust corner range to {min(corner_counts)}-{max(corner_counts)}")
    
    else:
        print(f"✓ Detection is working! Found {passed} squares.")
        print(f"  If this seems low, consider relaxing criteria to catch more symbols.")
    
    print(f"{'='*70}\n")
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Diagnose square detection issues')
    parser.add_argument('--mask', default='out/debug/page_000_6_morph_close.png',
                       help='Path to final mask image')
    parser.add_argument('--image', default='out/rendered/page_000.png',
                       help='Path to original rendered image')
    parser.add_argument('--output', default='out/diagnostics',
                       help='Output directory for diagnostic images')
    
    args = parser.parse_args()
    
    print(f"\n{'='*70}")
    print("SQUARE DETECTION DIAGNOSTICS")
    print(f"{'='*70}")
    print(f"Mask: {args.mask}")
    print(f"Image: {args.image}")
    print(f"Output: {args.output}")
    print(f"{'='*70}\n")
    
    analyze_contours_detailed(args.mask, args.image, args.output)


if __name__ == "__main__":
    main()