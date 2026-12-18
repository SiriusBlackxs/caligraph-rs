//! Native `.xopp` (Xournal++ GZIP-compressed XML) exporter & importer.

use crate::prediction::StrokePoint;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::io::{self, Read, Write};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanvasBackground {
    DarkMode,
    WhitePaper,
    DottedGrid,
    LinedPaper,
    GraphGrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrokeTool {
    Pen,
    Highlighter,
}

#[derive(Debug, Clone)]
pub struct ExportStroke {
    pub tool: StrokeTool,
    pub color_hex: String,
    pub base_width: f32,
    pub points: Vec<StrokePoint>,
}

#[derive(Debug, Clone)]
pub struct ImportedXoppDoc {
    pub background: CanvasBackground,
    pub strokes: Vec<ExportStroke>,
}

/// Serializes canvas strokes into a Xournal++ compatible XML string
/// normalized onto an A4-proportioned or bounding-fitted page.
pub fn build_xopp_xml(strokes: &[ExportStroke], bg: CanvasBackground) -> String {
    let mut min_x = 0.0_f64;
    let mut min_y = 0.0_f64;
    let mut max_x = 595.276_f64; // A4 width in pt
    let mut max_y = 841.890_f64; // A4 height in pt

    for s in strokes {
        for p in &s.points {
            if !p.x.is_finite() || !p.y.is_finite() {
                continue;
            }
            min_x = min_x.min(p.x - 32.0);
            min_y = min_y.min(p.y - 32.0);
            max_x = max_x.max(p.x + 32.0);
            max_y = max_y.max(p.y + 32.0);
        }
    }

    let page_w = (max_x - min_x).max(595.276);
    let page_h = (max_y - min_y).max(841.890);

    let (bg_style, bg_color) = match bg {
        CanvasBackground::DarkMode => ("plain", "#111318ff"),
        CanvasBackground::WhitePaper => ("plain", "#ffffffff"),
        CanvasBackground::DottedGrid => ("dotted", "#fcfbf7ff"),
        CanvasBackground::LinedPaper => ("lined", "#faf9f5ff"),
        CanvasBackground::GraphGrid => ("graph", "#fcfbf7ff"),
    };

    let mut xml = String::with_capacity(4096);
    xml.push_str("<?xml version=\"1.0\" standalone=\"no\"?>\n");
    xml.push_str("<xournal creator=\"caligraph-rs 0.1.0\" fileversion=\"4\">\n");
    xml.push_str("<title>caligraph-rs note</title>\n");
    xml.push_str(&format!("<page width=\"{page_w:.2}\" height=\"{page_h:.2}\">\n"));
    xml.push_str(&format!(
        "<background type=\"solid\" color=\"{bg_color}\" style=\"{bg_style}\"/>\n"
    ));
    xml.push_str("<layer>\n");

    for s in strokes {
        let valid_pts: Vec<&StrokePoint> = s
            .points
            .iter()
            .filter(|p| p.x.is_finite() && p.y.is_finite() && p.pressure.is_finite())
            .collect();
        if valid_pts.is_empty() {
            continue;
        }
        let alpha_hex = match s.tool {
            StrokeTool::Pen => "ff",
            StrokeTool::Highlighter => "66",
        };
        let color_rgba = normalize_hex_rgba(&s.color_hex, alpha_hex);
        let tool_attr = match s.tool {
            StrokeTool::Pen => "pen",
            StrokeTool::Highlighter => "highlighter",
        };
        let width_scale = match s.tool {
            StrokeTool::Pen => 1.0_f32,
            StrokeTool::Highlighter => 3.8_f32,
        };
        let widths: Vec<String> = valid_pts
            .iter()
            .map(|p| format!("{:.2}", (s.base_width * width_scale * p.pressure).max(0.5)))
            .collect();
        let coords: Vec<String> = valid_pts
            .iter()
            .map(|p| format!("{:.2} {:.2}", p.x - min_x, p.y - min_y))
            .collect();

        xml.push_str(&format!(
            "<stroke tool=\"{}\" ts=\"0\" fn=\"\" color=\"{}\" width=\"{}\">{}</stroke>\n",
            tool_attr,
            color_rgba,
            widths.join(" "),
            coords.join(" ")
        ));
    }

    xml.push_str("</layer>\n</page>\n</xournal>\n");
    xml
}

pub fn encode_xopp_gzip(strokes: &[ExportStroke], bg: CanvasBackground) -> io::Result<Vec<u8>> {
    let xml = build_xopp_xml(strokes, bg);
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(xml.as_bytes())?;
    encoder.finish()
}

pub fn decode_xopp_bytes(bytes: &[u8]) -> io::Result<String> {
    if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut decoder = GzDecoder::new(bytes);
        let mut xml = String::new();
        decoder.read_to_string(&mut xml)?;
        Ok(xml)
    } else {
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn extract_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let needle = format!("{key}={quote}");
        let mut offset = 0usize;
        while let Some(rel) = attrs[offset..].find(&needle) {
            let pos = offset + rel;
            let has_boundary =
                pos == 0 || attrs.as_bytes()[pos - 1].is_ascii_whitespace();
            if has_boundary {
                let rest = &attrs[pos + needle.len()..];
                if let Some(end) = rest.find(quote) {
                    return Some(&rest[..end]);
                }
            }
            offset = pos + 1;
        }
    }
    None
}

fn map_xopp_color(raw: Option<&str>) -> String {
    let Some(c) = raw.map(|s| s.trim().to_ascii_lowercase()) else {
        return "#18181b".to_string();
    };
    match c.as_str() {
        "black" => "#18181b".to_string(),
        "blue" => "#2563eb".to_string(),
        "red" => "#dc2626".to_string(),
        "green" => "#16a34a".to_string(),
        "gray" => "#64748b".to_string(),
        "lightblue" => "#38bdf8".to_string(),
        "lightgreen" => "#4ade80".to_string(),
        "magenta" => "#ec4899".to_string(),
        "orange" => "#f97316".to_string(),
        "yellow" => "#facc15".to_string(),
        "white" => "#f4f4f5".to_string(),
        _ if c.starts_with('#')
            && c.len() == 4
            && c[1..].bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            let b = c.as_bytes();
            format!(
                "#{}{}{}{}{}{}",
                b[1] as char, b[1] as char, b[2] as char, b[2] as char, b[3] as char, b[3] as char
            )
        }
        _ if c.starts_with('#')
            && (c.len() == 7 || c.len() == 9)
            && c[1..].bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            c[..7].to_string()
        }
        _ => "#18181b".to_string(),
    }
}

pub fn parse_xopp_xml(xml: &str) -> ImportedXoppDoc {
    let mut bg = CanvasBackground::WhitePaper;
    if let Some(bg_pos) = xml.find("<background") {
        if let Some(end) = xml[bg_pos..].find('>') {
            let attrs = &xml[bg_pos..bg_pos + end];
            let style = extract_attr(attrs, "style")
                .unwrap_or("")
                .to_ascii_lowercase();
            let color = extract_attr(attrs, "color")
                .unwrap_or("")
                .to_ascii_lowercase();
            if color.starts_with("#0") || color.starts_with("#1") || color == "black" {
                bg = CanvasBackground::DarkMode;
            } else if style == "dotted" {
                bg = CanvasBackground::DottedGrid;
            } else if style == "lined" || style == "ruled" {
                bg = CanvasBackground::LinedPaper;
            } else if style == "graph" {
                bg = CanvasBackground::GraphGrid;
            }
        }
    }

    let mut strokes = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel_start) = xml[cursor..].find("<stroke") {
        let tag_start = cursor + rel_start;
        let Some(rel_gt) = xml[tag_start..].find('>') else {
            break;
        };
        let attrs = &xml[tag_start + 7..tag_start + rel_gt];
        let body_start = tag_start + rel_gt + 1;
        let Some(rel_end) = xml[body_start..].find("</stroke>") else {
            break;
        };
        let body = &xml[body_start..body_start + rel_end];
        cursor = body_start + rel_end + 9;

        let tool = match extract_attr(attrs, "tool")
            .unwrap_or("pen")
            .to_ascii_lowercase()
            .as_str()
        {
            "highlighter" => StrokeTool::Highlighter,
            _ => StrokeTool::Pen,
        };
        let color_hex = map_xopp_color(extract_attr(attrs, "color"));
        let widths: Vec<f32> = extract_attr(attrs, "width")
            .unwrap_or("2.4")
            .split_whitespace()
            .filter_map(|s| s.parse::<f32>().ok())
            .filter(|w| w.is_finite() && *w > 0.0)
            .collect();
        let peak_w = widths.iter().copied().fold(0.0_f32, f32::max);
        let peak_w = if peak_w > 0.0 { peak_w } else { 2.4 };
        let nom_w = widths.first().copied().unwrap_or(peak_w);
        let base_width = if tool == StrokeTool::Highlighter {
            (peak_w / 3.8).max(2.0)
        } else {
            peak_w.clamp(1.5, 6.0)
        };

        let raw_tokens: Vec<&str> = body.split_whitespace().collect();
        if raw_tokens.len() < 4 {
            continue;
        }
        let mut points = Vec::with_capacity(raw_tokens.len() / 2);
        for pair in raw_tokens.chunks_exact(2) {
            let (Ok(x), Ok(y)) = (pair[0].parse::<f64>(), pair[1].parse::<f64>()) else {
                continue;
            };
            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            let p_idx = points.len();
            let w_sample = widths.get(p_idx).copied().unwrap_or(nom_w);
            let denom =
                (base_width * if tool == StrokeTool::Highlighter { 3.8 } else { 1.0 }).max(0.5);
            let pressure = (w_sample / denom).clamp(0.2, 1.0);
            points.push(StrokePoint {
                x,
                y,
                pressure,
                t_s: p_idx as f64 * 0.008,
            });
        }
        if points.len() >= 2 {
            strokes.push(ExportStroke {
                tool,
                color_hex,
                base_width,
                points,
            });
        }
    }

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in &strokes {
        for p in &s.points {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
    }
    if min_x.is_finite() {
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        for s in &mut strokes {
            for p in &mut s.points {
                p.x -= cx;
                p.y -= cy;
            }
        }
    }

    ImportedXoppDoc {
        background: bg,
        strokes,
    }
}

pub fn import_xopp_gzip(bytes: &[u8]) -> io::Result<ImportedXoppDoc> {
    let xml = decode_xopp_bytes(bytes)?;
    Ok(parse_xopp_xml(&xml))
}

fn normalize_hex_rgba(hex: &str, default_alpha: &str) -> String {
    let clean = hex.trim_start_matches('#');
    if clean.len() == 3 && clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        let b = clean.to_lowercase();
        let chars: Vec<char> = b.chars().collect();
        return format!(
            "#{}{}{}{}{}{}{}",
            chars[0], chars[0], chars[1], chars[1], chars[2], chars[2], default_alpha
        );
    }
    if clean.len() == 6 && clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        return format!("#{}{}", clean.to_lowercase(), default_alpha);
    }
    if clean.len() == 8 && clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        return format!("#{}", clean.to_lowercase());
    }
    format!("#111827{}", default_alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_valid_gzipped_xopp_xml() {
        let strokes = vec![
            ExportStroke {
                tool: StrokeTool::Pen,
                color_hex: "#2563eb".to_string(),
                base_width: 2.5,
                points: vec![
                    StrokePoint { x: 40.0, y: 50.0, pressure: 0.7, t_s: 0.0 },
                    StrokePoint { x: 90.0, y: 65.0, pressure: 0.5, t_s: 0.02 },
                ],
            },
            ExportStroke {
                tool: StrokeTool::Highlighter,
                color_hex: "#facc15".to_string(),
                base_width: 3.2,
                points: vec![
                    StrokePoint { x: 35.0, y: 55.0, pressure: 0.8, t_s: 0.1 },
                    StrokePoint { x: 110.0, y: 55.0, pressure: 0.8, t_s: 0.2 },
                ],
            },
        ];
        let gz = encode_xopp_gzip(&strokes, CanvasBackground::LinedPaper).unwrap();
        let xml = decode_xopp_bytes(&gz).unwrap();
        assert!(xml.contains("<xournal creator=\"caligraph-rs 0.1.0\""));
        assert!(xml.contains("style=\"lined\""));
        let imported = import_xopp_gzip(&gz).unwrap();
        assert_eq!(imported.background, CanvasBackground::LinedPaper);
        assert_eq!(imported.strokes.len(), 2);
        assert_eq!(imported.strokes[1].tool, StrokeTool::Highlighter);
    }
}
