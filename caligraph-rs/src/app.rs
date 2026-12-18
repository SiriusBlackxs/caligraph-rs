//! Main eframe / egui + wgpu freeform canvas application.

use crate::ai_bridge::{spawn_unix_socket_bridge, AiRecognitionResult};
use crate::calligraphy::{
    beautify_cluster_with_context, estimate_reference_x_height, BeautifyStrength,
    StrokeSemanticHint,
};
use crate::clustering::{AsyncClusterWorker, ClusterId, StrokeId};
use crate::filters::StylusOneEuroFilter;
use crate::history::{HistoryAction, HistoryStack};
use crate::mesh::{build_highlighter_mesh, build_ribbon_mesh};
use crate::prediction::{predict_next_frame, StrokePoint, VelocityPressureEstimator};
use crate::shapes::{
    build_arrow_points, build_ellipse_points, build_line_points, build_rect_points,
    hit_test_stroke,
};
use crate::xopp::{
    encode_xopp_gzip, import_xopp_gzip, CanvasBackground, ExportStroke, StrokeTool,
};
use crossbeam_channel::Receiver;
use eframe::egui::{self, Color32, Pos2, Sense, Shape, Vec2};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawMode {
    Calligraphy,
    Freehand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveTool {
    Pen,
    Highlighter,
    Eraser,
    Select,
    Line,
    Arrow,
    Rectangle,
    Ellipse,
    Pan,
}

#[derive(Debug, Clone)]
pub struct CanvasStroke {
    pub id: StrokeId,
    pub mode: DrawMode,
    pub tool: StrokeTool,
    pub color: Color32,
    pub base_width: f32,
    pub raw_points: Vec<StrokePoint>,
    pub display_points: Vec<StrokePoint>,
    pub is_beautified: bool,
    pub cluster_id: Option<ClusterId>,
    pub semantic_hint: Option<StrokeSemanticHint>,
    pub deleted: bool,
}

pub struct CaligraphApp {
    start_instant: Instant,
    strokes: Vec<CanvasStroke>,
    stroke_index: HashMap<StrokeId, usize>,
    next_stroke_id: StrokeId,

    // Active stroke / shape / eraser / selection gesture state
    active_points: Vec<StrokePoint>,
    is_drawing: bool,
    shape_drag: Option<(f64, f64, f64, f64)>,
    selected_ids: Vec<StrokeId>,
    select_marquee: Option<(f64, f64, f64, f64)>,
    move_drag: Option<(f64, f64, f64, f64)>,
    erased_in_gesture: Vec<StrokeId>,
    is_erasing: bool,
    filter: StylusOneEuroFilter,
    pressure_est: VelocityPressureEstimator,

    // Viewport (infinite pan & zoom)
    pan: Vec2,
    zoom: f32,

    // Controls
    mode: DrawMode,
    active_tool: ActiveTool,
    strength: BeautifyStrength,
    background: CanvasBackground,
    ink_color: Color32,
    highlighter_color: Color32,
    base_width: f32,
    settle_delay_ms: u64,

    // Async cluster beautifier, AI context receiver & history
    worker: AsyncClusterWorker,
    ai_rx: Option<Receiver<AiRecognitionResult>>,
    context_ai_enabled: bool,
    history: HistoryStack,
    transcript: Vec<String>,
    status_toast: Option<(String, Instant)>,
}

impl CaligraphApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let ai_bridge = spawn_unix_socket_bridge("/tmp/caligraph-ai.sock");
        let ai_rx = Some(ai_bridge.rx.clone());
        let settle_delay_ms = 1500;
        let worker = AsyncClusterWorker::spawn(settle_delay_ms, Some(ai_bridge));

        Self {
            start_instant: Instant::now(),
            strokes: Vec::new(),
            stroke_index: HashMap::new(),
            next_stroke_id: 1,
            active_points: Vec::with_capacity(256),
            is_drawing: false,
            shape_drag: None,
            selected_ids: Vec::new(),
            select_marquee: None,
            move_drag: None,
            erased_in_gesture: Vec::new(),
            is_erasing: false,
            filter: StylusOneEuroFilter::new(1.3, 0.035),
            pressure_est: VelocityPressureEstimator::new(),
            pan: Vec2::ZERO,
            zoom: 1.0,
            mode: DrawMode::Calligraphy,
            active_tool: ActiveTool::Pen,
            strength: BeautifyStrength::Medium,
            background: CanvasBackground::DarkMode,
            ink_color: Color32::from_rgb(244, 244, 245),
            highlighter_color: Color32::from_rgb(250, 204, 21),
            base_width: 3.2,
            settle_delay_ms,
            worker,
            ai_rx,
            context_ai_enabled: true,
            history: HistoryStack::default(),
            transcript: Vec::new(),
            status_toast: None,
        }
    }

    fn world_to_screen(&self, wx: f64, wy: f64, rect_center: Pos2) -> Pos2 {
        Pos2::new(
            rect_center.x + (wx as f32 * self.zoom) + self.pan.x,
            rect_center.y + (wy as f32 * self.zoom) + self.pan.y,
        )
    }

    fn compute_page_ref_x_height(&self, exclude_ids: Option<&HashSet<StrokeId>>) -> Option<f64> {
        let all_calligraphy: Vec<(&[StrokePoint], Option<StrokeSemanticHint>)> = self
            .strokes
            .iter()
            .filter(|s| !s.deleted && s.mode == DrawMode::Calligraphy && s.tool == StrokeTool::Pen)
            .map(|s| {
                let pts = if s.raw_points.len() >= 2 {
                    s.raw_points.as_slice()
                } else {
                    s.display_points.as_slice()
                };
                (pts, s.semantic_hint)
            })
            .collect();

        if let Some(ex) = exclude_ids {
            let others: Vec<(&[StrokePoint], Option<StrokeSemanticHint>)> = self
                .strokes
                .iter()
                .filter(|s| {
                    !s.deleted
                        && s.mode == DrawMode::Calligraphy
                        && s.tool == StrokeTool::Pen
                        && !ex.contains(&s.id)
                })
                .map(|s| {
                    let pts = if s.raw_points.len() >= 2 {
                        s.raw_points.as_slice()
                    } else {
                        s.display_points.as_slice()
                    };
                    (pts, s.semantic_hint)
                })
                .collect();
            if others.len() >= 3 {
                return estimate_reference_x_height(&others);
            }
        }
        if all_calligraphy.len() < 3 {
            None
        } else {
            estimate_reference_x_height(&all_calligraphy)
        }
    }

    fn screen_to_world(&self, sp: Pos2, rect_center: Pos2) -> (f64, f64) {
        (
            ((sp.x - rect_center.x - self.pan.x) / self.zoom) as f64,
            ((sp.y - rect_center.y - self.pan.y) / self.zoom) as f64,
        )
    }

    fn drain_worker_events(&mut self) {
        while let Ok(evt) = self.worker.rx.try_recv() {
            let mut changes = Vec::new();
            for (id, new_pts) in evt.stroke_updates {
                if new_pts.is_empty() {
                    continue;
                }
                if let Some(&idx) = self.stroke_index.get(&id) {
                    let s = &mut self.strokes[idx];
                    if !s.deleted && s.mode == DrawMode::Calligraphy && s.tool == StrokeTool::Pen {
                        changes.push((id, s.raw_points.clone(), new_pts.clone()));
                        s.display_points = new_pts;
                        s.is_beautified = true;
                        s.cluster_id = Some(evt.cluster_id);
                    }
                }
            }
            if !changes.is_empty() {
                self.history.push(HistoryAction::BeautifyCluster { changes });
                if !evt.recognized.trim().is_empty() {
                    self.transcript.push(evt.recognized);
                    if self.transcript.len() > 120 {
                        let excess = self.transcript.len() - 120;
                        self.transcript.drain(0..excess);
                    }
                }
            }
        }

        if self.context_ai_enabled {
            if let Some(ref rx) = self.ai_rx {
                while let Ok(res) = rx.try_recv() {
                    if res.stroke_corrections.is_empty() {
                        continue;
                    }
                    let hints: Vec<StrokeSemanticHint> =
                        res.stroke_corrections.iter().map(StrokeSemanticHint::from).collect();
                    let mut group = Vec::new();
                    for hint in &hints {
                        if let Some(&idx) = self.stroke_index.get(&hint.id) {
                            let s = &mut self.strokes[idx];
                            if !s.deleted && s.mode == DrawMode::Calligraphy && s.tool == StrokeTool::Pen {
                                s.semantic_hint = Some(*hint);
                                group.push((s.id, s.raw_points.clone()));
                            }
                        }
                    }
                    if !group.is_empty() {
                        let ex: HashSet<StrokeId> = group.iter().map(|(id, _)| *id).collect();
                        let ref_x_h = self.compute_page_ref_x_height(Some(&ex));
                        for (id, new_pts) in beautify_cluster_with_context(
                            &group,
                            self.strength,
                            &hints,
                            ref_x_h,
                        ) {
                            if let Some(&idx) = self.stroke_index.get(&id) {
                                self.strokes[idx].display_points = new_pts;
                                self.strokes[idx].is_beautified = true;
                            }
                        }
                        if let Some(txt) = res.recognized_text {
                            if !txt.trim().is_empty() {
                                self.transcript.push(txt.clone());
                                if self.transcript.len() > 120 {
                                    let excess = self.transcript.len() - 120;
                                    self.transcript.drain(0..excess);
                                }
                            }
                            self.status_toast =
                                Some((format!("Contesto: \"{txt}\""), Instant::now()));
                        }
                    }
                }
            }
        }
    }

    fn set_background(&mut self, next_bg: CanvasBackground) {
        let was_dark = self.background == CanvasBackground::DarkMode;
        let will_be_dark = next_bg == CanvasBackground::DarkMode;
        self.background = next_bg;

        if was_dark != will_be_dark {
            let dark_ink = Color32::from_rgb(244, 244, 245);
            let light_ink = Color32::from_rgb(24, 24, 27);
            let dark_amber = Color32::from_rgb(245, 158, 11);
            let light_amber = Color32::from_rgb(180, 83, 9);

            if will_be_dark && self.ink_color == light_ink {
                self.ink_color = dark_ink;
            } else if !will_be_dark && self.ink_color == dark_ink {
                self.ink_color = light_ink;
            }

            for s in &mut self.strokes {
                if s.tool == StrokeTool::Highlighter {
                    continue;
                }
                if !will_be_dark && s.color == dark_ink {
                    s.color = light_ink;
                } else if will_be_dark && s.color == light_ink {
                    s.color = dark_ink;
                } else if !will_be_dark && s.color == dark_amber {
                    s.color = light_amber;
                } else if will_be_dark && s.color == light_amber {
                    s.color = dark_amber;
                }
            }
        }
    }

    fn set_strength(&mut self, strength: BeautifyStrength) {
        self.strength = strength;
        self.worker.set_strength(strength);

        // Live-recompute already beautified clusters so changing Debole/Medio/Forte shows immediately
        let mut by_cluster: HashMap<ClusterId, (Vec<(StrokeId, Vec<StrokePoint>)>, Vec<StrokeSemanticHint>)> =
            HashMap::new();
        for s in &self.strokes {
            if !s.deleted && s.is_beautified && s.mode == DrawMode::Calligraphy && s.tool == StrokeTool::Pen {
                let cid = s.cluster_id.unwrap_or(0);
                let entry = by_cluster.entry(cid).or_default();
                entry.0.push((s.id, s.raw_points.clone()));
                if let Some(h) = s.semantic_hint {
                    entry.1.push(h);
                }
            }
        }
        let page_ref = self.compute_page_ref_x_height(None);
        self.worker.set_reference_x_height(page_ref);
        for (_, (group, hints)) in by_cluster {
            for (id, new_pts) in beautify_cluster_with_context(&group, strength, &hints, page_ref) {
                if let Some(&idx) = self.stroke_index.get(&id) {
                    self.strokes[idx].display_points = new_pts;
                }
            }
        }
    }

    fn clear_canvas(&mut self) {
        for s in &self.strokes {
            self.worker.cancel_stroke(s.id);
        }
        self.strokes.clear();
        self.stroke_index.clear();
        self.selected_ids.clear();
        self.history = HistoryStack::default();
        self.transcript.clear();
        self.worker.set_reference_x_height(None);
    }

    fn undo(&mut self) {
        let Some(action) = self.history.pop_undo() else {
            return;
        };
        match action {
            HistoryAction::AddStroke { id } => {
                self.worker.cancel_stroke(id);
                if let Some(&idx) = self.stroke_index.get(&id) {
                    self.strokes[idx].deleted = true;
                }
            }
            HistoryAction::DeleteStrokes { ids } => {
                for id in ids {
                    if let Some(&idx) = self.stroke_index.get(&id) {
                        self.strokes[idx].deleted = false;
                    }
                }
            }
            HistoryAction::MoveStrokes { ids, dx, dy } => {
                for id in ids {
                    if let Some(&idx) = self.stroke_index.get(&id) {
                        for p in &mut self.strokes[idx].raw_points {
                            p.x -= dx;
                            p.y -= dy;
                        }
                        for p in &mut self.strokes[idx].display_points {
                            p.x -= dx;
                            p.y -= dy;
                        }
                    }
                }
            }
            HistoryAction::BeautifyCluster { changes } => {
                for (id, raw_pts, _) in changes {
                    if let Some(&idx) = self.stroke_index.get(&id) {
                        self.strokes[idx].display_points = raw_pts;
                        self.strokes[idx].is_beautified = false;
                    }
                }
            }
        }
    }

    fn redo(&mut self) {
        let Some(action) = self.history.pop_redo() else {
            return;
        };
        match action {
            HistoryAction::AddStroke { id } => {
                if let Some(&idx) = self.stroke_index.get(&id) {
                    self.strokes[idx].deleted = false;
                }
            }
            HistoryAction::DeleteStrokes { ids } => {
                for id in ids {
                    self.worker.cancel_stroke(id);
                    if let Some(&idx) = self.stroke_index.get(&id) {
                        self.strokes[idx].deleted = true;
                    }
                }
            }
            HistoryAction::MoveStrokes { ids, dx, dy } => {
                for id in ids {
                    if let Some(&idx) = self.stroke_index.get(&id) {
                        for p in &mut self.strokes[idx].raw_points {
                            p.x += dx;
                            p.y += dy;
                        }
                        for p in &mut self.strokes[idx].display_points {
                            p.x += dx;
                            p.y += dy;
                        }
                    }
                }
            }
            HistoryAction::BeautifyCluster { changes } => {
                for (id, _, beautified_pts) in changes {
                    if let Some(&idx) = self.stroke_index.get(&id) {
                        self.strokes[idx].display_points = beautified_pts;
                        self.strokes[idx].is_beautified = true;
                    }
                }
            }
        }
    }

    fn commit_stroke(
        &mut self,
        points: Vec<StrokePoint>,
        mode: DrawMode,
        tool: StrokeTool,
        color: Color32,
        base_width: f32,
    ) {
        if points.len() < 2 {
            return;
        }
        let id = self.next_stroke_id;
        self.next_stroke_id += 1;
        let stroke = CanvasStroke {
            id,
            mode,
            tool,
            color,
            base_width,
            raw_points: points.clone(),
            display_points: points.clone(),
            is_beautified: false,
            cluster_id: None,
            semantic_hint: None,
            deleted: false,
        };
        let idx = self.strokes.len();
        self.strokes.push(stroke);
        self.stroke_index.insert(id, idx);
        self.history.push(HistoryAction::AddStroke { id });

        if mode == DrawMode::Calligraphy && tool == StrokeTool::Pen {
            let mut ex = HashSet::new();
            ex.insert(id);
            let page_ref = self.compute_page_ref_x_height(Some(&ex));
            self.worker.set_reference_x_height(page_ref);
            self.worker.submit_stroke(id, points);
        }
    }

    fn build_shape_points(&self, x0: f64, y0: f64, x1: f64, y1: f64, t_s: f64) -> Vec<StrokePoint> {
        match self.active_tool {
            ActiveTool::Line => build_line_points(x0, y0, x1, y1, t_s),
            ActiveTool::Arrow => build_arrow_points(x0, y0, x1, y1, t_s),
            ActiveTool::Rectangle => build_rect_points(x0, y0, x1, y1, t_s),
            ActiveTool::Ellipse => build_ellipse_points(x0, y0, x1, y1, t_s),
            _ => Vec::new(),
        }
    }

    fn erase_at(&mut self, wx: f64, wy: f64) {
        let threshold = (14.0 / self.zoom as f64).max(6.0);
        for s in &mut self.strokes {
            if s.deleted {
                continue;
            }
            if hit_test_stroke(&s.display_points, wx, wy, threshold) {
                s.deleted = true;
                self.worker.cancel_stroke(s.id);
                self.erased_in_gesture.push(s.id);
            }
        }
    }

    fn render_stroke_color(tool: StrokeTool, color: Color32) -> Color32 {
        match tool {
            StrokeTool::Pen => color,
            StrokeTool::Highlighter => {
                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 102)
            }
        }
    }

    fn render_stroke_width(tool: StrokeTool, base_width: f32) -> f32 {
        match tool {
            StrokeTool::Pen => base_width,
            StrokeTool::Highlighter => base_width * 3.8,
        }
    }

    fn open_xopp(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Xournal++", &["xopp", "xoj"])
            .pick_file()
        {
            if let Ok(bytes) = fs::read(&path) {
                if let Ok(doc) = import_xopp_gzip(&bytes) {
                    self.clear_canvas();
                    self.set_background(doc.background);
                    for s in doc.strokes {
                        let [r, g, b] = Self::parse_hex_rgb(&s.color_hex);
                        let color = Color32::from_rgb(r, g, b);
                        let id = self.next_stroke_id;
                        self.next_stroke_id += 1;
                        let idx = self.strokes.len();
                        self.strokes.push(CanvasStroke {
                            id,
                            mode: DrawMode::Freehand,
                            tool: s.tool,
                            color,
                            base_width: s.base_width,
                            raw_points: s.points.clone(),
                            display_points: s.points,
                            is_beautified: false,
                            cluster_id: None,
                            semantic_hint: None,
                            deleted: false,
                        });
                        self.stroke_index.insert(id, idx);
                    }
                    self.status_toast = Some((
                        format!("Aperto: {}", path.display()),
                        Instant::now(),
                    ));
                }
            }
        }
    }

    fn parse_hex_rgb(hex: &str) -> [u8; 3] {
        let clean = hex.trim_start_matches('#');
        if clean.len() >= 6 {
            let r = u8::from_str_radix(&clean[0..2], 16).unwrap_or(24);
            let g = u8::from_str_radix(&clean[2..4], 16).unwrap_or(24);
            let b = u8::from_str_radix(&clean[4..6], 16).unwrap_or(27);
            return [r, g, b];
        }
        [24, 24, 27]
    }

    fn delete_selection(&mut self) {
        if self.selected_ids.is_empty() {
            return;
        }
        let ids = std::mem::take(&mut self.selected_ids);
        for &id in &ids {
            self.worker.cancel_stroke(id);
            if let Some(&idx) = self.stroke_index.get(&id) {
                self.strokes[idx].deleted = true;
            }
        }
        self.history.push(HistoryAction::DeleteStrokes { ids });
    }

    fn selection_bounds(&self) -> Option<[f64; 4]> {
        if self.selected_ids.is_empty() {
            return None;
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &id in &self.selected_ids {
            if let Some(&idx) = self.stroke_index.get(&id) {
                let s = &self.strokes[idx];
                if s.deleted {
                    continue;
                }
                for p in &s.display_points {
                    min_x = min_x.min(p.x);
                    min_y = min_y.min(p.y);
                    max_x = max_x.max(p.x);
                    max_y = max_y.max(p.y);
                }
            }
        }
        if min_x.is_finite() {
            Some([min_x, min_y, max_x, max_y])
        } else {
            None
        }
    }

    fn export_xopp(&mut self) {
        let export_strokes: Vec<ExportStroke> = self
            .strokes
            .iter()
            .filter(|s| !s.deleted)
            .map(|s| ExportStroke {
                tool: s.tool,
                color_hex: format!("#{:02x}{:02x}{:02x}", s.color.r(), s.color.g(), s.color.b()),
                base_width: s.base_width,
                points: s.display_points.clone(),
            })
            .collect();

        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("appunti.xopp")
            .add_filter("Xournal++", &["xopp"])
            .save_file()
        {
            if let Ok(bytes) = encode_xopp_gzip(&export_strokes, self.background) {
                let _ = fs::write(&path, bytes);
                self.status_toast = Some((
                    format!("Esportato: {}", path.display()),
                    Instant::now(),
                ));
            }
        }
    }
}

impl eframe::App for CaligraphApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_worker_events();

        // Keep repainting smoothly while async cluster timer may fire
        ctx.request_repaint_after(std::time::Duration::from_millis(16));

        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("caligraph-rs");
                ui.separator();

                if ui
                    .selectable_label(self.mode == DrawMode::Calligraphy, "Calligrafia")
                    .clicked()
                {
                    self.mode = DrawMode::Calligraphy;
                }
                if ui
                    .selectable_label(self.mode == DrawMode::Freehand, "Disegno Libero")
                    .clicked()
                {
                    self.mode = DrawMode::Freehand;
                }

                ui.separator();
                ui.label("Forza AI:");
                for (level, label) in [
                    (BeautifyStrength::Weak, "Debole"),
                    (BeautifyStrength::Medium, "Medio"),
                    (BeautifyStrength::Strong, "Forte"),
                ] {
                    if ui.selectable_label(self.strength == level, label).clicked() {
                        self.set_strength(level);
                    }
                }
                ui.checkbox(&mut self.context_ai_enabled, "Contesto AI");

                ui.separator();
                if ui
                    .add_enabled(self.history.can_undo(), egui::Button::new("Annulla"))
                    .clicked()
                {
                    self.undo();
                }
                if ui
                    .add_enabled(self.history.can_redo(), egui::Button::new("Ripristina"))
                    .clicked()
                {
                    self.redo();
                }

                ui.separator();
                ui.label("Cluster:");
                if ui
                    .add(egui::Slider::new(&mut self.settle_delay_ms, 500..=3500).suffix(" ms"))
                    .changed()
                {
                    self.worker.set_settle_delay_ms(self.settle_delay_ms);
                }

                ui.separator();
                for (label, w) in [("S", 2.3_f32), ("M", 3.2_f32), ("L", 4.5_f32)] {
                    if ui
                        .selectable_label((self.base_width - w).abs() < 0.05, label)
                        .clicked()
                    {
                        self.base_width = w;
                    }
                }

                ui.separator();
                if ui
                    .selectable_label(self.background == CanvasBackground::DarkMode, "Dark")
                    .clicked()
                {
                    self.set_background(CanvasBackground::DarkMode);
                }
                if ui
                    .selectable_label(self.background == CanvasBackground::WhitePaper, "Carta")
                    .clicked()
                {
                    self.set_background(CanvasBackground::WhitePaper);
                }
                if ui
                    .selectable_label(self.background == CanvasBackground::DottedGrid, "Punti")
                    .clicked()
                {
                    self.set_background(CanvasBackground::DottedGrid);
                }
                if ui
                    .selectable_label(self.background == CanvasBackground::LinedPaper, "Righe")
                    .clicked()
                {
                    self.set_background(CanvasBackground::LinedPaper);
                }
                if ui
                    .selectable_label(self.background == CanvasBackground::GraphGrid, "Quadri")
                    .clicked()
                {
                    self.set_background(CanvasBackground::GraphGrid);
                }

                ui.separator();
                if ui.button("Pulisci").clicked() {
                    self.clear_canvas();
                }
                if ui.button("Apri .xopp").clicked() {
                    self.open_xopp();
                }
                if ui.button("Esporta .xopp").clicked() {
                    self.export_xopp();
                }

                let active_count = self.strokes.iter().filter(|s| !s.deleted).count();
                let beautified_count = self
                    .strokes
                    .iter()
                    .filter(|s| !s.deleted && s.is_beautified)
                    .count();
                ui.separator();
                ui.label(format!("{active_count} tratti · {beautified_count} calligrafici"));

                if let Some((ref msg, at)) = self.status_toast {
                    if at.elapsed().as_secs_f32() < 3.5 {
                        ui.label(msg);
                    }
                }
            });
        });

        egui::SidePanel::left("xournal_tools")
            .resizable(false)
            .exact_width(116.0)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.label("Strumenti");
                ui.separator();
                for (tool, label) in [
                    (ActiveTool::Pen, "Penna"),
                    (ActiveTool::Highlighter, "Evidenziatore"),
                    (ActiveTool::Eraser, "Gomma"),
                    (ActiveTool::Select, "Selezione"),
                    (ActiveTool::Line, "Linea"),
                    (ActiveTool::Arrow, "Freccia"),
                    (ActiveTool::Rectangle, "Rettangolo"),
                    (ActiveTool::Ellipse, "Cerchio"),
                    (ActiveTool::Pan, "Sposta"),
                ] {
                    if ui
                        .selectable_label(self.active_tool == tool, label)
                        .clicked()
                    {
                        self.active_tool = tool;
                        if tool != ActiveTool::Select {
                            self.selected_ids.clear();
                        }
                    }
                }
                if !self.selected_ids.is_empty() {
                    ui.add_space(6.0);
                    if ui.button("Elimina sel.").clicked() {
                        self.delete_selection();
                    }
                }

                ui.add_space(8.0);
                ui.separator();
                ui.label("Inchiostro");
                let ink_palette = if self.background == CanvasBackground::DarkMode {
                    [
                        ("Bianco", Color32::from_rgb(244, 244, 245)),
                        ("Ambra", Color32::from_rgb(245, 158, 11)),
                        ("Blu", Color32::from_rgb(56, 189, 248)),
                        ("Smeraldo", Color32::from_rgb(52, 211, 153)),
                    ]
                } else {
                    [
                        ("Nero", Color32::from_rgb(24, 24, 27)),
                        ("Ambra", Color32::from_rgb(180, 83, 9)),
                        ("Blu", Color32::from_rgb(37, 99, 235)),
                        ("Verde", Color32::from_rgb(5, 150, 105)),
                    ]
                };
                for (name, c) in ink_palette {
                    if ui.selectable_label(self.ink_color == c, name).clicked() {
                        self.ink_color = c;
                    }
                }

                if self.active_tool == ActiveTool::Highlighter {
                    ui.add_space(6.0);
                    ui.separator();
                    ui.label("Evidenz.");
                    for (name, c) in [
                        ("Giallo", Color32::from_rgb(250, 204, 21)),
                        ("Ciano", Color32::from_rgb(56, 189, 248)),
                        ("Rosa", Color32::from_rgb(244, 114, 182)),
                    ] {
                        if ui
                            .selectable_label(self.highlighter_color == c, name)
                            .clicked()
                        {
                            self.highlighter_color = c;
                        }
                    }
                }
            });

        egui::SidePanel::right("transcript_panel")
            .resizable(true)
            .default_width(260.0)
            .min_width(170.0)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.strong("Testo riconosciuto");
                    if !self.transcript.is_empty() && ui.button("Copia").clicked() {
                        ui.ctx().copy_text(self.transcript.join("\n"));
                    }
                });
                ui.separator();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    if self.transcript.is_empty() {
                        ui.weak("Scrivi con mouse o tavoletta: il testo riconosciuto compare qui.");
                    } else {
                        for line in &self.transcript {
                            ui.label(line);
                        }
                    }
                });
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::none())
            .show(ctx, |ui| {
                let (rect, response) =
                    ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
                let painter = ui.painter_at(rect);

                let bg_fill = match self.background {
                    CanvasBackground::DarkMode => Color32::from_rgb(13, 15, 20),
                    CanvasBackground::WhitePaper | CanvasBackground::LinedPaper => {
                        Color32::from_rgb(250, 249, 245)
                    }
                    CanvasBackground::DottedGrid | CanvasBackground::GraphGrid => {
                        Color32::from_rgb(252, 251, 247)
                    }
                };
                painter.rect_filled(rect, 0.0, bg_fill);

                // Dotted / Lined / Graph Xournal++ backgrounds
                match self.background {
                    CanvasBackground::DottedGrid => {
                        let step = (28.0 * self.zoom).max(10.0);
                        let ox = (rect.center().x + self.pan.x).rem_euclid(step);
                        let oy = (rect.center().y + self.pan.y).rem_euclid(step);
                        let dot_color = Color32::from_rgba_unmultiplied(120, 120, 130, 90);
                        let mut x = rect.left() + ox;
                        while x < rect.right() {
                            let mut y = rect.top() + oy;
                            while y < rect.bottom() {
                                painter.circle_filled(Pos2::new(x, y), 1.1, dot_color);
                                y += step;
                            }
                            x += step;
                        }
                    }
                    CanvasBackground::LinedPaper => {
                        let step = (34.0 * self.zoom).max(12.0);
                        let oy = (rect.center().y + self.pan.y).rem_euclid(step);
                        let line_color = Color32::from_rgba_unmultiplied(59, 130, 246, 42);
                        let mut y = rect.top() + oy;
                        while y < rect.bottom() {
                            painter.line_segment(
                                [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                                (1.0, line_color),
                            );
                            y += step;
                        }
                    }
                    CanvasBackground::GraphGrid => {
                        let step = (28.0 * self.zoom).max(10.0);
                        let ox = (rect.center().x + self.pan.x).rem_euclid(step);
                        let oy = (rect.center().y + self.pan.y).rem_euclid(step);
                        let grid_color = Color32::from_rgba_unmultiplied(100, 116, 139, 44);
                        let mut x = rect.left() + ox;
                        while x < rect.right() {
                            painter.line_segment(
                                [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                                (1.0, grid_color),
                            );
                            x += step;
                        }
                        let mut y = rect.top() + oy;
                        while y < rect.bottom() {
                            painter.line_segment(
                                [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                                (1.0, grid_color),
                            );
                            y += step;
                        }
                    }
                    _ => {}
                }

                // Pan via middle/secondary drag, or primary drag when Pan tool is selected
                if response.dragged_by(egui::PointerButton::Middle)
                    || response.dragged_by(egui::PointerButton::Secondary)
                    || (self.active_tool == ActiveTool::Pan
                        && response.dragged_by(egui::PointerButton::Primary))
                {
                    self.pan += response.drag_delta();
                }

                let pointer_pos = ui.input(|i| i.pointer.interact_pos());
                let touch_down = ui.input(|i| {
                    i.events.iter().any(|ev| {
                        matches!(
                            ev,
                            egui::Event::Touch {
                                phase: egui::TouchPhase::Start | egui::TouchPhase::Move,
                                ..
                            }
                        )
                    })
                });
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > 0.01 && response.hovered() {
                    let prev_zoom = self.zoom;
                    let factor = (1.0 + scroll * 0.0015).clamp(0.85, 1.15);
                    let next_zoom = (prev_zoom * factor).clamp(0.25, 4.0);
                    let anchor = pointer_pos.unwrap_or(rect.center()) - rect.center();
                    let scale = next_zoom / prev_zoom;
                    self.pan = anchor - (anchor - self.pan) * scale;
                    self.zoom = next_zoom;
                }

                // Stylus / primary pointer capture (collect all PointerMoved samples per frame)
                let (primary_down, native_pressure, moved_positions) = ui.input(|i| {
                    let down = i.pointer.primary_down();
                    let mut force = None;
                    let mut moves = Vec::new();
                    for ev in &i.events {
                        match ev {
                            egui::Event::Touch { force: f, .. } => {
                                if f.is_some() {
                                    force = *f;
                                }
                            }
                            egui::Event::PointerMoved(pos) => moves.push(*pos),
                            _ => {}
                        }
                    }
                    (down, force, moves)
                });

                let pointer_on_canvas = pointer_pos.is_some_and(|p| rect.contains(p));
                if (primary_down || touch_down)
                    && (response.hovered() || response.contains_pointer() || pointer_on_canvas || self.is_drawing)
                {
                    let samples: Vec<Pos2> = if !moved_positions.is_empty() {
                        moved_positions
                    } else if let Some(sp) = pointer_pos {
                        vec![sp]
                    } else {
                        Vec::new()
                    };

                    if !samples.is_empty() && !self.is_drawing
                        && matches!(self.active_tool, ActiveTool::Pen | ActiveTool::Highlighter)
                    {
                        self.is_drawing = true;
                        self.worker.notify_activity();
                        self.active_points.clear();
                        self.filter.reset();
                        self.pressure_est.reset();
                    } else if self.is_drawing {
                        self.worker.notify_activity();
                    }

                    for (s_idx, sp) in samples.iter().enumerate() {
                        let (wx, wy) = self.screen_to_world(*sp, rect.center());
                        let base_t = self.start_instant.elapsed().as_secs_f64();
                        let t_s = base_t + (s_idx as f64) * 0.0015;

                        match self.active_tool {
                            ActiveTool::Pen | ActiveTool::Highlighter => {
                                if let Some(last) = self.active_points.last() {
                                    if (wx - last.x).hypot(wy - last.y) < 0.75 {
                                        continue;
                                    }
                                }
                                let prev = self.active_points.last().copied();
                                let (raw_p, _) = self
                                    .pressure_est
                                    .resolve_pressure(native_pressure, prev, wx, wy, t_s);
                                let (fx, fy, fp) =
                                    self.filter.filter_sample(wx, wy, raw_p as f64, t_s);
                                if let Some(last) = self.active_points.last() {
                                    if (fx - last.x).hypot(fy - last.y) < 0.55 {
                                        continue;
                                    }
                                }
                                self.active_points.push(StrokePoint {
                                    x: fx,
                                    y: fy,
                                    pressure: fp as f32,
                                    t_s,
                                });
                            }
                            ActiveTool::Eraser => {
                                self.is_erasing = true;
                                self.erase_at(wx, wy);
                            }
                            ActiveTool::Select => {
                                if let Some((lx, ly, tdx, tdy)) = self.move_drag {
                                    let dx = wx - lx;
                                    let dy = wy - ly;
                                    if dx.abs() > 0.01 || dy.abs() > 0.01 {
                                        for &sid in &self.selected_ids {
                                            if let Some(&idx) = self.stroke_index.get(&sid) {
                                                for p in &mut self.strokes[idx].raw_points {
                                                    p.x += dx;
                                                    p.y += dy;
                                                }
                                                for p in &mut self.strokes[idx].display_points {
                                                    p.x += dx;
                                                    p.y += dy;
                                                }
                                            }
                                        }
                                    }
                                    self.move_drag = Some((wx, wy, tdx + dx, tdy + dy));
                                } else if let Some((mx0, my0, _, _)) = self.select_marquee {
                                    self.select_marquee = Some((mx0, my0, wx, wy));
                                } else if let Some([b0, b1, b2, b3]) = self.selection_bounds() {
                                    let pad = 12.0 / self.zoom as f64;
                                    if wx >= b0 - pad && wx <= b2 + pad && wy >= b1 - pad && wy <= b3 + pad {
                                        self.move_drag = Some((wx, wy, 0.0, 0.0));
                                    } else {
                                        self.select_marquee = Some((wx, wy, wx, wy));
                                    }
                                } else {
                                    self.select_marquee = Some((wx, wy, wx, wy));
                                }
                            }
                            ActiveTool::Line
                            | ActiveTool::Arrow
                            | ActiveTool::Rectangle
                            | ActiveTool::Ellipse => {
                                if let Some((sx, sy, _, _)) = self.shape_drag {
                                    self.shape_drag = Some((sx, sy, wx, wy));
                                } else {
                                    self.shape_drag = Some((wx, wy, wx, wy));
                                }
                            }
                            ActiveTool::Pan => {}
                        }
                    }
                } else {
                    if self.is_drawing {
                        self.is_drawing = false;
                        let pts = std::mem::take(&mut self.active_points);
                        let is_hl = self.active_tool == ActiveTool::Highlighter;
                        let tool = if is_hl {
                            StrokeTool::Highlighter
                        } else {
                            StrokeTool::Pen
                        };
                        let mode = if is_hl {
                            DrawMode::Freehand
                        } else {
                            self.mode
                        };
                        let color = if is_hl {
                            self.highlighter_color
                        } else {
                            self.ink_color
                        };
                        self.commit_stroke(pts, mode, tool, color, self.base_width);
                    }

                    if let Some((_, _, dx, dy)) = self.move_drag.take() {
                        if dx.hypot(dy) > 0.5 && !self.selected_ids.is_empty() {
                            for &sid in &self.selected_ids {
                                self.worker.cancel_stroke(sid);
                            }
                            for &sid in &self.selected_ids {
                                if let Some(&idx) = self.stroke_index.get(&sid) {
                                    let s = &self.strokes[idx];
                                    if !s.deleted
                                        && s.mode == DrawMode::Calligraphy
                                        && s.tool == StrokeTool::Pen
                                    {
                                        self.worker.submit_stroke(sid, s.raw_points.clone());
                                    }
                                }
                            }
                            self.history.push(HistoryAction::MoveStrokes {
                                ids: self.selected_ids.clone(),
                                dx,
                                dy,
                            });
                        }
                    }

                    if let Some((x0, y0, x1, y1)) = self.select_marquee.take() {
                        let rx0 = x0.min(x1);
                        let ry0 = y0.min(y1);
                        let rx1 = x0.max(x1);
                        let ry1 = y0.max(y1);
                        if (x1 - x0).hypot(y1 - y0) < 6.0 {
                            let thresh = (14.0 / self.zoom as f64).max(6.0);
                            self.selected_ids = self
                                .strokes
                                .iter()
                                .rev()
                                .find(|s| !s.deleted && hit_test_stroke(&s.display_points, x0, y0, thresh))
                                .map(|s| vec![s.id])
                                .unwrap_or_default();
                        } else {
                            self.selected_ids = self
                                .strokes
                                .iter()
                                .filter(|s| {
                                    if s.deleted || s.display_points.is_empty() {
                                        return false;
                                    }
                                    let mut bx0 = f64::INFINITY;
                                    let mut by0 = f64::INFINITY;
                                    let mut bx1 = f64::NEG_INFINITY;
                                    let mut by1 = f64::NEG_INFINITY;
                                    for p in &s.display_points {
                                        bx0 = bx0.min(p.x);
                                        by0 = by0.min(p.y);
                                        bx1 = bx1.max(p.x);
                                        by1 = by1.max(p.y);
                                    }
                                    !(bx1 < rx0 || bx0 > rx1 || by1 < ry0 || by0 > ry1)
                                })
                                .map(|s| s.id)
                                .collect();
                        }
                    }

                    if let Some((x0, y0, x1, y1)) = self.shape_drag.take() {
                        if (x1 - x0).hypot(y1 - y0) > 4.0 {
                            let t_s = self.start_instant.elapsed().as_secs_f64();
                            let pts = self.build_shape_points(x0, y0, x1, y1, t_s);
                            self.commit_stroke(
                                pts,
                                DrawMode::Freehand,
                                StrokeTool::Pen,
                                self.ink_color,
                                self.base_width,
                            );
                        }
                    }

                    if self.is_erasing {
                        self.is_erasing = false;
                        let erased = std::mem::take(&mut self.erased_in_gesture);
                        if !erased.is_empty() {
                            self.history.push(HistoryAction::DeleteStrokes { ids: erased });
                        }
                    }
                }

                // Render committed strokes as GPU triangulated ribbons (highlighters first)
                for highlight_pass in [true, false] {
                    for s in &self.strokes {
                        if s.deleted || (s.tool == StrokeTool::Highlighter) != highlight_pass {
                            continue;
                        }
                        let width = Self::render_stroke_width(s.tool, s.base_width);
                        let color = Self::render_stroke_color(s.tool, s.color);
                        let mesh = if highlight_pass {
                            build_highlighter_mesh(
                                &s.display_points,
                                width,
                                color,
                                self.zoom,
                                |x, y| self.world_to_screen(x, y, rect.center()),
                            )
                        } else {
                            build_ribbon_mesh(
                                &s.display_points,
                                width,
                                color,
                                self.zoom,
                                |x, y| self.world_to_screen(x, y, rect.center()),
                            )
                        };
                        painter.add(Shape::mesh(mesh));
                    }
                }

                // Render active freehand/calligraphy/highlighter stroke + 1-frame kinematic prediction
                if !self.active_points.is_empty() {
                    let is_hl = self.active_tool == ActiveTool::Highlighter;
                    let tool = if is_hl {
                        StrokeTool::Highlighter
                    } else {
                        StrokeTool::Pen
                    };
                    let color = if is_hl {
                        self.highlighter_color
                    } else {
                        self.ink_color
                    };
                    let mut preview = self.active_points.clone();
                    if !is_hl {
                        if let Some(pred) = predict_next_frame(&preview, 1.0 / 144.0) {
                            preview.push(pred);
                        }
                    }
                    let width = Self::render_stroke_width(tool, self.base_width);
                    let rcolor = Self::render_stroke_color(tool, color);
                    let mesh = if is_hl {
                        build_highlighter_mesh(
                            &preview,
                            width,
                            rcolor,
                            self.zoom,
                            |x, y| self.world_to_screen(x, y, rect.center()),
                        )
                    } else {
                        build_ribbon_mesh(
                            &preview,
                            width,
                            rcolor,
                            self.zoom,
                            |x, y| self.world_to_screen(x, y, rect.center()),
                        )
                    };
                    painter.add(Shape::mesh(mesh));
                }

                // Render live geometric shape preview
                if let Some((x0, y0, x1, y1)) = self.shape_drag {
                    if (x1 - x0).hypot(y1 - y0) > 2.0 {
                        let pts = self.build_shape_points(x0, y0, x1, y1, 0.0);
                        let mesh = build_ribbon_mesh(
                            &pts,
                            self.base_width,
                            self.ink_color,
                            self.zoom,
                            |x, y| self.world_to_screen(x, y, rect.center()),
                        );
                        painter.add(Shape::mesh(mesh));
                    }
                }

                // Render active selection bounding box & marquee
                if let Some([b0, b1, b2, b3]) = self.selection_bounds() {
                    let p0 = self.world_to_screen(b0, b1, rect.center());
                    let p1 = self.world_to_screen(b2, b3, rect.center());
                    let sel_rect = egui::Rect::from_min_max(p0, p1).expand(10.0);
                    painter.rect_stroke(
                        sel_rect,
                        4.0,
                        (1.5, Color32::from_rgb(245, 158, 11)),
                    );
                }
                if let Some((x0, y0, x1, y1)) = self.select_marquee {
                    let p0 = self.world_to_screen(x0.min(x1), y0.min(y1), rect.center());
                    let p1 = self.world_to_screen(x0.max(x1), y0.max(y1), rect.center());
                    let marq = egui::Rect::from_min_max(p0, p1);
                    painter.rect_filled(
                        marq,
                        2.0,
                        Color32::from_rgba_unmultiplied(56, 189, 248, 24),
                    );
                    painter.rect_stroke(
                        marq,
                        2.0,
                        (1.2, Color32::from_rgb(56, 189, 248)),
                    );
                }

                // Writing cursor crosshair / ring over canvas
                if response.hovered() || self.is_drawing {
                    match self.active_tool {
                        ActiveTool::Pen
                        | ActiveTool::Line
                        | ActiveTool::Arrow
                        | ActiveTool::Rectangle
                        | ActiveTool::Ellipse => {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::None);
                            if let Some(pos) = pointer_pos {
                                draw_crosshair(&painter, pos);
                                let r = (self.base_width * self.zoom * 1.6).clamp(3.0, 22.0);
                                painter.circle_stroke(
                                    pos,
                                    r,
                                    (1.2, Color32::from_rgba_unmultiplied(245, 158, 11, 210)),
                                );
                            }
                        }
                        ActiveTool::Highlighter => {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::None);
                            if let Some(pos) = pointer_pos {
                                draw_crosshair(&painter, pos);
                                let r = (Self::render_stroke_width(
                                    StrokeTool::Highlighter,
                                    self.base_width,
                                ) * self.zoom
                                    * 0.5)
                                    .max(5.0);
                                let c = Color32::from_rgba_unmultiplied(
                                    self.highlighter_color.r(),
                                    self.highlighter_color.g(),
                                    self.highlighter_color.b(),
                                    200,
                                );
                                painter.circle_stroke(pos, r, (1.5, c));
                            }
                        }
                        ActiveTool::Eraser => {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::None);
                            if let Some(pos) = pointer_pos {
                                painter.circle_stroke(
                                    pos,
                                    14.0,
                                    (1.5, Color32::from_rgb(248, 113, 113)),
                                );
                                painter.circle_filled(
                                    pos,
                                    1.8,
                                    Color32::from_rgb(248, 113, 113),
                                );
                            }
                        }
                        ActiveTool::Pan => {
                            ui.ctx().set_cursor_icon(if response.dragged() {
                                egui::CursorIcon::Grabbing
                            } else {
                                egui::CursorIcon::Grab
                            });
                        }
                        ActiveTool::Select => {}
                    }
                }
            });
    }
}

fn draw_crosshair(painter: &egui::Painter, pos: Pos2) {
    let arm = 9.0;
    let white = Color32::from_rgba_unmultiplied(255, 255, 255, 220);
    let dark = Color32::from_rgba_unmultiplied(20, 20, 24, 235);
    for (len, color, width) in [(arm, white, 3.0), (arm, dark, 1.1)] {
        painter.line_segment(
            [Pos2::new(pos.x - len, pos.y), Pos2::new(pos.x + len, pos.y)],
            (width, color),
        );
        painter.line_segment(
            [Pos2::new(pos.x, pos.y - len), Pos2::new(pos.x, pos.y + len)],
            (width, color),
        );
    }
}
