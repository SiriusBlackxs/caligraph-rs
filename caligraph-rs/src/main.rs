//! caligraph-rs entry point: configures eframe with wgpu backend on Linux Wayland/X11.

mod ai_bridge;
mod app;
mod calligraphy;
mod clustering;
mod filters;
mod glyphs;
mod history;
mod lexicon;
mod local_nn;
mod mesh;
mod prediction;
mod shapes;
mod xopp;

use app::CaligraphApp;
use eframe::Renderer;

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt::init();

    // winit has no Wayland tablet protocol (zwp_tablet_v2), so a pen tablet
    // sends no pointer events to a native Wayland window. XWayland delivers the
    // pen as a normal pointer, so prefer X11 when an X server is available.
    // Set CALIGRAPH_WAYLAND=1 to keep the native Wayland window.
    let keep_wayland = std::env::var("CALIGRAPH_WAYLAND").is_ok_and(|v| v == "1");
    let has_x11 = std::env::var("DISPLAY").is_ok_and(|v| !v.is_empty());
    if has_x11 && !keep_wayland {
        std::env::remove_var("WAYLAND_DISPLAY");
        std::env::remove_var("WAYLAND_SOCKET");
    }

    let native_options = eframe::NativeOptions {
        renderer: Renderer::Wgpu,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            present_mode: wgpu::PresentMode::AutoNoVsync, // 144Hz+ low-latency presentation
            ..Default::default()
        },
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("caligraph-rs — Freeform Calligraphic Canvas")
            .with_inner_size([1440.0, 900.0]),
        ..Default::default()
    };

    eframe::run_native(
        "caligraph-rs",
        native_options,
        Box::new(|cc| Ok(Box::new(CaligraphApp::new(cc)))),
    )
}
