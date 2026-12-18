# caligraph-rs

Applicazione desktop nativa in **Pure Rust** per Linux (Wayland/X11), progettata per prendere appunti su un foglio infinito a **144Hz+** trasformando in tempo reale la scrittura a mano in calligrafia fluida ed estetica, preservando posizione `(x, y)` e proporzioni originali.

## Architettura

- **Zero-GC & GPU Rendering (`eframe` + `wgpu` + `epaint`)**: Mesh triangolate a spessore variabile (ribbon) renderizzate direttamente su GPU.
- **Latenza Zero (`filters.rs`, `prediction.rs`)**:
  - **One Euro Filter (1€ Filter)** indipendente su `x`, `y` e pressione.
  - **Fallback Pressione Sintetica** basata su velocità quando il compositor Wayland non espone `pressure` nativa dal protocollo `zwp_tablet_v2`.
  - **Stroke Prediction cinematica** a 1 frame (`p + v*dt + 0.5*a*dt²`).
- **Clustering Asincrono (`clustering.rs`)**: Thread dedicato su `crossbeam-channel` che raggruppa tratti vicini nello spazio e nel tempo dopo un ritardo configurabile (default `600 ms`).
- **Riconoscimento Locale Int8 (`local_nn.rs` + `glyphs.rs` + `lexicon.rs`)**: Rete neurale locale quantizzata Int8 (`190 -> 160 -> 73` classi, ~44 KB incorporati senza dipendenze ONNX esterne) combinata con DTW zero-alloc e beam search lessicale.
- **Motore Calligrafico (`calligraphy.rs` + `kurbo`)**: Deskew locale leggero della baseline, normalizzazione proporzionale adattata agli outlier, morphing progressivo (`Debole`/`Medio`/`Forte`), curve di Bézier cubiche (`kurbo::CubicBez`) e modulazione pennino stilografico.
- **Bridge AI Modulare (`ai_bridge.rs`, `ai-daemon/gemini_socket_bridge.py`)**: Interfaccia asincrona non bloccante su Unix Domain Socket (`/tmp/caligraph-ai.sock`) con demone companion Python pronto per analisi contestuale Gemini.
- **Controlli Xournal++ & Compatibilità `.xopp` (`history.rs`, `shapes.rs`, `xopp.rs`)**:
  - Strumento **Selezione (`V`)**: selezione a lazo rettangolare o click, trascinamento di gruppo (`MoveStrokes`), eliminazione (`Delete`/`Backspace`), ricolorazione e abbellimento manuale.
  - Sfondi taccuino completi: `Dark`, `Carta`, `Punti`, **`Righe`** (`LinedPaper`) e **`Quadretti`** (`GraphGrid`).
  - Toggle rapido `Calligrafia` vs `Disegno Libero`, strumenti geometrici (`Linea`, `Freccia`, `Rettangolo`, `Cerchio`, `Evidenziatore` traslucido sotto inchiostro, `Gomma`), selettore intensità calligrafica (`Debole`, `Medio`, `Forte`), pannello testo riconosciuto e fallback automatico XWayland per tavolette grafiche.
  - `Undo / Redo` completo (ripristina tratto grezzo, spostamento, gomma).
  - **Import & Export nativo `.xopp`** (XML compresso GZIP compatibile con Xournal++).

## Compilazione su Linux (Wayland / X11)

```bash
cd rust-crate/caligraph-rs
cargo test
cargo run --release
```

### Avvio Demone AI Opzionale (Unix Socket)

```bash
GEMINI_API_KEY="la_tua_chiave" python3 rust-crate/caligraph-rs/ai-daemon/gemini_socket_bridge.py
```

