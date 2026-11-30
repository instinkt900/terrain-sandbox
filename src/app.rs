//! The application: owns the window and reacts to winit events.

use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use glam::Vec2;

use crate::camera::{Camera, CameraController};
use crate::editor::Editor;
use crate::editor::pick::pick_terrain;
use crate::editor::undo::Changed;
use crate::gpu::Gpu;
use crate::renderer::{RenderStats, Renderer};
use crate::shader::ShaderWatcher;
use crate::ui::{FrameStats, Overlay};
use crate::world::streaming::Streamer;
use crate::world::tiles::TileMap;
use crate::world::{TileCoord, World};

/// Top-level app. The window only exists after `resumed`, so state is optional.
pub struct App {
    /// The world, until `resumed` moves it into the state.
    world: Option<World>,
    state: Option<State>,
}

impl App {
    pub fn new(world: World) -> Self {
        Self {
            world: Some(world),
            state: None,
        }
    }
}

/// Everything that needs a window.
struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    renderer: Renderer,
    overlay: Overlay,
    shader_watcher: Option<ShaderWatcher>,
    camera: Camera,
    controller: CameraController,
    stats: FrameStats,
    render_stats: RenderStats,
    editor: Editor,
    /// Mouse position in pixels, if the mouse is in the window.
    cursor: Option<Vec2>,
    /// Left button held, and the press started in the world (not on a panel).
    editing: bool,
    /// Shift, Ctrl, Alt, Super: for shortcuts.
    modifiers: ModifiersState,
    world: World,
    tiles: TileMap,
    streamer: Streamer,
    /// Load tiles up to this many tiles away from the camera.
    load_radius: i32,
    last_frame: Instant,
}

impl State {
    async fn new(window: Arc<Window>, world: World) -> anyhow::Result<Self> {
        let instance = Gpu::create_instance();
        // The surface keeps its own Arc of the window, so it can be 'static.
        let surface = instance.create_surface(window.clone())?;
        let gpu = Gpu::new(instance, Some(&surface)).await?;

        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| anyhow::anyhow!("surface not supported by the adapter"))?;
        // Allow a second, non-sRGB view of the frame for egui.
        config.view_formats.push(config.format.remove_srgb_suffix());
        surface.configure(&gpu.device, &config);

        let horizon = world.horizon_heights()?;
        let renderer = Renderer::new(&gpu, config.format, config.width, config.height, horizon)?;
        let overlay = Overlay::new(&gpu, &window, config.format.remove_srgb_suffix());
        // Hot reload is a dev convenience: run without it if the watch fails.
        let shader_watcher = ShaderWatcher::new()
            .inspect_err(|e| log::warn!("shader hot reload off: {e}"))
            .ok();

        Ok(Self {
            window,
            surface,
            config,
            gpu,
            renderer,
            overlay,
            shader_watcher,
            camera: Camera::default(),
            controller: CameraController::default(),
            stats: FrameStats::default(),
            render_stats: RenderStats::default(),
            editor: Editor::default(),
            cursor: None,
            editing: false,
            modifiers: ModifiersState::empty(),
            streamer: Streamer::new(world.clone()),
            world,
            tiles: TileMap::default(),
            load_radius: 2,
            last_frame: Instant::now(),
        })
    }

    /// Save every tile with unsaved changes, now (not on the loader thread).
    fn save(&mut self) {
        for (coord, loaded) in self.tiles.tiles.iter_mut().filter(|(_, t)| t.unsaved) {
            match self.world.save_tile(*coord, &loaded.tile) {
                Ok(()) => loaded.unsaved = false,
                Err(e) => log::error!("saving {coord:?} failed: {e:#}"),
            }
        }
    }

    fn unsaved_count(&self) -> usize {
        self.tiles.tiles.values().filter(|t| t.unsaved).count()
    }

    /// Upload edits to the GPU.
    fn apply(&mut self, changes: &[(TileCoord, Changed)]) {
        self.renderer.apply_changes(&self.gpu, &self.tiles, changes);
    }

    /// Load the tiles around the camera and unload the far ones.
    fn stream_tiles(&mut self) {
        // At most one new tile per frame: each one is 256 vertex buffers and a 4 MB texture.
        let events =
            self.streamer
                .update(self.camera.position, self.load_radius, 1, &mut self.tiles);
        for coord in events.loaded {
            self.renderer.add_tile(&self.gpu, &self.tiles, coord);
        }
        for coord in events.unloaded {
            let edited = events
                .unloaded_edits
                .iter()
                .find(|(c, _)| *c == coord)
                .map(|(_, h)| h);
            self.renderer.remove_tile(&self.gpu, coord, edited);
        }
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return; // minimised
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.gpu.device, &self.config);
        self.renderer.resize(&self.gpu, size.width, size.height);
    }

    fn update(&mut self) {
        let now = Instant::now();
        let frame_time = now - self.last_frame;
        self.last_frame = now;
        self.stats.add(frame_time);

        let dt = frame_time.as_secs_f32().min(0.1); // clamp after a stall
        self.controller.update(&mut self.camera, dt);
        self.stream_tiles();

        // Where is the mouse pointing on the terrain? Not while looking around or over a panel.
        let screen = Vec2::new(self.config.width as f32, self.config.height as f32);
        let hit = match self.cursor {
            Some(cursor) if !self.controller.looking && !self.overlay.wants_pointer() => {
                let ray = self.camera.screen_ray(cursor, screen);
                pick_terrain(|x, z| self.tiles.height_at(x, z), &ray, 2000.0, 0.5)
            }
            _ => None,
        };
        let changed = self.editor.update(&mut self.tiles, hit, self.editing, dt);
        self.apply(&changed);
        self.renderer.brush_ring = hit.map(|p| (p, self.editor.brush.radius));

        if let Some(watcher) = &self.shader_watcher {
            let changed = watcher.changed();
            if !changed.is_empty() {
                self.renderer.reload_shaders(&self.gpu, &changed);
            }
        }
    }

    fn render(&mut self) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.gpu.device, &self.config);
                return;
            }
            other => {
                log::warn!("skipping frame: {other:?}");
                return;
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let ui_view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.config.format.remove_srgb_suffix()),
            ..Default::default()
        });

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });

        self.render_stats = self
            .renderer
            .render(&self.gpu, &mut encoder, &view, &self.camera);

        let unsaved = self.unsaved_count();
        let loading = self.streamer.pending_count();
        // Split the borrows: the UI closure reads some fields while the overlay is borrowed mutably.
        let Self {
            overlay,
            gpu,
            window,
            renderer,
            camera,
            controller,
            stats,
            render_stats,
            editor,
            config,
            tiles,
            load_radius,
            ..
        } = self;
        // An undo or redo click in the panel; sent to the GPU after the UI has run.
        let mut ui_changed = Vec::new();
        let mut save_clicked = false;
        overlay.draw(
            gpu,
            window,
            &mut encoder,
            &ui_view,
            (config.width, config.height),
            |ctx| {
                egui::Window::new("Debug")
                    .default_pos([10.0, 10.0])
                    .show(ctx, |ui| {
                        ui.label(format!(
                            "{:.2} ms  ({:.0} fps)",
                            stats.smoothed_ms,
                            1000.0 / stats.smoothed_ms
                        ));
                        ui.label(format!("GPU: {}", gpu.adapter.get_info().name));
                        let p = camera.position;
                        ui.label(format!("camera: {:.1}, {:.1}, {:.1}", p.x, p.y, p.z));
                        let t = &render_stats.terrain;
                        ui.label(format!(
                            "chunks: {} / {}, LODs {:?}",
                            t.chunks_drawn, t.chunks_total, t.chunks_per_lod
                        ));
                        ui.label(format!(
                            "triangles: {}k terrain, {}k horizon",
                            t.triangles / 1000,
                            render_stats.horizon_triangles / 1000
                        ));
                        ui.label(format!(
                            "tiles: {} loaded, {loading} loading",
                            render_stats.tiles
                        ));
                        ui.add(egui::Slider::new(load_radius, 1..=4).text("load radius (tiles)"));
                        ui.add(
                            egui::Slider::new(&mut controller.speed, 1.0..=200.0).text("speed m/s"),
                        );
                        ui.horizontal(|ui| {
                            save_clicked = ui.button("Save (Ctrl+S)").clicked();
                            match unsaved {
                                0 => ui.label("saved"),
                                n => ui.label(format!("{n} tiles unsaved")),
                            };
                        });
                        if let Some(error) = &renderer.shader_error {
                            ui.colored_label(egui::Color32::LIGHT_RED, error);
                        }
                    });
                egui::Window::new("Editor")
                    .default_pos([10.0, 220.0])
                    .show(ctx, |ui| ui_changed = editor.ui(ui, tiles));
            },
        );

        self.apply(&ui_changed);
        if save_clicked {
            self.save();
        }

        self.gpu.queue.submit([encoder.finish()]);
        self.window.pre_present_notify();
        self.gpu.queue.present(frame);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes().with_title("Terrain Sandbox");
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let world = self.world.take().expect("resumed runs once");
        let state = pollster::block_on(State::new(window, world)).expect("start-up failed");
        state.window.request_redraw();
        self.state = Some(state);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        // egui sees every event first. If it used the event, the camera does not get it.
        let used_by_ui = state.overlay.on_window_event(&state.window, &event);

        match event {
            WindowEvent::CloseRequested => {
                state.save();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => state.resize(size),
            WindowEvent::ModifiersChanged(modifiers) => state.modifiers = modifiers.state(),
            WindowEvent::KeyboardInput { event, .. } if !used_by_ui => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;
                    if pressed && state.modifiers.control_key() {
                        // Ctrl+Z undo, Ctrl+Y redo. Ctrl+key is a shortcut, not movement.
                        let changed = match code {
                            KeyCode::KeyZ => state.editor.undo(&mut state.tiles),
                            KeyCode::KeyY => state.editor.redo(&mut state.tiles),
                            KeyCode::KeyS => {
                                state.save();
                                Vec::new()
                            }
                            _ => Vec::new(),
                        };
                        state.apply(&changed);
                    } else {
                        state.controller.key(code, pressed);
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                state.cursor = Some(Vec2::new(position.x as f32, position.y as f32));
            }
            WindowEvent::CursorLeft { .. } => state.cursor = None,
            WindowEvent::MouseInput {
                state: button_state,
                button: MouseButton::Left,
                ..
            } => {
                // Start a stroke only in the world; always end it on release.
                let pressed = button_state == ElementState::Pressed;
                if !pressed || !used_by_ui {
                    state.editing = pressed;
                }
            }
            WindowEvent::MouseInput {
                state: button_state,
                button: MouseButton::Right,
                ..
            } => {
                // Always accept the release, so we never get stuck in look mode.
                let pressed = button_state == ElementState::Pressed;
                if !pressed || !used_by_ui {
                    state.controller.looking = pressed;
                }
            }
            WindowEvent::RedrawRequested => {
                state.update();
                state.render();
                state.window.request_redraw(); // draw again next frame
            }
            _ => {}
        }
    }

    /// Raw mouse movement. Unlike cursor positions, this keeps coming at the screen edge.
    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            state.controller.mouse_motion(&mut state.camera, dx, dy);
        }
    }
}
