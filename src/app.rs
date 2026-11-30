//! The application: owns the window and reacts to winit events.

use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use glam::{Vec2, Vec3};

use crate::camera::{Camera, CameraController};
use crate::debug_draw::DebugBox;
use crate::editor::Editor;
use crate::editor::pick::pick_terrain;
use crate::editor::undo::Changed;
use crate::gpu::Gpu;
use crate::objects::library::{ModelLibrary, models_dir};
use crate::physics::{Character, Physics};
use crate::renderer::{RenderStats, Renderer};
use crate::shader::ShaderWatcher;
use crate::ui::{FrameStats, Overlay};
use crate::world::streaming::Streamer;
use crate::world::tiles::TileMap;
use crate::world::{TileCoord, World};
use crate::zones::{Weather, ZoneSet};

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
    physics: Physics,
    /// Every model in assets/models: the renderer and the physics both use it.
    library: ModelLibrary,
    /// `Some` in walk mode: the character the camera follows.
    walker: Option<Character>,
    /// Game hours per real second when the clock runs; 0 = stopped.
    day_speed: f32,
    zones: ZoneSet,
    /// Set from the panel: use this weather instead of the zone's.
    weather_override: Option<Weather>,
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
        let library = ModelLibrary::load_dir(&models_dir()).unwrap_or_else(|e| {
            log::warn!("no models: {e:#}");
            ModelLibrary::default()
        });
        let renderer = Renderer::new(
            &gpu,
            config.format,
            config.width,
            config.height,
            horizon,
            &library,
        )?;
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
            physics: Physics::default(),
            library,
            walker: None,
            day_speed: 0.0,
            zones: ZoneSet::load_default(),
            weather_override: None,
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

    /// Upload edits to the GPU, and give changed ground to the physics.
    fn apply(&mut self, changes: &[(TileCoord, Changed)]) {
        self.renderer.apply_changes(&self.gpu, &self.tiles, changes);
        for (coord, changed) in changes {
            let Some(tile) = self.tiles.get(*coord) else {
                continue;
            };
            if changed.heights.is_some() || changed.holes {
                self.physics.set_tile(*coord, &tile.heights, &tile.holes);
            }
            if changed.objects {
                self.physics
                    .set_tile_objects(*coord, &tile.objects, &self.library);
            }
        }
    }

    /// Switch between flying and walking. Walking starts on the ground under the camera.
    fn toggle_walk(&mut self) {
        if self.walker.take().is_some() {
            return; // back to flying, from where the camera is now
        }
        let p = self.camera.position;
        match self.tiles.height_at(p.x, p.z) {
            Some(ground) => self.walker = Some(Character::standing_at(Vec3::new(p.x, ground, p.z))),
            None => log::warn!("no ground loaded under the camera"),
        }
    }

    /// Third person: walk the character, then put the camera behind it.
    fn update_walker(&mut self, dt: f32) {
        let Some(character) = self.walker.as_mut() else {
            return;
        };
        let walk = self.controller.walk_velocity(&self.camera);
        let jump = self.controller.is_down(KeyCode::Space);
        let p = character.position;
        let water = self.tiles.water_at(p.x, p.z);
        self.physics
            .move_character(character, walk, jump, dt, water);

        // The camera looks at the head from behind, and moves in if the ground is in the way.
        let head = character.position + Vec3::Y * Character::EYE_HEIGHT;
        let back = -self.camera.forward();
        let wanted = 6.0;
        let distance = match self.physics.cast_ray(head, back, wanted) {
            Some(hit) => (hit - 0.3).max(0.5),
            None => wanted,
        };
        self.camera.position = head + back * distance;

        self.renderer.debug.boxes.push(DebugBox {
            center: character.position,
            half_size: Vec3::new(
                Character::RADIUS,
                Character::HALF_HEIGHT + Character::RADIUS,
                Character::RADIUS,
            ),
            color: Vec3::new(0.8, 0.3, 0.2),
        });
        // A small box in front of the face, to show where the character faces.
        let facing =
            Vec3::new(self.camera.forward().x, 0.0, self.camera.forward().z).normalize_or_zero();
        self.renderer.debug.boxes.push(DebugBox {
            center: head + facing * Character::RADIUS,
            half_size: Vec3::splat(0.08),
            color: Vec3::new(1.0, 0.9, 0.3),
        });
    }

    /// Load the tiles around the camera and unload the far ones.
    fn stream_tiles(&mut self) {
        // At most one new tile per frame: each one is 256 vertex buffers and a 4 MB texture.
        let events =
            self.streamer
                .update(self.camera.position, self.load_radius, 1, &mut self.tiles);
        for coord in events.loaded {
            self.renderer.add_tile(&self.gpu, &self.tiles, coord);
            if let Some(tile) = self.tiles.get(coord) {
                self.physics.set_tile(coord, &tile.heights, &tile.holes);
                self.physics
                    .set_tile_objects(coord, &tile.objects, &self.library);
            }
        }
        for coord in events.unloaded {
            let edited = events
                .unloaded_edits
                .iter()
                .find(|(c, _)| *c == coord)
                .map(|(_, h)| h);
            self.renderer.remove_tile(&self.gpu, coord, edited);
            self.physics.remove_tile(coord);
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
        if self.walker.is_some() {
            self.update_walker(dt);
        } else {
            self.controller.update(&mut self.camera, dt);
        }
        self.stream_tiles();
        // A few chunks of ground cover per frame: making one takes about a millisecond.
        self.renderer
            .update_cover(&self.tiles, self.camera.position, 4);
        self.renderer.time += dt;
        self.renderer.hour = (self.renderer.hour + self.day_speed * dt).rem_euclid(24.0);
        // Light and weather from the zones around the camera.
        let (light, weather) =
            self.zones
                .blend_at(&self.tiles, self.camera.position, self.renderer.hour);
        self.renderer.light = light;
        self.renderer.weather = self.weather_override.unwrap_or(weather);
        self.renderer.show_zones = self.editor.mode == crate::editor::Mode::Zones;

        // Where is the mouse pointing on the terrain? Not while looking around or over a panel.
        let screen = Vec2::new(self.config.width as f32, self.config.height as f32);
        let can_edit =
            self.walker.is_none() && !self.controller.looking && !self.overlay.wants_pointer();
        let hit = match self.cursor {
            Some(cursor) if can_edit => {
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
        let walking = self.walker.map(|c| (c.position, c.grounded));
        let mut toggle_walk = false;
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
            library,
            day_speed,
            zones,
            weather_override,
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
                        let c = &render_stats.cover;
                        ui.label(format!(
                            "ground cover: {} plants in {} chunks",
                            c.drawn, c.chunks
                        ));
                        let w = renderer.weather;
                        let here = zones.weights_at(tiles, camera.position);
                        let zone_names: Vec<String> = here
                            .iter()
                            .map(|&(i, weight)| {
                                format!("{} {:.0}%", zones.defs[i].name, weight * 100.0)
                            })
                            .collect();
                        ui.label(format!("zone: {}", zone_names.join(", ")));
                        ui.label(format!(
                            "weather: rain {:.2}, snow {:.2}, wind {:.2}, fog ×{:.1}",
                            w.rain, w.snow, w.wind, w.fog_scale
                        ));
                        let mut on = weather_override.is_some();
                        ui.checkbox(&mut on, "override the zone's weather");
                        match (on, weather_override.as_mut()) {
                            (true, Some(o)) => {
                                ui.add(egui::Slider::new(&mut o.rain, 0.0..=1.0).text("rain"));
                                ui.add(egui::Slider::new(&mut o.snow, 0.0..=1.0).text("snow"));
                                ui.add(egui::Slider::new(&mut o.wind, 0.0..=1.0).text("wind"));
                                ui.add(
                                    egui::Slider::new(&mut o.fog_scale, 0.5..=6.0).text("fog ×"),
                                );
                            }
                            (true, None) => *weather_override = Some(w),
                            (false, _) => *weather_override = None,
                        }
                        ui.add(
                            egui::Slider::new(&mut renderer.hour, 0.0..=24.0).text("time of day"),
                        );
                        ui.add(
                            egui::Slider::new(day_speed, 0.0..=2.0).text("game hours per second"),
                        );
                        let o = &render_stats.objects;
                        ui.label(format!(
                            "objects: {} / {} in {} draws",
                            o.drawn, o.total, o.draw_calls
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
                        ui.horizontal(|ui| {
                            let label = if walking.is_some() {
                                "Fly (Tab)"
                            } else {
                                "Walk (Tab)"
                            };
                            toggle_walk = ui.button(label).clicked();
                            if let Some((p, grounded)) = walking {
                                let state = if grounded {
                                    "on the ground"
                                } else {
                                    "in the air"
                                };
                                ui.label(format!("{:.1}, {:.1}, {:.1} {state}", p.x, p.y, p.z));
                            }
                        });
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
                    .show(ctx, |ui| {
                        let zone_list: Vec<(u8, String)> =
                            zones.defs.iter().map(|d| (d.id, d.name.clone())).collect();
                        ui_changed = editor.ui(ui, tiles, &library.names, &zone_list);
                    });
            },
        );

        self.apply(&ui_changed);
        if save_clicked {
            self.save();
        }
        if toggle_walk {
            self.toggle_walk();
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
                    } else if pressed && code == KeyCode::Tab {
                        state.toggle_walk();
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
