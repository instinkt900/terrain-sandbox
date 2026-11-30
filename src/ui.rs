//! The egui overlay: debug panels drawn on top of the scene.

use std::time::Duration;

use winit::window::Window;

use crate::gpu::Gpu;

/// Smoothed frame time, so the number is readable.
#[derive(Default)]
pub struct FrameStats {
    pub smoothed_ms: f32,
}

impl FrameStats {
    pub fn add(&mut self, dt: Duration) {
        let ms = dt.as_secs_f32() * 1000.0;
        // Exponential moving average: each frame moves 5% toward the new value.
        self.smoothed_ms = if self.smoothed_ms == 0.0 {
            ms
        } else {
            self.smoothed_ms * 0.95 + ms * 0.05
        };
    }
}

pub struct Overlay {
    ctx: egui::Context,
    winit_state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
}

impl Overlay {
    /// `format` should be a non-sRGB format: egui does its own colour conversion.
    pub fn new(gpu: &Gpu, window: &Window, format: wgpu::TextureFormat) -> Self {
        let ctx = egui::Context::default();
        let winit_state = egui_winit::State::new(
            ctx.clone(),
            egui::ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            None,
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        let renderer = egui_wgpu::Renderer::new(&gpu.device, format, Default::default());
        Self {
            ctx,
            winit_state,
            renderer,
        }
    }

    /// Give a window event to egui. Returns true if egui used it (e.g. a click on a panel),
    /// in which case the camera should ignore it.
    pub fn on_window_event(&mut self, window: &Window, event: &winit::event::WindowEvent) -> bool {
        self.winit_state.on_window_event(window, event).consumed
    }

    /// True when the mouse is over a panel: then the mouse belongs to the UI, not the world.
    pub fn wants_pointer(&self) -> bool {
        self.ctx.is_pointer_over_egui() || self.ctx.egui_is_using_pointer()
    }

    /// Run the UI code and record the commands to draw it on top of `target`.
    pub fn draw(
        &mut self,
        gpu: &Gpu,
        window: &Window,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        size: (u32, u32),
        build_ui: impl FnMut(&egui::Context),
    ) {
        let input = self.winit_state.take_egui_input(window);
        let mut output = self.ctx.run_pass(input, build_ui);
        self.winit_state
            .handle_platform_output(window, output.platform_output);

        let jobs = self.ctx.tessellate(output.shapes, output.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.0, size.1],
            pixels_per_point: output.pixels_per_point,
        };

        // `drain` empties the map as we go. egui checks that every texture change was applied.
        for (id, deltas) in output.textures_delta.set.drain() {
            for delta in &deltas {
                self.renderer
                    .update_texture(&gpu.device, &gpu.queue, id, delta);
            }
        }
        let extra = self
            .renderer
            .update_buffers(&gpu.device, &gpu.queue, encoder, &jobs, &screen);
        gpu.queue.submit(extra);

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    // Load: keep the scene that is already in the target.
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            // egui wants a pass with a 'static lifetime; forget_lifetime gives one.
            self.renderer
                .render(&mut pass.forget_lifetime(), &jobs, &screen);
        }

        for id in output.textures_delta.free.drain() {
            self.renderer.free_texture(&id);
        }
    }
}
