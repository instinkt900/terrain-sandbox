//! The application: owns the window and reacts to winit events.

use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::PhysicalKey;
use winit::window::{Window, WindowId};

use crate::camera::{Camera, CameraController};
use crate::cubes::{self, CubesPass};
use crate::globals::{Globals, GlobalsUniform};
use crate::gpu::Gpu;

/// Top-level app. The window only exists after `resumed`, so state is optional.
#[derive(Default)]
pub struct App {
    state: Option<State>,
}

/// Everything that needs a window.
struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    depth_view: wgpu::TextureView,
    globals: Globals,
    cubes: CubesPass,
    camera: Camera,
    controller: CameraController,
    last_frame: Instant,
}

impl State {
    async fn new(window: Arc<Window>) -> anyhow::Result<Self> {
        let instance = Gpu::create_instance();
        // The surface keeps its own Arc of the window, so it can be 'static.
        let surface = instance.create_surface(window.clone())?;
        let gpu = Gpu::new(instance, Some(&surface)).await?;

        let size = window.inner_size();
        let config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| anyhow::anyhow!("surface not supported by the adapter"))?;
        surface.configure(&gpu.device, &config);

        let depth_view = gpu.create_depth_view(config.width, config.height);
        let globals = Globals::new(&gpu.device);
        let cubes = CubesPass::new(
            &gpu.device,
            config.format,
            &globals.layout,
            &cubes::test_scene(),
        );

        Ok(Self {
            window,
            surface,
            config,
            gpu,
            depth_view,
            globals,
            cubes,
            camera: Camera::default(),
            controller: CameraController::default(),
            last_frame: Instant::now(),
        })
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return; // minimised
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.gpu.device, &self.config);
        self.depth_view = self.gpu.create_depth_view(size.width, size.height);
    }

    fn update(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1); // clamp after a stall
        self.last_frame = now;

        self.controller.update(&mut self.camera, dt);

        let aspect = self.config.width as f32 / self.config.height as f32;
        let uniform =
            GlobalsUniform::new(self.camera.view_projection(aspect), self.camera.position);
        self.globals.update(&self.gpu.queue, &uniform);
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

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.35,
                            g: 0.55,
                            b: 0.85,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0), // reversed-Z: 0 is "infinitely far"
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.globals.bind_group, &[]);
            self.cubes.draw(&mut pass);
        } // the pass ends when `pass` is dropped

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
        let state = pollster::block_on(State::new(window)).expect("GPU setup failed");
        state.window.request_redraw();
        self.state = Some(state);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    state
                        .controller
                        .key(code, event.state == ElementState::Pressed);
                }
            }
            WindowEvent::MouseInput {
                state: button_state,
                button: MouseButton::Right,
                ..
            } => {
                state.controller.looking = button_state == ElementState::Pressed;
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
