//! The sky pass (a full-screen triangle behind everything) and the tonemap pass (HDR to screen).

use crate::gpu::DEPTH_FORMAT;
use crate::shader;

/// Scene passes draw into a float texture, so colours can be brighter than 1.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

const SKY_SHADER: &str = "sky.wgsl";
const TONEMAP_SHADER: &str = "tonemap.wgsl";

pub struct SkyPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::PipelineLayout,
}

impl SkyPass {
    pub fn new(
        device: &wgpu::Device,
        globals_layout: &wgpu::BindGroupLayout,
    ) -> anyhow::Result<Self> {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky layout"),
            bind_group_layouts: &[Some(globals_layout)],
            ..Default::default()
        });
        let source = shader::load_wgsl(SKY_SHADER).map_err(anyhow::Error::msg)?;
        Ok(Self {
            pipeline: Self::build(device, &layout, &source),
            layout,
        })
    }

    fn build(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        source: &str,
    ) -> wgpu::RenderPipeline {
        let module = shader::create_module(device, SKY_SHADER, source);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(HDR_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            // Pass only where the depth is still the clear value (0): nothing was drawn there.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn reload_shader(&mut self, device: &wgpu::Device, name: &str) -> Result<(), String> {
        if shader::affects(name, SKY_SHADER) {
            self.pipeline = Self::build(device, &self.layout, &shader::load_wgsl(SKY_SHADER)?);
        }
        Ok(())
    }

    /// Draw last in the scene pass: the depth test then skips every covered pixel.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.draw(0..3, 0..1);
    }
}

pub struct TonemapPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::PipelineLayout,
    texture_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    output_format: wgpu::TextureFormat,
}

impl TonemapPass {
    pub fn new(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
        hdr: &wgpu::TextureView,
    ) -> anyhow::Result<Self> {
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap input"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap layout"),
            bind_group_layouts: &[Some(globals_layout), Some(&texture_layout)],
            ..Default::default()
        });
        let source = shader::load_wgsl(TONEMAP_SHADER).map_err(anyhow::Error::msg)?;
        let pipeline = Self::build(device, &layout, output_format, &source);
        let bind_group = Self::bind(device, &texture_layout, hdr);
        Ok(Self {
            pipeline,
            layout,
            texture_layout,
            bind_group,
            output_format,
        })
    }

    fn bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        hdr: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap input"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(hdr),
            }],
        })
    }

    /// The HDR texture was replaced (window resize): point the bind group at the new one.
    pub fn set_input(&mut self, device: &wgpu::Device, hdr: &wgpu::TextureView) {
        self.bind_group = Self::bind(device, &self.texture_layout, hdr);
    }

    fn build(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        format: wgpu::TextureFormat,
        source: &str,
    ) -> wgpu::RenderPipeline {
        let module = shader::create_module(device, TONEMAP_SHADER, source);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tonemap pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn reload_shader(&mut self, device: &wgpu::Device, name: &str) -> Result<(), String> {
        if shader::affects(name, TONEMAP_SHADER) {
            let source = shader::load_wgsl(TONEMAP_SHADER)?;
            self.pipeline = Self::build(device, &self.layout, self.output_format, &source);
        }
        Ok(())
    }

    /// Draw the whole screen from the HDR texture into `target`. Bind group 0 must be set.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(1, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}
